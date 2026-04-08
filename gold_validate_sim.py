#!/usr/bin/env python3
"""gold_validate_sim.py — Deterministic synthetic-data validation.

Generates a reproducible XAUUSD-like OHLCV dataset (no network calls),
runs the full Gold ICT strategy + backtest pipeline against it, then
asserts a suite of correctness invariants.

Exit code 0  = all checks passed
Exit code 1  = one or more assertions failed

Usage:
    python3 gold_validate_sim.py
    python3 gold_validate_sim.py --output validate_sim_results.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── project imports ───────────────────────────────────────────────────────────
import gold_smc as smc_engine
from gold_strategy import GoldICTStrategy
import gold_backtest as bt

# ── constants ─────────────────────────────────────────────────────────────────
SEED          = 42          # deterministic RNG
N_BARS        = 1_200       # synthetic H1 bars  (~50 days)
START_PRICE   = 2_500.0     # starting Gold price ($)
HOURLY_VOL    = 8.0         # $ per hour (realistic for XAU)
INITIAL_BAL   = 10_000.0
VALID_OUTCOMES = {"TP3", "TP2", "TP1", "TP1+BE", "BE", "SL", "TIMEOUT"}


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

def _make_ohlcv(
    n: int,
    start_price: float,
    hourly_vol: float,
    seed: int,
    trend_schedule: list[tuple[int, float]] | None = None,
) -> pd.DataFrame:
    """Return a DatetimeIndex DataFrame with OHLCV columns.

    *trend_schedule* is a list of (bar_index, drift_per_bar) tuples that
    inject directional bias in the specified windows — this ensures both
    bullish and bearish sweep patterns appear.
    """
    rng   = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")

    prices = np.empty(n + 1)
    prices[0] = start_price

    # Build drift array
    drift = np.zeros(n)
    if trend_schedule:
        prev_idx = 0
        for idx, d in trend_schedule:
            drift[prev_idx:idx] = d
            prev_idx = idx
        drift[prev_idx:] = 0.0

    for i in range(n):
        noise      = rng.normal(0, hourly_vol)
        prices[i + 1] = max(prices[i] + drift[i] + noise, 100.0)

    close = prices[1:]
    open_ = prices[:-1]

    # Realistic OHLC: wick = 30-80 % of vol each side
    wick_hi = rng.uniform(0.3, 0.8, n) * hourly_vol
    wick_lo = rng.uniform(0.3, 0.8, n) * hourly_vol
    high  = np.maximum(open_, close) + wick_hi
    low   = np.minimum(open_, close) - wick_lo
    vol   = (rng.integers(500, 5000, n)).astype(float)

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def make_synthetic_data() -> dict[str, pd.DataFrame]:
    """Gold H1 + Silver H1 + H4 resampled — fully deterministic."""
    trend_schedule = [
        (200,  +5.0),   # bars 0–200:   strong bull run
        (400,  -4.0),   # bars 200–400: bear correction
        (600,   0.5),   # bars 400–600: mild drift / ranging
        (900,  +6.0),   # bars 600–900: strong bull run
        (N_BARS, -3.0), # bars 900–end: bear reversal
    ]
    h1 = _make_ohlcv(N_BARS, START_PRICE, HOURLY_VOL, SEED, trend_schedule)
    # Silver: slightly different random walk but correlated via same schedule
    silver = _make_ohlcv(N_BARS, 28.0, 0.3, SEED + 1, trend_schedule)

    h4 = (
        h1.resample("4h")
        .agg({"open": "first", "high": "max", "low": "min",
              "close": "last", "volume": "sum"})
        .dropna()
    )
    return {"h1": h1, "h4": h4, "silver": silver}


# ---------------------------------------------------------------------------
# Check dataclass
# ---------------------------------------------------------------------------

@dataclass
class Check:
    name:    str
    passed:  bool
    detail:  str = ""


# ---------------------------------------------------------------------------
# Validation suites
# ---------------------------------------------------------------------------

def check_imports() -> list[Check]:
    checks = []
    for mod_name in ("gold_smc", "gold_strategy", "gold_backtest", "gold_news"):
        try:
            __import__(mod_name)
            checks.append(Check(f"import::{mod_name}", True))
        except Exception as exc:
            checks.append(Check(f"import::{mod_name}", False, str(exc)))
    return checks


def check_config(config: dict) -> list[Check]:
    checks = []
    required_keys = [
        ("strategy", "ema_period"),
        ("strategy", "adx_filter"),
        ("strategy", "adx_threshold"),
        ("strategy", "macd_filter"),
        ("strategy", "atr_period"),
        ("strategy", "atr_sl_multiplier"),
        ("strategy", "news_pause_minutes"),
        ("risk",     "risk_pct"),
        ("risk",     "max_sl_dollars"),
        ("risk",     "min_sl_dollars"),
    ]
    for section, key in required_keys:
        present = key in config.get(section, {})
        checks.append(Check(
            f"config::{section}.{key}", present,
            "" if present else f"missing from gold_config.json [{section}]",
        ))
    return checks


def check_indicators(h1: pd.DataFrame) -> list[Check]:
    checks = []

    # ATR
    try:
        atr = smc_engine.compute_atr(h1, 14)
        ok  = not atr.isna().all() and float(atr.iloc[-1]) > 0
        checks.append(Check("indicator::ATR", ok,
                             f"last={atr.iloc[-1]:.3f}" if ok else "ATR <= 0 or all NaN"))
    except Exception as exc:
        checks.append(Check("indicator::ATR", False, str(exc)))

    # ADX
    try:
        adx = smc_engine.compute_adx(h1, 14)
        ok  = not adx.isna().all() and float(adx.iloc[-1]) >= 0
        checks.append(Check("indicator::ADX", ok,
                             f"last={adx.iloc[-1]:.2f}" if ok else "ADX < 0 or all NaN"))
    except Exception as exc:
        checks.append(Check("indicator::ADX", False, str(exc)))

    # MACD
    try:
        ml, sl, hist = smc_engine.compute_macd(h1["close"])
        ok = not ml.isna().all()
        checks.append(Check("indicator::MACD", ok,
                             f"macd_line last={ml.iloc[-1]:.3f}"))
    except Exception as exc:
        checks.append(Check("indicator::MACD", False, str(exc)))

    # EMA trend
    try:
        trend = smc_engine.ema_trend_filter(h1, 80)
        ok    = trend in ("bullish", "bearish", "neutral")
        checks.append(Check("indicator::EMA_trend", ok, f"trend={trend}"))
    except Exception as exc:
        checks.append(Check("indicator::EMA_trend", False, str(exc)))

    # ADX strong-trend helper
    try:
        strong = smc_engine.adx_strong_trend(h1, 14, 15.0)
        checks.append(Check("indicator::adx_strong_trend", True, f"result={strong}"))
    except Exception as exc:
        checks.append(Check("indicator::adx_strong_trend", False, str(exc)))

    return checks


def check_strategy_evaluate(
    data: dict[str, pd.DataFrame],
    config: dict,
) -> list[Check]:
    checks = []
    h1, silver = data["h1"], data["silver"]

    # Build a 250-bar candle window at bar 300
    idx   = 300
    start = max(0, idx - 250)

    def _to_list(df: pd.DataFrame, end: int) -> list[dict]:
        return bt._preconvert(df.iloc[max(0, end - 250): end])

    h1_c  = _to_list(h1, idx)
    si_c  = _to_list(silver, idx)
    h4_c  = _to_list(data["h4"], bt._aligned_idx(data["h4"], h1.index[idx]))

    strat     = GoldICTStrategy(config)
    bar_time  = h1.index[idx].to_pydatetime()

    try:
        sig = strat.evaluate(
            h1_candles=h1_c, m5_candles=h1_c, m1_candles=h1_c,
            h4_candles=h4_c, corr_candles=si_c,
            account_balance=INITIAL_BAL,
            current_time=bar_time,
        )
        checks.append(Check(
            "strategy::evaluate_no_crash", True,
            "signal=None (no setup yet)" if sig is None else f"signal={sig.direction}@{sig.entry_price:.2f}",
        ))
    except Exception as exc:
        checks.append(Check("strategy::evaluate_no_crash", False, traceback.format_exc(limit=3)))
        return checks

    # Signal invariants (if a signal was returned)
    if sig is not None:
        buy = sig.direction == "buy"
        sl_ok = (sig.stop_loss < sig.entry_price) if buy else (sig.stop_loss > sig.entry_price)
        checks.append(Check("signal::sl_side",  sl_ok,
                             f"dir={sig.direction} entry={sig.entry_price:.2f} sl={sig.stop_loss:.2f}"))
        tp_ok = (sig.tp1 < sig.tp2 < sig.tp3) if buy else (sig.tp1 > sig.tp2 > sig.tp3)
        checks.append(Check("signal::tp_order", tp_ok,
                             f"tp1={sig.tp1:.2f} tp2={sig.tp2:.2f} tp3={sig.tp3:.2f}"))
        lot_ok = 0 < sig.lot_size <= 10.0
        checks.append(Check("signal::lot_range", lot_ok, f"lot={sig.lot_size}"))

    return checks


def check_backtest_run(
    data: dict[str, pd.DataFrame],
    config: dict,
) -> tuple[list[Check], list[bt.Trade], list[float]]:
    checks = []

    cfg            = {**config}
    cfg["strategy"] = {**config["strategy"],
                       "news_pause_minutes": 0,
                       "kill_zones_only": False,
                       "adx_threshold": 15.0,
                       "macd_tolerance": 20.0}

    import logging, io
    log = logging.getLogger("validate_sim")
    log.setLevel(logging.WARNING)

    try:
        trades, equity = bt.run_backtest(
            data, cfg, log,
            step_bars=6,
            candle_limit=150,
        )
        checks.append(Check("backtest::completes", True,
                             f"{len(trades)} trades generated"))
    except Exception as exc:
        checks.append(Check("backtest::completes", False, traceback.format_exc(limit=4)))
        return checks, [], [INITIAL_BAL]

    # Trade count — synthetic data should produce at least a few signals
    min_trades = 3
    checks.append(Check(
        "backtest::trade_count",
        len(trades) >= min_trades,
        f"{len(trades)} trades (need ≥ {min_trades})",
    ))

    # Equity curve length
    eq_ok = len(equity) == len(trades) + 1
    checks.append(Check("backtest::equity_length", eq_ok,
                         f"equity={len(equity)} trades={len(trades)}"))

    # Equity curve first entry
    checks.append(Check("backtest::equity_starts_at_initial",
                         equity[0] == INITIAL_BAL,
                         f"equity[0]={equity[0]}"))

    # No NaN in equity
    nan_ok = not any(math.isnan(v) for v in equity)
    checks.append(Check("backtest::equity_no_nan", nan_ok))

    if trades:
        # SL side invariant for every trade
        sl_violations = [
            t for t in trades
            if (t.direction == "buy"  and t.sl >= t.entry) or
               (t.direction == "sell" and t.sl <= t.entry)
        ]
        checks.append(Check(
            "trades::sl_side_all",
            len(sl_violations) == 0,
            f"{len(sl_violations)} violations" if sl_violations else "all OK",
        ))

        # TP ordering for every trade
        tp_violations = [
            t for t in trades
            if (t.direction == "buy"  and not (t.tp1 < t.tp2 < t.tp3)) or
               (t.direction == "sell" and not (t.tp1 > t.tp2 > t.tp3))
        ]
        checks.append(Check(
            "trades::tp_order_all",
            len(tp_violations) == 0,
            f"{len(tp_violations)} violations" if tp_violations else "all OK",
        ))

        # Outcome enum
        bad_outcomes = [t for t in trades if t.outcome not in VALID_OUTCOMES]
        checks.append(Check(
            "trades::valid_outcomes",
            len(bad_outcomes) == 0,
            f"invalid: {[t.outcome for t in bad_outcomes]}" if bad_outcomes else "all OK",
        ))

        # Both directions present (strategy should fire BUY and SELL)
        dirs = {t.direction for t in trades}
        checks.append(Check(
            "trades::both_directions",
            len(dirs) == 2,
            f"directions found: {dirs}",
        ))

        # Lot sizes sanity
        bad_lots = [t for t in trades if not (0 < t.lot <= 10.0)]
        checks.append(Check(
            "trades::lot_range",
            len(bad_lots) == 0,
            f"{len(bad_lots)} bad lots" if bad_lots else "all in (0, 10]",
        ))

    return checks, trades, equity


def check_backtest_json(
    trades: list[bt.Trade],
    equity: list[float],
    h1: pd.DataFrame,
) -> list[Check]:
    """Verify the JSON output is valid and complete."""
    checks = []
    if not trades:
        checks.append(Check("json::no_trades", False, "no trades to serialize"))
        return checks

    results = {
        "summary": bt.print_report(
            trades, equity,
            h1,
            __import__("logging").getLogger("validate_sim"),
        ),
        "trades": [
            {"entry_time": str(t.entry_time), "direction": t.direction,
             "entry": t.entry, "sl": t.sl,
             "tp1": t.tp1, "tp2": t.tp2, "tp3": t.tp3,
             "outcome": t.outcome, "pnl": t.pnl, "r_multiple": t.r_multiple}
            for t in trades
        ],
        "equity_curve": equity,
    }

    try:
        blob = json.dumps(results)
        parsed = json.loads(blob)
        checks.append(Check("json::serializable", True, f"{len(blob)} bytes"))
    except Exception as exc:
        checks.append(Check("json::serializable", False, str(exc)))
        return checks

    # Summary keys
    required_summary = {"total_trades", "win_rate_pct", "profit_factor",
                        "max_drawdown_pct", "return_pct"}
    missing = required_summary - set(parsed.get("summary", {}).keys())
    checks.append(Check("json::summary_keys", len(missing) == 0,
                         f"missing: {missing}" if missing else "all present"))

    return checks


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all(config: dict) -> tuple[list[Check], dict]:
    all_checks: list[Check] = []

    print("  [1/6] Checking imports …")
    all_checks += check_imports()

    print("  [2/6] Checking config …")
    all_checks += check_config(config)

    print("  [3/6] Generating synthetic data …")
    data = make_synthetic_data()
    all_checks.append(Check(
        "data::synthetic_generated", True,
        f"H1={len(data['h1'])} H4={len(data['h4'])} Silver={len(data['silver'])} bars",
    ))

    print("  [4/6] Checking indicators …")
    all_checks += check_indicators(data["h1"])

    print("  [5/6] Running strategy evaluate …")
    all_checks += check_strategy_evaluate(data, config)

    print("  [6/6] Running full backtest on synthetic data …")
    bt_checks, trades, equity = check_backtest_run(data, config)
    all_checks += bt_checks

    if trades:
        all_checks += check_backtest_json(trades, equity, data["h1"])

    # Summary stats from backtest (if trades generated)
    sim_stats: dict[str, Any] = {}
    if trades:
        wins   = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl < 0]
        g_p    = sum(t.pnl for t in wins)
        g_l    = abs(sum(t.pnl for t in losses))
        sim_stats = {
            "total_trades": len(trades),
            "win_rate_pct": round(len(wins) / len(trades) * 100, 1),
            "profit_factor": round(g_p / g_l, 3) if g_l > 0 else None,
            "net_pnl":       round(sum(t.pnl for t in trades), 2),
            "final_balance": round(equity[-1], 2),
            "outcomes":      {o: sum(1 for t in trades if t.outcome == o) for o in VALID_OUTCOMES if any(t.outcome == o for t in trades)},
        }

    return all_checks, sim_stats


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

SEP = "─" * 64

def print_results(checks: list[Check], sim_stats: dict) -> int:
    passed  = [c for c in checks if c.passed]
    failed  = [c for c in checks if not c.passed]

    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║     GOLD ICT BOT — SYNTHETIC VALIDATION REPORT              ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    print(f"  Checks run  : {len(checks)}")
    print(f"  Passed      : {len(passed)}  ✓")
    print(f"  Failed      : {len(failed)}  {'✗' if failed else '—'}")
    print()
    print(SEP)
    print("  DETAIL")
    print(SEP)

    max_name = max(len(c.name) for c in checks)
    for c in checks:
        icon   = "✓" if c.passed else "✗"
        detail = f"  ({c.detail})" if c.detail else ""
        print(f"  {icon}  {c.name:{max_name}}  {detail}")

    if sim_stats:
        print()
        print(SEP)
        print("  SYNTHETIC BACKTEST SUMMARY")
        print(SEP)
        print(f"  Trades       : {sim_stats.get('total_trades', '—')}")
        print(f"  Win rate     : {sim_stats.get('win_rate_pct', '—')}%")
        print(f"  Profit factor: {sim_stats.get('profit_factor', '—')}")
        print(f"  Net P&L      : ${sim_stats.get('net_pnl', '—')}")
        print(f"  Outcomes     : {sim_stats.get('outcomes', {})}")
        print(SEP)

    if failed:
        print()
        print("  FAILURES")
        print(SEP)
        for c in failed:
            print(f"  ✗ {c.name}: {c.detail}")

    print()
    verdict = "ALL CHECKS PASSED ✓" if not failed else f"{len(failed)} CHECK(S) FAILED ✗"
    print(f"  {verdict}")
    print()
    return 0 if not failed else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Gold ICT synthetic validation")
    parser.add_argument("--output", default="validate_sim_results.json")
    args = parser.parse_args()

    # Suppress noisy library output
    import logging
    for name in ("gold_strategy", "gold_smc", "gold_news", "backtest", "validate_sim"):
        logging.getLogger(name).setLevel(logging.ERROR)

    config_path = Path(__file__).parent / "gold_config.json"
    with open(config_path) as f:
        config = json.load(f)

    print()
    print("Gold ICT Bot — Synthetic Validation")
    print(SEP)
    checks, sim_stats = run_all(config)

    # Save results
    output = {
        "timestamp":  datetime.now(timezone.utc).isoformat(),
        "seed":       SEED,
        "n_bars":     N_BARS,
        "checks": [
            {"name": c.name, "passed": c.passed, "detail": c.detail}
            for c in checks
        ],
        "sim_stats":  sim_stats,
        "summary": {
            "total":  len(checks),
            "passed": sum(1 for c in checks if c.passed),
            "failed": sum(1 for c in checks if not c.passed),
        },
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    rc = print_results(checks, sim_stats)
    print(f"  Results saved → {args.output}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
