#!/usr/bin/env python3
"""Dry-run diagnostic for the Gold ICT strategy.

Fetches live (or synthetic) market data, runs every SMC detector, and
traces the full 6-step strategy pipeline — printing a detailed report
without placing any orders.

Usage:
    python gold_test_dryrun.py              # live data via MetaApi
    python gold_test_dryrun.py --synthetic  # synthetic data (no API needed)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import gold_smc as smc
from gold_strategy import GoldICTStrategy

# ---------------------------------------------------------------------------
# Colour helpers (ANSI)
# ---------------------------------------------------------------------------

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _ok(msg: str) -> str:
    return f"{GREEN}✓ {msg}{RESET}"


def _warn(msg: str) -> str:
    return f"{YELLOW}⚠ {msg}{RESET}"


def _fail(msg: str) -> str:
    return f"{RED}✗ {msg}{RESET}"


def _head(msg: str) -> str:
    return f"\n{BOLD}{CYAN}{'═' * 60}\n  {msg}\n{'═' * 60}{RESET}"


def _sub(msg: str) -> str:
    return f"{BOLD}{msg}{RESET}"


# ---------------------------------------------------------------------------
# Synthetic data generator (fallback when MetaApi is unavailable)
# ---------------------------------------------------------------------------

def _generate_synthetic_candles(
    base_price: float = 3100.0,
    n: int = 300,
    interval_minutes: int = 60,
    volatility: float = 8.0,
    trend: float = 0.02,
) -> list[dict[str, Any]]:
    """Generate synthetic OHLCV candles with realistic Gold-like behaviour.

    Includes occasional spikes (liquidity sweeps) and gaps (FVGs).
    """
    candles: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc)
    start = now - timedelta(minutes=interval_minutes * n)
    price = base_price

    for i in range(n):
        t = start + timedelta(minutes=interval_minutes * i)
        move = random.gauss(trend, volatility)
        o = price
        c = price + move

        # Occasional liquidity sweep (large wick beyond range then reversal)
        if random.random() < 0.03:
            spike = volatility * random.uniform(2.0, 4.0)
            if random.random() < 0.5:
                h = max(o, c) + spike
                l = min(o, c) - volatility * random.uniform(0.2, 0.6)
            else:
                l = min(o, c) - spike
                h = max(o, c) + volatility * random.uniform(0.2, 0.6)
        else:
            h = max(o, c) + abs(random.gauss(0, volatility * 0.4))
            l = min(o, c) - abs(random.gauss(0, volatility * 0.4))

        candles.append(
            {
                "time": t.isoformat(),
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "tickVolume": random.randint(100, 5000),
            }
        )
        price = c

    return candles


def _generate_multi_tf_synthetic() -> dict[str, list[dict]]:
    """Return synthetic candles for H4, H1, M5, M1 and a correlated instrument."""
    random.seed(42)
    np.random.seed(42)
    return {
        "h4": _generate_synthetic_candles(3100, 300, 240, 18, 0.05),
        "h1": _generate_synthetic_candles(3100, 300, 60, 8, 0.02),
        "m5": _generate_synthetic_candles(3100, 300, 5, 2.5, 0.005),
        "m1": _generate_synthetic_candles(3100, 300, 1, 1.0, 0.001),
        "corr": _generate_synthetic_candles(34.5, 300, 5, 0.15, 0.001),
    }


# ---------------------------------------------------------------------------
# Live data via Yahoo Finance (free, no API key)
# ---------------------------------------------------------------------------

def _yf_to_candles(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a yfinance DataFrame to our candle dict format."""
    candles: list[dict[str, Any]] = []
    for ts, row in df.iterrows():
        candles.append(
            {
                "time": ts.isoformat(),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "tickVolume": int(row.get("Volume", 0)),
            }
        )
    return candles


def _fetch_yahoo_data(config: dict) -> dict[str, list[dict]] | None:
    """Fetch real XAUUSD data from Yahoo Finance.  Free, no key needed.

    Yahoo Finance provides Gold futures (GC=F) and Silver (SI=F).
    Available intervals: 1m (7d), 5m (60d), 15m (60d), 1h (730d), 1d.
    We simulate H4 by resampling from H1 data.
    """
    try:
        import yfinance as yf
    except ImportError:
        print(_warn("yfinance not installed — run: pip install yfinance"))
        return None

    gold_ticker = "GC=F"   # Gold futures
    silver_ticker = "SI=F"  # Silver futures (for SMT)

    data: dict[str, list[dict]] = {}

    try:
        # H1 — up to 730 days of hourly data
        print(f"  Fetching {gold_ticker} 1h ...")
        h1_raw = yf.download(gold_ticker, period="60d", interval="1h", progress=False)
        if h1_raw.empty:
            print(_fail("No H1 data returned from Yahoo Finance"))
            return None
        # Flatten multi-level columns if present
        if isinstance(h1_raw.columns, pd.MultiIndex):
            h1_raw.columns = h1_raw.columns.get_level_values(0)
        data["h1"] = _yf_to_candles(h1_raw)
        print(_ok(f"Gold H1: {len(data['h1'])} candles"))

        # H4 — resample from H1
        h4_raw = h1_raw.resample("4h").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        data["h4"] = _yf_to_candles(h4_raw)
        print(_ok(f"Gold H4 (resampled): {len(data['h4'])} candles"))

        # M5 — up to 60 days
        print(f"  Fetching {gold_ticker} 5m ...")
        m5_raw = yf.download(gold_ticker, period="5d", interval="5m", progress=False)
        if isinstance(m5_raw.columns, pd.MultiIndex):
            m5_raw.columns = m5_raw.columns.get_level_values(0)
        if m5_raw.empty:
            print(_fail("No M5 data"))
            return None
        data["m5"] = _yf_to_candles(m5_raw)
        print(_ok(f"Gold M5: {len(data['m5'])} candles"))

        # M1 — up to 7 days
        print(f"  Fetching {gold_ticker} 1m ...")
        m1_raw = yf.download(gold_ticker, period="1d", interval="1m", progress=False)
        if isinstance(m1_raw.columns, pd.MultiIndex):
            m1_raw.columns = m1_raw.columns.get_level_values(0)
        if m1_raw.empty:
            print(_warn("No M1 data (market may be closed) — generating from M5"))
            # Fallback: use M5 as stand-in for M1 when market is closed
            data["m1"] = data["m5"]
        else:
            data["m1"] = _yf_to_candles(m1_raw)
        print(_ok(f"Gold M1: {len(data['m1'])} candles"))

        # Silver for SMT divergence
        print(f"  Fetching {silver_ticker} 5m ...")
        si_raw = yf.download(silver_ticker, period="5d", interval="5m", progress=False)
        if isinstance(si_raw.columns, pd.MultiIndex):
            si_raw.columns = si_raw.columns.get_level_values(0)
        if not si_raw.empty:
            data["corr"] = _yf_to_candles(si_raw)
            print(_ok(f"Silver M5: {len(data['corr'])} candles (for SMT)"))
        else:
            data["corr"] = []
            print(_warn("Silver data not available — SMT disabled"))

    except Exception as exc:
        print(_fail(f"Yahoo Finance error: {exc}"))
        return None

    return data


def _fetch_live_data(config: dict) -> dict[str, list[dict]] | None:
    """Try MetaApi first, fall back to Yahoo Finance."""
    # Try MetaApi
    try:
        from gold_trader import MetaApiClient, load_dotenv, required_env
        load_dotenv()
        token = required_env("METAAPI_TOKEN")
        account_id = required_env("METAAPI_ACCOUNT_ID")

        client = MetaApiClient(token, account_id)
        symbol = config["symbol"]
        corr_symbol = config.get("correlated_symbol")
        limit = config["execution"]["candle_limit"]

        data: dict[str, list[dict]] = {}
        for label, tf in [("h4", "4h"), ("h1", "1h"), ("m5", "5m"), ("m1", "1m")]:
            candles = client.get_candles(symbol, tf, limit)
            if not candles:
                raise RuntimeError(f"empty {tf}")
            data[label] = candles
            print(_ok(f"{symbol} {tf}: {len(candles)} candles [MetaApi]"))

        if corr_symbol:
            try:
                data["corr"] = client.get_candles(corr_symbol, "5m", limit)
            except RuntimeError:
                data["corr"] = []
        else:
            data["corr"] = []
        return data

    except Exception:
        print(_warn("MetaApi not available — trying Yahoo Finance..."))

    # Try Yahoo Finance
    return _fetch_yahoo_data(config)


# ---------------------------------------------------------------------------
# Diagnostic: run every detector individually
# ---------------------------------------------------------------------------

def diagnose_smc_detections(
    data: dict[str, list[dict]],
    config: dict,
) -> dict[str, Any]:
    """Run each SMC detector on the fetched data and return a summary dict."""

    sessions = config["sessions"]
    strat = config["strategy"]
    results: dict[str, Any] = {}

    # ── H1 analysis ────────────────────────────────────────────────────
    print(_head("H1 Structure Analysis"))
    h1_df = smc.candles_to_df(data["h1"])
    results["h1_candles"] = len(h1_df)
    print(f"  Candles: {len(h1_df)}  |  "
          f"Range: {h1_df['time'].iloc[0]} → {h1_df['time'].iloc[-1]}")
    print(f"  Last close: {h1_df['close'].iloc[-1]:.2f}  |  "
          f"H: {h1_df['high'].iloc[-1]:.2f}  L: {h1_df['low'].iloc[-1]:.2f}")

    # EMA-80 trend
    trend = smc.ema_trend_filter(h1_df, strat["ema_period"])
    ema_val = smc.compute_ema(h1_df["close"], strat["ema_period"]).iloc[-1]
    results["ema_trend"] = trend
    trend_col = GREEN if trend == "bullish" else RED if trend == "bearish" else YELLOW
    print(f"  EMA-{strat['ema_period']}: {ema_val:.2f}  →  "
          f"{trend_col}{trend.upper()}{RESET}")

    # Swing points
    swing_hl = smc.get_swing_points(h1_df, strat["swing_lookback_htf"])
    highs = swing_hl[swing_hl["HighLow"] == 1].dropna(subset=["Level"])
    lows = swing_hl[swing_hl["HighLow"] == -1].dropna(subset=["Level"])
    results["h1_swing_highs"] = len(highs)
    results["h1_swing_lows"] = len(lows)
    print(f"  Swing highs: {len(highs)}  |  Swing lows: {len(lows)}")
    if not highs.empty:
        print(f"    Last swing high: {highs['Level'].iloc[-1]:.2f}")
    if not lows.empty:
        print(f"    Last swing low:  {lows['Level'].iloc[-1]:.2f}")

    # BOS / CHoCH
    bos_df = smc.get_bos_choch(h1_df, swing_hl)
    bos_bull = (bos_df["BOS"] == 1).sum()
    bos_bear = (bos_df["BOS"] == -1).sum()
    choch_bull = (bos_df["CHOCH"] == 1).sum()
    choch_bear = (bos_df["CHOCH"] == -1).sum()
    results["h1_bos"] = {"bullish": int(bos_bull), "bearish": int(bos_bear)}
    results["h1_choch"] = {"bullish": int(choch_bull), "bearish": int(choch_bear)}
    print(f"  BOS:   bullish={bos_bull}  bearish={bos_bear}")
    print(f"  CHoCH: bullish={choch_bull}  bearish={choch_bear}")

    # FVG
    fvg_df = smc.get_fvg(h1_df)
    fvg_bull = (fvg_df["FVG"] == 1).sum()
    fvg_bear = (fvg_df["FVG"] == -1).sum()
    unmitigated = fvg_df["MitigatedIndex"].isna().sum() - (fvg_df["FVG"].isna().sum())
    results["h1_fvg"] = {"bullish": int(fvg_bull), "bearish": int(fvg_bear)}
    print(f"  FVG:   bullish={fvg_bull}  bearish={fvg_bear}  (unmitigated ≈{max(0, int(unmitigated))})")

    # IFVG
    ifvgs = smc.detect_ifvg(h1_df, fvg_df)
    results["h1_ifvg"] = len(ifvgs)
    print(f"  IFVG:  {len(ifvgs)} inversion gaps detected")

    # Session levels
    sess_levels = smc.detect_session_levels(h1_df, sessions)
    results["session_levels"] = len(sess_levels)
    print(f"  Session H/L levels: {len(sess_levels)}")
    for sl in sess_levels[-6:]:
        print(f"    {sl.session:>10} {sl.date}  H={sl.high:.2f}  L={sl.low:.2f}")

    # Liquidity sweeps
    current_sess = smc.get_current_session(sessions)
    sweeps = smc.detect_liquidity_sweeps(
        h1_df, sess_levels, swing_hl, current_sess, lookback=10
    )
    results["h1_sweeps"] = len(sweeps)
    print(f"  Liquidity sweeps (last 10 candles): {len(sweeps)}")
    for sw in sweeps[-5:]:
        col = GREEN if sw.direction == "bullish" else RED
        print(f"    {col}{sw.direction:>8}{RESET}  level={sw.level_swept:.2f}  "
              f"wick={sw.sweep_wick:.2f}  session={sw.session}  "
              f"diff_session={sw.is_different_session}")

    # Liquidity (equal highs/lows)
    liq_df = smc.get_liquidity(h1_df, swing_hl)
    liq_bull = (liq_df["Liquidity"] == 1).sum()
    liq_bear = (liq_df["Liquidity"] == -1).sum()
    results["h1_liquidity"] = {"bullish": int(liq_bull), "bearish": int(liq_bear)}
    print(f"  Equal H/L liquidity: bullish={liq_bull}  bearish={liq_bear}")

    # ── M5 analysis ────────────────────────────────────────────────────
    print(_head("M5 Confirmation Analysis"))
    m5_df = smc.candles_to_df(data["m5"])
    print(f"  Candles: {len(m5_df)}  |  Last close: {m5_df['close'].iloc[-1]:.2f}")

    m5_swing = smc.get_swing_points(m5_df, strat["swing_lookback_ltf"])
    m5_bos = smc.get_bos_choch(m5_df, m5_swing)
    m5_fvg = smc.get_fvg(m5_df)
    m5_ifvgs = smc.detect_ifvg(m5_df, m5_fvg)

    m5_bos_b = (m5_bos["BOS"] == 1).sum()
    m5_bos_s = (m5_bos["BOS"] == -1).sum()
    results["m5_bos"] = {"bullish": int(m5_bos_b), "bearish": int(m5_bos_s)}
    print(f"  BOS:  bullish={m5_bos_b}  bearish={m5_bos_s}")

    m5_fvg_b = (m5_fvg["FVG"] == 1).sum()
    m5_fvg_s = (m5_fvg["FVG"] == -1).sum()
    results["m5_fvg"] = {"bullish": int(m5_fvg_b), "bearish": int(m5_fvg_s)}
    print(f"  FVG:  bullish={m5_fvg_b}  bearish={m5_fvg_s}")
    print(f"  IFVG: {len(m5_ifvgs)} inversion gaps")

    # Current price in FVG?
    price = float(m5_df["close"].iloc[-1])
    in_bull_fvg = smc.price_in_fvg(price, m5_fvg, "bullish")
    in_bear_fvg = smc.price_in_fvg(price, m5_fvg, "bearish")
    print(f"  Price in bullish FVG: {in_bull_fvg}  |  bearish FVG: {in_bear_fvg}")

    # ── M1 analysis ────────────────────────────────────────────────────
    print(_head("M1 Entry Analysis"))
    m1_df = smc.candles_to_df(data["m1"])
    print(f"  Candles: {len(m1_df)}  |  Last close: {m1_df['close'].iloc[-1]:.2f}")

    m1_swing = smc.get_swing_points(m1_df, strat["swing_lookback_ltf"])
    m1_bos = smc.get_bos_choch(m1_df, m1_swing)
    m1_bos_b = (m1_bos["BOS"] == 1).sum()
    m1_bos_s = (m1_bos["BOS"] == -1).sum()
    results["m1_bos"] = {"bullish": int(m1_bos_b), "bearish": int(m1_bos_s)}
    print(f"  BOS:  bullish={m1_bos_b}  bearish={m1_bos_s}")

    # ── SMT divergence ─────────────────────────────────────────────────
    print(_head("SMT Divergence (XAUUSD vs correlated)"))
    if data.get("corr"):
        corr_df = smc.candles_to_df(data["corr"])
        smt_divs = smc.detect_smt_divergence(m5_df, corr_df, strat["swing_lookback_ltf"])
        results["smt_divergences"] = len(smt_divs)
        print(f"  Lookbacks scanned: {strat['swing_lookback_ltf']}, "
              f"{max(3, strat['swing_lookback_ltf'] // 2)}, 3")
        if smt_divs:
            for d in smt_divs:
                col = GREEN if d["direction"] == "bullish" else RED
                print(f"  {col}{d['direction'].upper()}{RESET} divergence "
                      f"at index {d['index']}  "
                      f"strength={d.get('strength', '?')}  "
                      f"lookback={d.get('lookback_used', '?')}")
        else:
            print("  No SMT divergence detected")
            # Show why: count aligned swing pairs at each lookback
            for sl in {strat["swing_lookback_ltf"],
                       max(3, strat["swing_lookback_ltf"] // 2), 3}:
                g_sw = smc.get_swing_points(m5_df, sl)
                c_sw = smc.get_swing_points(corr_df, sl)
                g_lo = (g_sw["HighLow"] == -1).sum()
                g_hi = (g_sw["HighLow"] == 1).sum()
                c_lo = (c_sw["HighLow"] == -1).sum()
                c_hi = (c_sw["HighLow"] == 1).sum()
                print(f"    lookback={sl}: gold {g_hi}H/{g_lo}L  "
                      f"silver {c_hi}H/{c_lo}L")
    else:
        results["smt_divergences"] = 0
        print(_warn("Correlated data not available — SMT skipped"))

    # ── Session / kill-zone ─────────────────────────────────────────────
    print(_head("Session & Kill Zone"))
    now = datetime.now(timezone.utc)
    current = smc.get_current_session(sessions, now)
    kz = smc.in_kill_zone(sessions, now)
    results["current_session"] = current
    results["in_kill_zone"] = kz
    print(f"  Current UTC:     {now.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Active session:  {current}")
    kz_col = GREEN if kz else YELLOW
    print(f"  Kill zone:       {kz_col}{kz}{RESET}")

    # ── TP targets ─────────────────────────────────────────────────────
    print(_head("Draw-on-Liquidity TP Targets"))
    for direction in ("bullish", "bearish"):
        targets = smc.find_liquidity_targets(
            h1_df, swing_hl, sess_levels, direction,
            float(h1_df["close"].iloc[-1]),
        )
        col = GREEN if direction == "bullish" else RED
        label = "BUY" if direction == "bullish" else "SELL"
        print(f"  {col}{label}{RESET} targets: {['%.2f' % t for t in targets]}")

    return results


# ---------------------------------------------------------------------------
# Diagnostic: run the full strategy pipeline
# ---------------------------------------------------------------------------

def diagnose_strategy(
    data: dict[str, list[dict]],
    config: dict,
) -> None:
    """Instantiate the strategy, run one evaluation, and print every decision."""

    print(_head("Full Strategy Pipeline (single evaluation)"))

    # Temporarily disable kill-zone filter so the test always runs
    test_config = json.loads(json.dumps(config))
    test_config["strategy"]["kill_zones_only"] = False

    strategy = GoldICTStrategy(test_config)

    signal = strategy.evaluate(
        h1_candles=data["h1"],
        m5_candles=data["m5"],
        m1_candles=data["m1"],
        h4_candles=data.get("h4"),
        corr_candles=data.get("corr") or None,
        account_balance=10_000.0,
    )

    # Report active setups
    print(f"\n  Active setups after evaluation: {len(strategy.active_setups)}")
    for i, s in enumerate(strategy.active_setups):
        col = GREEN if s.direction == "bullish" else RED
        status_parts = []
        status_parts.append(f"S1={'✓' if True else '?'}")
        status_parts.append(f"S2={'✓ ' + s.step2_type if s.step2_done else '…'}")
        status_parts.append(f"S3={'✓ ' + s.step3_type if s.step3_done else '…'}")
        status_parts.append(f"S4={'✓ ' + s.step4_type if s.step4_done else '…'}")
        status = "  ".join(status_parts)
        print(f"    Setup {i + 1}: {col}{s.direction:>8}{RESET}  "
              f"sweep={s.sweep.level_swept:.2f}  "
              f"wick={s.sweep.sweep_wick:.2f}  "
              f"2b={s.step2b_applies}  [{status}]")

    # Report signal
    print()
    if signal is not None:
        col = GREEN if signal.direction == "buy" else RED
        print(_sub("  *** TRADE SIGNAL ***"))
        print(f"    Direction:   {col}{signal.direction.upper()}{RESET}")
        print(f"    Entry:       {signal.entry_price:.2f}")
        print(f"    Stop Loss:   {signal.stop_loss:.2f}")
        print(f"    Take Profit: {signal.take_profit:.2f}")
        sl_dist = abs(signal.entry_price - signal.stop_loss)
        tp_dist = abs(signal.take_profit - signal.entry_price)
        rr = tp_dist / sl_dist if sl_dist > 0 else 0
        print(f"    SL distance: ${sl_dist:.2f}  |  TP distance: ${tp_dist:.2f}  |  R:R: {rr:.1f}")
        print(f"    Lot size:    {signal.lot_size}")
        print(f"    Reason:      {signal.reason}")
    else:
        print("  No trade signal generated.")
        # Explain why
        h1_df = smc.candles_to_df(data["h1"])
        trend = smc.ema_trend_filter(h1_df, test_config["strategy"]["ema_period"])
        if trend == "neutral":
            print(f"    → EMA-{test_config['strategy']['ema_period']} is neutral (price ≈ EMA)")
        elif not strategy.active_setups:
            print("    → No liquidity sweeps detected on H1/H4 (last 3 candles)")
        else:
            incomplete = [s for s in strategy.active_setups if not s.is_complete()]
            if incomplete:
                s = incomplete[0]
                if not s.step2_done:
                    print("    → Sweep found but waiting for M5 BOS/IFVG/SMT/79% confirmation")
                elif not s.step3_done:
                    print("    → M5 confirmed but waiting for continuation (EQ/FVG)")
                elif not s.step4_done:
                    print("    → Continuation confirmed but waiting for M1 entry trigger")

    # Multi-evaluation simulation — run 5 times to see if setups accumulate
    print(_head("Multi-iteration simulation (5 cycles)"))
    strategy2 = GoldICTStrategy(test_config)
    for i in range(5):
        sig = strategy2.evaluate(
            h1_candles=data["h1"],
            m5_candles=data["m5"],
            m1_candles=data["m1"],
            h4_candles=data.get("h4"),
            corr_candles=data.get("corr") or None,
            account_balance=10_000.0,
        )
        setups = len(strategy2.active_setups)
        complete = sum(1 for s in strategy2.active_setups if s.is_complete())
        sig_str = f"{GREEN}SIGNAL: {sig.direction.upper()} @ {sig.entry_price:.2f}{RESET}" if sig else "no signal"
        print(f"  Iter {i + 1}: setups={setups} complete={complete} → {sig_str}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(results: dict[str, Any]) -> None:
    print(_head("Summary"))
    print(f"  EMA trend:          {results['ema_trend']}")
    print(f"  Current session:    {results['current_session']}")
    print(f"  Kill zone active:   {results['in_kill_zone']}")
    print(f"  H1 swing points:    {results['h1_swing_highs']} highs, {results['h1_swing_lows']} lows")
    print(f"  H1 BOS:             {results['h1_bos']}")
    print(f"  H1 CHoCH:           {results['h1_choch']}")
    print(f"  H1 FVG:             {results['h1_fvg']}")
    print(f"  H1 IFVG:            {results['h1_ifvg']}")
    print(f"  Session levels:     {results['session_levels']}")
    print(f"  H1 liquidity sweeps:{results['h1_sweeps']}")
    print(f"  M5 BOS:             {results['m5_bos']}")
    print(f"  M5 FVG:             {results['m5_fvg']}")
    print(f"  M1 BOS:             {results['m1_bos']}")
    print(f"  SMT divergences:    {results['smt_divergences']}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dry-run diagnostic for the Gold ICT strategy"
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data instead of live MetaApi data",
    )
    parser.add_argument(
        "--config",
        default="gold_config.json",
        help="Path to config JSON",
    )
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(_fail(f"Config not found: {config_path}"))
        return 1
    config = json.loads(config_path.read_text())

    print(_head("Gold ICT Strategy — Dry-Run Diagnostic"))
    print(f"  Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"  Mode: {'SYNTHETIC' if args.synthetic else 'LIVE (MetaApi → Yahoo Finance)'}")

    # ── Fetch data ─────────────────────────────────────────────────────
    print(_head("Data Acquisition"))
    if args.synthetic:
        data = _generate_multi_tf_synthetic()
        for label in ("h4", "h1", "m5", "m1", "corr"):
            print(_ok(f"{label}: {len(data[label])} synthetic candles"))
    else:
        data = _fetch_live_data(config)
        if data is None:
            print()
            print(_warn("Falling back to synthetic data"))
            data = _generate_multi_tf_synthetic()
            for label in ("h4", "h1", "m5", "m1", "corr"):
                print(_ok(f"{label}: {len(data[label])} synthetic candles"))

    # ── Run diagnostics ────────────────────────────────────────────────
    import logging
    logging.basicConfig(
        level=logging.DEBUG,
        format="  %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    results = diagnose_smc_detections(data, config)
    diagnose_strategy(data, config)
    print_summary(results)
    print(_ok("Dry-run diagnostic complete.\n"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
