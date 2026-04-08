#!/usr/bin/env python3
"""Gold ICT Strategy — Walk-Forward Backtester.

Fetches 2+ years of XAUUSD H1 data from Yahoo Finance, walks forward one
bar at a time, fires the full 6-step ICT strategy at each step, then
simulates 3-TP exits with progressive trailing stops on future bars.

Usage:
    python3 gold_backtest.py               # default 2-year backtest
    python3 gold_backtest.py --step 1      # evaluate every H1 bar (slower, more precise)
    python3 gold_backtest.py --step 4      # every 4 H1 bars (default, ~4 min)
    python3 gold_backtest.py --plot        # save equity-curve chart

Limitations (acknowledged approximations):
  - Uses H1 data as a proxy for M5/M1 timeframes (no tick data).
  - Entry assumed at close of signal bar; no slippage modelled.
  - Dollar P&L uses standard XAUUSD lot convention: 1 lot = 100 oz,
    so $1 price move = $100 per lot.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ── project imports ──────────────────────────────────────────────────────────
from gold_strategy import GoldICTStrategy
import gold_smc as smc_engine

# ── constants ─────────────────────────────────────────────────────────────────
CONFIG_PATH   = Path(__file__).parent / "gold_config.json"
INITIAL_BAL   = 10_000.0   # starting paper balance ($)
MIN_WARM_BARS = 150         # bars fed to strategy before first trade
MAX_HOLD_BARS = 48          # max H1 bars to stay in a trade (2 days)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    entry_time:  datetime
    direction:   str        # "buy" | "sell"
    entry:       float
    sl:          float
    tp1:         float
    tp2:         float
    tp3:         float
    lot:         float
    quality:     float
    reason:      str
    # filled by simulate_trade()
    exit_time:   datetime | None = None
    outcome:     str   = ""   # TP3|TP2|TP1+BE|BE|SL|TIMEOUT
    pnl:         float = 0.0
    r_multiple:  float = 0.0


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

def _fix_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df.index   = pd.to_datetime(df.index, utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close"])


def download_data(log: logging.Logger) -> dict[str, pd.DataFrame] | None:
    try:
        import yfinance as yf
    except ImportError:
        log.error("yfinance not installed — run: pip install yfinance")
        return None

    log.info("Downloading Gold H1 data (2 years) from Yahoo Finance …")
    try:
        h1 = _fix_columns(yf.download("GC=F", period="730d", interval="1h", progress=False))
        if h1.empty:
            log.error("No H1 data returned"); return None
        log.info("  Gold H1   : %d bars  %s → %s", len(h1), h1.index[0].date(), h1.index[-1].date())

        h4 = (h1.resample("4h")
               .agg({"open": "first", "high": "max", "low": "min",
                     "close": "last", "volume": "sum"})
               .dropna())
        log.info("  Gold H4   : %d bars (resampled from H1)", len(h4))

        log.info("Downloading Silver H1 data (for SMT divergence) …")
        silver = _fix_columns(yf.download("SI=F", period="730d", interval="1h", progress=False))
        if silver.empty:
            log.warning("  No Silver data — SMT divergence disabled")
            silver = pd.DataFrame()
        else:
            log.info("  Silver H1 : %d bars", len(silver))

    except Exception as exc:
        log.error("Download failed: %s", exc)
        return None

    return {"h1": h1, "h4": h4, "silver": silver}


# ---------------------------------------------------------------------------
# Candle list helpers
# ---------------------------------------------------------------------------

def _preconvert(df: pd.DataFrame) -> list[dict]:
    """Convert entire DataFrame to candle-dict list once, up front."""
    out = []
    for ts, row in df.iterrows():
        out.append({
            "time":       ts.isoformat(),
            "open":       float(row["open"]),
            "high":       float(row["high"]),
            "low":        float(row["low"]),
            "close":      float(row["close"]),
            "tickVolume": int(row.get("volume", 0)),
        })
    return out


def _aligned_idx(h4: pd.DataFrame, h1_time: pd.Timestamp) -> int:
    """Index of last H4 bar whose open-time ≤ h1_time."""
    pos = h4.index.searchsorted(h1_time, side="right")
    return max(0, pos)


def _silver_idx(silver: pd.DataFrame, h1_time: pd.Timestamp) -> int:
    pos = silver.index.searchsorted(h1_time, side="right")
    return max(0, pos)


# ---------------------------------------------------------------------------
# Trade simulation (3-TP with trailing SL)
# ---------------------------------------------------------------------------

def simulate_trade(
    trade: Trade,
    future: pd.DataFrame,
) -> Trade:
    """Walk future H1 bars to find TP/SL hit — splits position into thirds.

    Trail schedule:
      TP1 hit  →  SL to breakeven (entry)
      TP2 hit  →  SL trails to TP1 level
      TP3 hit  →  all closed
    """
    is_long = trade.direction == "buy"
    sign     = 1 if is_long else -1
    sl_dist  = abs(trade.entry - trade.sl)

    # $100 per $1 move per standard lot (XAUUSD convention)
    dpp = trade.lot * 100.0   # dollars per $1 price move

    # Three equal position fractions
    tps = [(trade.tp1, "TP1"), (trade.tp2, "TP2"), (trade.tp3, "TP3")]
    closed = [False, False, False]
    pnls   = [0.0,   0.0,   0.0]

    effective_sl   = trade.sl
    sl_label       = "SL"         # changes to "BE" after TP1
    final_ts       = None
    outcome_label  = "TIMEOUT"

    for i, (ts, bar) in enumerate(future.iterrows()):
        final_ts = ts
        h   = float(bar["high"])
        lo  = float(bar["low"])

        # ── Check stop loss first ──────────────────────────────────────────
        sl_hit = (is_long and lo <= effective_sl) or (not is_long and h >= effective_sl)
        if sl_hit:
            for j in range(3):
                if not closed[j]:
                    pnls[j] = (effective_sl - trade.entry) * sign * (1/3) * dpp
                    closed[j] = True
            outcome_label = sl_label
            break

        # ── Check take-profit levels (smallest first) ──────────────────────
        for j, (tp_price, tp_name) in enumerate(tps):
            if closed[j]:
                continue
            tp_hit = (is_long and h >= tp_price) or (not is_long and lo <= tp_price)
            if tp_hit:
                pnls[j]   = (tp_price - trade.entry) * sign * (1/3) * dpp
                closed[j] = True
                if tp_name == "TP1":
                    effective_sl = trade.entry   # breakeven
                    sl_label     = "BE"
                elif tp_name == "TP2":
                    effective_sl = trade.tp1     # trail to TP1 level
                    sl_label     = "BE"
                if all(closed):
                    outcome_label = "TP3"
                    break

        if all(closed):
            break

        if i >= MAX_HOLD_BARS:
            # Timeout: close remaining at bar close
            close_px = float(bar["close"])
            for j in range(3):
                if not closed[j]:
                    pnls[j]   = (close_px - trade.entry) * sign * (1/3) * dpp
                    closed[j] = True
            outcome_label = "TIMEOUT"
            break

    else:
        # End of future data — mark remaining open at last close
        if future.empty:
            outcome_label = "TIMEOUT"
        else:
            last_px = float(future["close"].iloc[-1])
            for j in range(3):
                if not closed[j]:
                    pnls[j] = (last_px - trade.entry) * sign * (1/3) * dpp
                    closed[j] = True
            outcome_label = "TIMEOUT"

    # ── Determine outcome label ───────────────────────────────────────────
    if outcome_label not in ("SL", "BE", "TP3", "TIMEOUT"):
        # Figure out which TPs were hit before a SL/timeout
        if closed[2] and pnls[2] > 0:
            outcome_label = "TP3"
        elif closed[1] and pnls[1] > 0 and not closed[0]:
            outcome_label = "TP2"
        elif closed[0] and pnls[0] > 0 and closed[1] and pnls[1] <= 0:
            outcome_label = "TP1+BE"
        elif closed[0] and pnls[0] > 0:
            outcome_label = "TP1"
        else:
            outcome_label = "SL" if sl_label == "SL" else "BE"

    total_pnl = sum(pnls)
    init_risk = sl_dist * dpp
    r_mult    = total_pnl / init_risk if init_risk > 0 else 0.0

    trade.pnl        = round(total_pnl, 2)
    trade.r_multiple = round(r_mult, 2)
    trade.outcome    = outcome_label
    trade.exit_time  = final_ts
    return trade


# ---------------------------------------------------------------------------
# Main backtest loop
# ---------------------------------------------------------------------------

def run_backtest(
    data:         dict[str, pd.DataFrame],
    config:       dict,
    log:          logging.Logger,
    step_bars:    int  = 4,
    candle_limit: int  = 200,
) -> tuple[list[Trade], list[float]]:
    """Walk-forward simulation."""
    h1     = data["h1"]
    h4     = data["h4"]
    silver = data.get("silver", pd.DataFrame())

    # Pre-convert entire DataFrames to candle dicts once
    log.info("Pre-converting candle data …")
    h1_all = _preconvert(h1)
    h4_all = _preconvert(h4)
    si_all = _preconvert(silver) if not silver.empty else []

    strategy = GoldICTStrategy(config)
    trades:  list[Trade]  = []
    equity:  list[float]  = [INITIAL_BAL]
    balance: float        = INITIAL_BAL
    n_bars   = len(h1_all)

    log.info(
        "Backtesting %d bars  step=%d  candle_limit=%d  warm_bars=%d …",
        n_bars, step_bars, candle_limit, MIN_WARM_BARS,
    )

    # Track active trade so we don't open another while one is open
    active_trade_end_idx: int = -1

    for i in range(MIN_WARM_BARS, n_bars - MAX_HOLD_BARS, step_bars):
        # Progress every ~10%
        if i % max(1, (n_bars // 10)) < step_bars:
            pct = (i - MIN_WARM_BARS) / (n_bars - MAX_HOLD_BARS - MIN_WARM_BARS) * 100
            log.info(
                "  … %5.1f%%  bar=%5d  trades=%3d  balance=$%.2f",
                pct, i, len(trades), balance,
            )

        # Don't evaluate while a trade is still theoretically open
        if i < active_trade_end_idx:
            continue

        # Build windows (slice from pre-converted lists)
        start = max(0, i - candle_limit)
        h1_window = h1_all[start : i + 1]

        # H4 window aligned to current H1 time
        h4_end = _aligned_idx(h4, h1.index[i])
        h4_start = max(0, h4_end - candle_limit)
        h4_window = h4_all[h4_start:h4_end] if h4_end > 0 else None

        # Use H1 as M5/M1 proxy (noted limitation)
        m5_window = h1_window
        m1_window = h1_window

        # Silver aligned
        corr_window = None
        if si_all:
            si_end  = _silver_idx(silver, h1.index[i])
            si_start = max(0, si_end - candle_limit)
            if si_end > 0:
                corr_window = si_all[si_start:si_end]

        # ── Strategy evaluation (pass simulated bar time) ─────────────────
        bar_time = h1.index[i].to_pydatetime()
        if bar_time.tzinfo is None:
            import pytz
            bar_time = bar_time.replace(tzinfo=timezone.utc)
        try:
            signal = strategy.evaluate(
                h1_candles      = h1_window,
                m5_candles      = m5_window,
                m1_candles      = m1_window,
                h4_candles      = h4_window,
                corr_candles    = corr_window,
                account_balance = balance,
                current_time    = bar_time,   # ← critical for correct backtest
            )
        except Exception as exc:
            log.debug("Strategy error at bar %d: %s", i, exc)
            continue

        if signal is None:
            continue

        # ── Build trade & simulate ────────────────────────────────────────
        entry_time = h1.index[i].to_pydatetime()
        trade = Trade(
            entry_time = entry_time,
            direction  = signal.direction,
            entry      = signal.entry_price,
            sl         = signal.stop_loss,
            tp1        = signal.tp1,
            tp2        = signal.tp2,
            tp3        = signal.tp3,
            lot        = signal.lot_size,
            quality    = signal.quality,
            reason     = signal.reason,
        )

        future_df = h1.iloc[i + 1 : i + 1 + MAX_HOLD_BARS]
        if len(future_df) >= 2:
            trade = simulate_trade(trade, future_df)
        else:
            trade.outcome = "TIMEOUT"

        # Advance pointer past this trade's hold window
        active_trade_end_idx = i + MAX_HOLD_BARS

        balance = round(balance + trade.pnl, 2)
        equity.append(balance)
        trades.append(trade)

        log.debug(
            "  Trade %-3d  %s %-4s  %s  entry=%.2f  sl=%.2f  tp1=%.2f  "
            "→ %-8s  pnl=%+.2f  bal=%.2f",
            len(trades), trade.direction.upper(),
            entry_time.strftime("%m/%d"), entry_time.strftime("%H:%M"),
            trade.entry, trade.sl, trade.tp1,
            trade.outcome, trade.pnl, balance,
        )

    return trades, equity


# ---------------------------------------------------------------------------
# Performance report
# ---------------------------------------------------------------------------

def _bar(value: float, max_val: float, width: int = 24) -> str:
    if max_val == 0:
        return ""
    filled = int(abs(value) / max_val * width)
    char   = "█" if value >= 0 else "░"
    return char * min(filled, width)


def print_report(
    trades: list[Trade],
    equity: list[float],
    h1:     pd.DataFrame,
    log:    logging.Logger,
) -> dict:
    if not trades:
        log.warning("No trades to report."); return {}

    total  = len(trades)
    wins   = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl < 0]
    be_t   = [t for t in trades if t.pnl == 0]

    win_rate    = len(wins) / total * 100
    total_pnl   = sum(t.pnl for t in trades)
    g_profit    = sum(t.pnl for t in wins)
    g_loss      = abs(sum(t.pnl for t in losses))
    pf          = g_profit / g_loss if g_loss > 0 else float("inf")
    avg_win     = g_profit / max(len(wins), 1)
    avg_loss    = g_loss   / max(len(losses), 1)

    r_vals = [t.r_multiple for t in trades]
    avg_r  = float(np.mean(r_vals))

    eq_arr      = np.array(equity, dtype=float)
    running_max = np.maximum.accumulate(eq_arr)
    dd_arr      = (eq_arr - running_max) / running_max * 100
    max_dd      = float(dd_arr.min())

    pnl_arr = np.array([t.pnl for t in trades])
    sharpe  = (float(np.mean(pnl_arr) / np.std(pnl_arr)) * np.sqrt(252)
               if np.std(pnl_arr) > 0 else 0.0)

    max_consec, cur_c = 0, 0
    for t in trades:
        cur_c = (cur_c + 1) if t.pnl < 0 else 0
        max_consec = max(max_consec, cur_c)

    outcomes: dict[str, int] = defaultdict(int)
    for t in trades:
        outcomes[t.outcome] += 1

    # Direction split
    buys  = [t for t in trades if t.direction == "buy"]
    sells = [t for t in trades if t.direction == "sell"]

    # Monthly breakdown
    monthly: dict[str, float] = defaultdict(float)
    for t in trades:
        monthly[t.entry_time.strftime("%Y-%m")] += t.pnl
    max_abs_monthly = max((abs(v) for v in monthly.values()), default=1)

    sep = "─" * 62

    log.info("")
    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║        GOLD ICT STRATEGY — BACKTEST RESULTS             ║")
    log.info("╚══════════════════════════════════════════════════════════╝")
    log.info("")
    log.info("  Period     :  %s  →  %s",
             h1.index[MIN_WARM_BARS].date(), h1.index[-MAX_HOLD_BARS].date())
    log.info("  Data       :  XAUUSD H1 (M5/M1 proxied by H1)")
    log.info("  Capital    :  $%s", f"{INITIAL_BAL:,.0f}")
    log.info(sep)
    log.info("  TRADE SUMMARY")
    log.info(sep)
    log.info("  Total trades     : %d  (W=%d  L=%d  BE=%d)",
             total, len(wins), len(losses), len(be_t))
    log.info("  Win rate         : %.1f%%", win_rate)
    log.info("  Profit factor    : %.2f  (gross $%.2f / $%.2f)",
             pf, g_profit, g_loss)
    log.info("  Avg win          : $%.2f  |  Avg loss: $%.2f", avg_win, avg_loss)
    log.info("  Win/loss ratio   : %.2f", avg_win / avg_loss if avg_loss > 0 else float("inf"))
    log.info("  Avg R-multiple   : %.2f R", avg_r)
    log.info(sep)
    log.info("  P&L SUMMARY")
    log.info(sep)
    log.info("  Net P&L          : $%+.2f  (%.1f%% on $%s)",
             total_pnl, (equity[-1] - INITIAL_BAL) / INITIAL_BAL * 100,
             f"{INITIAL_BAL:,.0f}")
    log.info("  Final balance    : $%.2f", equity[-1])
    log.info("  Max drawdown     : %.2f%%", max_dd)
    log.info("  Sharpe ratio     : %.2f", sharpe)
    log.info("  Max consec. loss : %d", max_consec)
    log.info(sep)
    log.info("  EXIT OUTCOMES")
    log.info(sep)
    for label, cnt in sorted(outcomes.items(), key=lambda x: -x[1]):
        pct_o = cnt / total * 100
        log.info("  %-12s : %3d  (%.0f%%)", label, cnt, pct_o)
    log.info(sep)
    log.info("  DIRECTION SPLIT")
    log.info(sep)
    def _dir_row(label: str, grp: list[Trade]) -> None:
        if not grp:
            return
        wr = sum(1 for t in grp if t.pnl > 0) / len(grp) * 100
        pnl_sum = sum(t.pnl for t in grp)
        log.info("  %-6s : %3d trades  WR=%.0f%%  P&L=$%+.2f",
                 label, len(grp), wr, pnl_sum)
    _dir_row("BUY",  buys)
    _dir_row("SELL", sells)
    log.info(sep)
    log.info("  MONTHLY P&L")
    log.info(sep)
    for month in sorted(monthly.keys()):
        v    = monthly[month]
        bar  = _bar(v, max_abs_monthly, 20)
        sign = "+" if v >= 0 else "-"
        log.info("  %s : %s$%7.2f  %s", month, sign, abs(v), bar)
    log.info(sep)

    stats = {
        "total_trades":         total,
        "wins":                 len(wins),
        "losses":               len(losses),
        "breakeven":            len(be_t),
        "win_rate_pct":         round(win_rate, 1),
        "total_pnl":            round(total_pnl, 2),
        "gross_profit":         round(g_profit, 2),
        "gross_loss":           round(g_loss, 2),
        "profit_factor":        round(pf, 3),
        "avg_win":              round(avg_win, 2),
        "avg_loss":             round(avg_loss, 2),
        "avg_r_multiple":       round(avg_r, 3),
        "max_drawdown_pct":     round(max_dd, 2),
        "sharpe_ratio":         round(sharpe, 2),
        "max_consecutive_losses": max_consec,
        "final_balance":        round(equity[-1], 2),
        "return_pct":           round((equity[-1] - INITIAL_BAL) / INITIAL_BAL * 100, 2),
        "outcomes":             dict(outcomes),
        "monthly_pnl":          {k: round(v, 2) for k, v in sorted(monthly.items())},
    }
    return stats


# ---------------------------------------------------------------------------
# Equity curve plot
# ---------------------------------------------------------------------------

def save_chart(
    trades: list[Trade],
    equity: list[float],
    h1:     pd.DataFrame,
    output: str = "gold_backtest_chart.png",
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed — skipping chart)")
        return

    wins   = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl < 0]

    eq_arr      = np.array(equity, dtype=float)
    running_max = np.maximum.accumulate(eq_arr)
    dd_arr      = (eq_arr - running_max) / running_max * 100

    monthly: dict[str, float] = defaultdict(float)
    for t in trades:
        monthly[t.entry_time.strftime("%Y-%m")] += t.pnl
    months = sorted(monthly.keys())

    BG   = "#060a0f"
    SURF = "#0d1421"
    GRN  = "#00e676"
    RED  = "#ff4560"
    GOLD = "#f5a623"

    fig, axes = plt.subplots(2, 2, figsize=(15, 8), facecolor=BG)
    fig.suptitle(
        f"Gold ICT Strategy  |  Backtest  {h1.index[MIN_WARM_BARS].date()} → {h1.index[-MAX_HOLD_BARS].date()}",
        color=GOLD, fontsize=13, fontweight="bold",
    )
    for ax in axes.flat:
        ax.set_facecolor(SURF)
        ax.tick_params(colors="grey")
        ax.xaxis.label.set_color("grey")
        ax.yaxis.label.set_color("grey")
        ax.title.set_color(GOLD)
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e2d45")

    # Equity curve
    ax = axes[0, 0]
    xs = range(len(equity))
    ax.plot(xs, equity, color=GRN, linewidth=1.3)
    ax.fill_between(xs, INITIAL_BAL, equity,
                    where=[e > INITIAL_BAL for e in equity],
                    alpha=0.15, color=GRN)
    ax.fill_between(xs, INITIAL_BAL, equity,
                    where=[e < INITIAL_BAL for e in equity],
                    alpha=0.15, color=RED)
    ax.axhline(INITIAL_BAL, color="grey", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.set_title("Equity Curve")
    ax.set_ylabel("Balance ($)")
    ax.set_xlabel("Trade #")
    ax.grid(True, alpha=0.1)

    # Drawdown
    ax = axes[0, 1]
    ax.fill_between(range(len(dd_arr)), dd_arr, 0, color=RED, alpha=0.5)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.set_title(f"Drawdown  (Max {dd_arr.min():.1f}%)")
    ax.set_ylabel("DD (%)")
    ax.set_xlabel("Trade #")
    ax.grid(True, alpha=0.1)

    # P&L histogram
    ax = axes[1, 0]
    all_pnls = [t.pnl for t in trades]
    if [p for p in all_pnls if p > 0]:
        ax.hist([p for p in all_pnls if p > 0], bins=25, color=GRN, alpha=0.75,
                label=f"Wins ({len(wins)})")
    if [p for p in all_pnls if p < 0]:
        ax.hist([p for p in all_pnls if p < 0], bins=25, color=RED, alpha=0.75,
                label=f"Losses ({len(losses)})")
    ax.axvline(0, color="white", linewidth=0.7)
    ax.set_title("P&L Distribution")
    ax.set_xlabel("P&L ($)")
    ax.legend(fontsize=8, facecolor=SURF, labelcolor="grey")
    ax.grid(True, alpha=0.1)

    # Monthly returns bar chart
    ax = axes[1, 1]
    pnls_m = [monthly[m] for m in months]
    colors_m = [GRN if p >= 0 else RED for p in pnls_m]
    ax.bar(range(len(months)), pnls_m, color=colors_m, alpha=0.85)
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(months, rotation=45, ha="right", fontsize=6, color="grey")
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.set_title("Monthly P&L")
    ax.set_ylabel("P&L ($)")
    ax.grid(True, alpha=0.1, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Chart saved → {output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Gold ICT Strategy Backtester")
    parser.add_argument("--config",  default=str(CONFIG_PATH))
    parser.add_argument("--step",    type=int, default=4,
                        help="Evaluate every N H1 bars (default=4, faster)")
    parser.add_argument("--candles", type=int, default=200,
                        help="Rolling window size fed to strategy (default=200)")
    parser.add_argument("--plot",    action="store_true",
                        help="Save equity-curve chart to PNG")
    parser.add_argument("--output",  default="gold_backtest_results.json",
                        help="JSON output path")
    parser.add_argument("--verbose", action="store_true",
                        help="Print each trade as it executes")
    args = parser.parse_args()

    # Logging setup
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    # Silence noisy child loggers
    for name in ("gold_strategy", "gold_smc", "gold_news"):
        logging.getLogger(name).setLevel(logging.WARNING)

    log = logging.getLogger("backtest")

    # Load config — override params for clean backtest
    with open(args.config) as f:
        config = json.load(f)
    config["strategy"]["news_pause_minutes"] = 0      # no news filter in backtest
    config["strategy"]["kill_zones_only"]    = False   # allow all sessions
    # Relax filters slightly for broader signal discovery in backtest
    config["strategy"]["adx_threshold"]      = 15.0   # default 20 → 15 for backtest
    config["strategy"]["macd_tolerance"]     = 20.0   # default 5 → 20 ($) for backtest

    # Download data
    data = download_data(log)
    if data is None:
        return 1

    # Run
    import time as _time
    t0 = _time.time()
    trades, equity = run_backtest(
        data, config, log,
        step_bars=args.step,
        candle_limit=args.candles,
    )
    elapsed = _time.time() - t0
    log.info("Backtest done in %.1fs — %d trades", elapsed, len(trades))

    if not trades:
        log.warning("No trades generated — try reducing --step or check strategy filters")
        return 0

    stats = print_report(trades, equity, data["h1"], log)

    # Save JSON results
    results = {
        "config": {
            "step_bars":    args.step,
            "candle_limit": args.candles,
            "initial_balance": INITIAL_BAL,
        },
        "summary":      stats,
        "trades": [
            {
                "entry_time":  str(t.entry_time),
                "exit_time":   str(t.exit_time),
                "direction":   t.direction,
                "entry":       t.entry,
                "sl":          t.sl,
                "tp1":         t.tp1,
                "tp2":         t.tp2,
                "tp3":         t.tp3,
                "lot":         t.lot,
                "outcome":     t.outcome,
                "pnl":         t.pnl,
                "r_multiple":  t.r_multiple,
                "quality":     round(t.quality, 2),
            }
            for t in trades
        ],
        "equity_curve": [round(v, 2) for v in equity],
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Results saved → %s", args.output)

    if args.plot:
        save_chart(trades, equity, data["h1"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
