"""Smart Money Concepts detection engine for XAUUSD.

Pure analysis logic — no API calls.  Uses the ``smartmoneyconcepts``
package for core BOS/CHoCH/FVG/Liquidity detection and adds custom
logic for IFVG, SMT divergence, 79 % extensions, session tracking,
and liquidity-target identification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from typing import Any

import numpy as np
import pandas as pd
from smartmoneyconcepts import smc


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def candles_to_df(candles: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert MetaApi candle JSON list to a pandas DataFrame.

    Expected keys per candle: ``time``, ``open``, ``high``, ``low``,
    ``close`` and optionally ``tickVolume``.
    """
    df = pd.DataFrame(candles)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    rename = {
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
    }
    if "tickVolume" in df.columns:
        rename["tickVolume"] = "volume"
    df = df.rename(columns=rename)
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    else:
        df["volume"] = 0
    return df


# ---------------------------------------------------------------------------
# Indicator helpers
# ---------------------------------------------------------------------------

def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def ema_trend_filter(df: pd.DataFrame, period: int = 80) -> str:
    """Return ``'bullish'``, ``'bearish'`` or ``'neutral'`` based on EMA."""
    if len(df) < period:
        return "neutral"
    ema = compute_ema(df["close"], period)
    last_close = df["close"].iloc[-1]
    last_ema = ema.iloc[-1]
    if last_close > last_ema:
        return "bullish"
    elif last_close < last_ema:
        return "bearish"
    return "neutral"


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder / EWM smoothed)."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, min_periods=period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index."""
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -(low.diff())

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    atr_s = tr.ewm(span=period, min_periods=period, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(span=period, min_periods=period, adjust=False).mean() / atr_s
    minus_di = 100.0 * minus_dm.ewm(span=period, min_periods=period, adjust=False).mean() / atr_s

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    return dx.ewm(span=period, min_periods=period, adjust=False).mean().fillna(0)


def compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> tuple["pd.Series", "pd.Series", "pd.Series"]:
    """MACD line, signal line, and histogram."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def adx_strong_trend(
    df: pd.DataFrame,
    period: int = 14,
    threshold: float = 20.0,
) -> bool:
    """Return True if ADX signals a trending market (above *threshold*).

    If there is insufficient data the function returns ``True`` so the
    filter does not block early candles.
    """
    if len(df) < period * 3:
        return True  # not enough data — pass through
    return float(compute_adx(df, period).iloc[-1]) >= threshold


def macd_aligned(
    df: pd.DataFrame,
    direction: str,
    tolerance: float = 5.0,
) -> bool:
    """Return True if the MACD line is broadly aligned with *direction*.

    A *tolerance* offset prevents Gold's extended moves from blocking
    entries when MACD is only marginally on the wrong side of zero.
    Returns ``True`` if there is insufficient data.
    """
    if len(df) < 35:
        return True  # not enough data — pass through
    macd_line, _, _ = compute_macd(df["close"])
    last_macd = float(macd_line.iloc[-1])
    if direction == "bullish":
        return last_macd > -tolerance
    return last_macd < tolerance


# ---------------------------------------------------------------------------
# Wrapper around ``smartmoneyconcepts``
# ---------------------------------------------------------------------------

def get_swing_points(df: pd.DataFrame, swing_length: int = 20) -> pd.DataFrame:
    """Detect swing highs and lows.

    Returns a DataFrame aligned with *df* containing:
    * ``HighLow`` — 1 for swing high, −1 for swing low, NaN otherwise
    * ``Level`` — the price level of the swing point
    """
    ohlc = df[["open", "high", "low", "close"]].copy()
    return smc.swing_highs_lows(ohlc, swing_length=swing_length)


def get_bos_choch(
    df: pd.DataFrame,
    swing_hl: pd.DataFrame,
    close_break: bool = True,
) -> pd.DataFrame:
    """Break of Structure / Change of Character detection."""
    ohlc = df[["open", "high", "low", "close"]].copy()
    return smc.bos_choch(ohlc, swing_hl, close_break=close_break)


def get_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """Fair Value Gaps (bullish = 1, bearish = −1)."""
    ohlc = df[["open", "high", "low", "close"]].copy()
    return smc.fvg(ohlc)


def get_liquidity(
    df: pd.DataFrame,
    swing_hl: pd.DataFrame,
    range_pct: float = 0.01,
) -> pd.DataFrame:
    """Equal-highs / equal-lows liquidity detection."""
    ohlc = df[["open", "high", "low", "close"]].copy()
    return smc.liquidity(ohlc, swing_hl, range_percent=range_pct)


# ---------------------------------------------------------------------------
# Session high / low tracking
# ---------------------------------------------------------------------------

@dataclass
class SessionLevel:
    session: str
    date: str
    high: float
    low: float
    high_time: datetime
    low_time: datetime


def detect_session_levels(
    df: pd.DataFrame,
    sessions: dict[str, dict[str, str]],
) -> list[SessionLevel]:
    """Identify session highs and lows for each completed session.

    *sessions* maps session name → ``{"start_utc": "HH:MM", "end_utc": "HH:MM"}``.
    """
    if "time" not in df.columns:
        return []

    levels: list[SessionLevel] = []
    for name, times in sessions.items():
        sh, sm = (int(x) for x in times["start_utc"].split(":"))
        eh, em = (int(x) for x in times["end_utc"].split(":"))
        start_t = time(sh, sm)
        end_t = time(eh, em)

        mask = df["time"].dt.time.between(start_t, end_t)
        sess_df = df.loc[mask]
        if sess_df.empty:
            continue

        for date_val, grp in sess_df.groupby(sess_df["time"].dt.date):
            if len(grp) < 2:
                continue
            hi_idx = grp["high"].idxmax()
            lo_idx = grp["low"].idxmin()
            levels.append(
                SessionLevel(
                    session=name,
                    date=str(date_val),
                    high=float(grp.at[hi_idx, "high"]),
                    low=float(grp.at[lo_idx, "low"]),
                    high_time=grp.at[hi_idx, "time"],
                    low_time=grp.at[lo_idx, "time"],
                )
            )
    return levels


# ---------------------------------------------------------------------------
# Liquidity sweep detection
# ---------------------------------------------------------------------------

@dataclass
class LiquiditySweep:
    timestamp: datetime
    direction: str          # "bullish" (sweep below low → expect up)
    level_swept: float      # session or swing level that was swept
    sweep_wick: float       # extreme of the sweep wick (used as SL)
    close_price: float
    session: str
    is_different_session: bool  # Step 2b flag


def detect_liquidity_sweeps(
    df: pd.DataFrame,
    session_levels: list[SessionLevel],
    swing_hl: pd.DataFrame,
    current_session: str,
    lookback: int = 5,
) -> list[LiquiditySweep]:
    """Detect candles that sweep a prior session or swing level then close back
    inside. Only examines the last *lookback* completed candles."""

    sweeps: list[LiquiditySweep] = []
    if len(df) < 2:
        return sweeps

    # Collect levels to check
    check_levels: list[tuple[float, str, str]] = []  # (price, type, session)
    for sl in session_levels:
        check_levels.append((sl.high, "high", sl.session))
        check_levels.append((sl.low, "low", sl.session))

    # Also add swing highs/lows as levels
    for idx in swing_hl.index:
        val = swing_hl.at[idx, "HighLow"]
        lvl = swing_hl.at[idx, "Level"]
        if pd.notna(val) and pd.notna(lvl):
            kind = "high" if val == 1 else "low"
            check_levels.append((float(lvl), kind, "swing"))

    start = max(0, len(df) - lookback)
    for i in range(start, len(df)):
        row = df.iloc[i]
        candle_time = row.get("time", None)

        for price, kind, sess in check_levels:
            if kind == "high":
                # Bearish sweep: wick above the high, close back below
                if row["high"] > price and row["close"] < price:
                    sweeps.append(
                        LiquiditySweep(
                            timestamp=candle_time,
                            direction="bearish",
                            level_swept=price,
                            sweep_wick=float(row["high"]),
                            close_price=float(row["close"]),
                            session=sess,
                            is_different_session=(sess != current_session),
                        )
                    )
            else:
                # Bullish sweep: wick below the low, close back above
                if row["low"] < price and row["close"] > price:
                    sweeps.append(
                        LiquiditySweep(
                            timestamp=candle_time,
                            direction="bullish",
                            level_swept=price,
                            sweep_wick=float(row["low"]),
                            close_price=float(row["close"]),
                            session=sess,
                            is_different_session=(sess != current_session),
                        )
                    )
    return sweeps


# ---------------------------------------------------------------------------
# IFVG — Inversion Fair Value Gap
# ---------------------------------------------------------------------------

def detect_ifvg(df: pd.DataFrame, fvg_df: pd.DataFrame) -> list[dict]:
    """Return FVGs that have been mitigated (filled) and now act as S/R.

    An IFVG is a bullish FVG that price later traded through completely
    (it flips to resistance) or a bearish FVG that price traded through
    (flips to support).
    """
    ifvgs: list[dict] = []
    for idx in fvg_df.index:
        fvg_val = fvg_df.at[idx, "FVG"]
        mit_idx = fvg_df.at[idx, "MitigatedIndex"]
        if pd.isna(fvg_val) or pd.isna(mit_idx):
            continue
        top = float(fvg_df.at[idx, "Top"])
        bottom = float(fvg_df.at[idx, "Bottom"])
        mit_i = int(mit_idx)
        # After mitigation, this zone flips.  A mitigated bullish FVG
        # becomes a bearish IFVG (resistance) and vice-versa.
        ifvg_dir = "bearish" if fvg_val == 1 else "bullish"
        ifvgs.append(
            {
                "direction": ifvg_dir,
                "top": top,
                "bottom": bottom,
                "mitigated_at_index": mit_i,
                "original_index": int(idx),
            }
        )
    return ifvgs


def price_in_ifvg(price: float, ifvgs: list[dict], direction: str) -> bool:
    """Check whether *price* is sitting inside an IFVG zone that matches
    *direction* (``'bullish'`` or ``'bearish'``)."""
    for z in ifvgs:
        if z["direction"] == direction and z["bottom"] <= price <= z["top"]:
            return True
    return False


# ---------------------------------------------------------------------------
# SMT divergence
# ---------------------------------------------------------------------------

def _time_aligned_swing_pairs(
    g_points: pd.DataFrame,
    c_points: pd.DataFrame,
    gold_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    max_bar_gap: int = 15,
) -> list[tuple[int, int]]:
    """Find pairs of swing-point indices where gold and the correlated
    instrument formed swings within *max_bar_gap* bars of each other.

    Returns (gold_idx, corr_idx) pairs, most recent last.
    """
    pairs: list[tuple[int, int]] = []
    g_has_time = "time" in gold_df.columns
    c_has_time = "time" in corr_df.columns

    for gi in g_points.index:
        best_ci: int | None = None
        best_dist = max_bar_gap + 1

        for ci in c_points.index:
            # Prefer time-based alignment when timestamps are available
            if g_has_time and c_has_time:
                gt = gold_df.at[gi, "time"] if gi in gold_df.index else None
                ct = corr_df.at[ci, "time"] if ci in corr_df.index else None
                if gt is not None and ct is not None:
                    diff_minutes = abs((gt - ct).total_seconds()) / 60.0
                    # Allow up to max_bar_gap × 5 minutes for M5 data
                    if diff_minutes <= max_bar_gap * 5:
                        if best_ci is None or diff_minutes < best_dist * 5:
                            best_ci = ci
                            best_dist = int(diff_minutes / 5)
                    continue

            # Fall back to index-based proximity
            dist = abs(gi - ci)
            if dist <= max_bar_gap and dist < best_dist:
                best_ci = ci
                best_dist = dist

        if best_ci is not None:
            pairs.append((gi, best_ci))

    return pairs


def detect_smt_divergence(
    gold_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    swing_length: int = 10,
    max_bar_gap: int = 15,
    lookback_pairs: int = 5,
) -> list[dict]:
    """Smart Money Technique divergence between XAUUSD and a correlated
    instrument (e.g. XAGUSD).

    Improvements over the naive last-2-points approach:
    * **Multi-lookback**: scans at swing_length, swing_length//2 and 3
      to catch divergences at different structural scales.
    * **Time-aligned pairing**: swing points are matched by timestamp
      proximity (not just index position) so that differently-sized
      DataFrames still compare concurrent swings.
    * **Multiple recent pairs**: checks up to *lookback_pairs* consecutive
      swing-point pairs, not just the last two.
    * **Strength score**: returned for each divergence so the strategy
      can prefer higher-quality SMT.

    Returns a list of divergence dicts:
      ``{"direction", "index", "strength", "lookback_used"}``
    """
    if gold_df.empty or corr_df.empty:
        return []

    divergences: list[dict] = []
    seen_indices: set[int] = set()  # deduplicate across lookbacks

    # Scan at multiple structural scales
    for sl in {swing_length, max(3, swing_length // 2), 3}:
        g_sw = get_swing_points(gold_df, sl)
        c_sw = get_swing_points(corr_df, sl)

        # ---- Bullish SMT (swing lows) ----
        g_lows = g_sw[g_sw["HighLow"] == -1].dropna(subset=["Level"])
        c_lows = c_sw[c_sw["HighLow"] == -1].dropna(subset=["Level"])

        pairs = _time_aligned_swing_pairs(
            g_lows, c_lows, gold_df, corr_df, max_bar_gap
        )
        # Compare consecutive pairs
        recent_pairs = pairs[-lookback_pairs:] if len(pairs) > lookback_pairs else pairs
        for i in range(1, len(recent_pairs)):
            gi_prev, ci_prev = recent_pairs[i - 1]
            gi_curr, ci_curr = recent_pairs[i]

            gl_prev = float(g_lows.at[gi_prev, "Level"])
            gl_curr = float(g_lows.at[gi_curr, "Level"])
            cl_prev = float(c_lows.at[ci_prev, "Level"])
            cl_curr = float(c_lows.at[ci_curr, "Level"])

            # Bullish SMT: gold lower low, correlated higher low
            if gl_curr < gl_prev and cl_curr > cl_prev:
                if gi_curr not in seen_indices:
                    # Strength: how much the correlated instrument
                    # *disagreed* with gold (normalised to ~0-1).
                    g_drop = (gl_prev - gl_curr) / gl_prev if gl_prev else 0
                    c_rise = (cl_curr - cl_prev) / cl_prev if cl_prev else 0
                    strength = round(min(1.0, (g_drop + c_rise) * 50), 2)
                    divergences.append({
                        "direction": "bullish",
                        "index": int(gi_curr),
                        "strength": strength,
                        "lookback_used": sl,
                    })
                    seen_indices.add(gi_curr)

        # ---- Bearish SMT (swing highs) ----
        g_highs = g_sw[g_sw["HighLow"] == 1].dropna(subset=["Level"])
        c_highs = c_sw[c_sw["HighLow"] == 1].dropna(subset=["Level"])

        pairs = _time_aligned_swing_pairs(
            g_highs, c_highs, gold_df, corr_df, max_bar_gap
        )
        recent_pairs = pairs[-lookback_pairs:] if len(pairs) > lookback_pairs else pairs
        for i in range(1, len(recent_pairs)):
            gi_prev, ci_prev = recent_pairs[i - 1]
            gi_curr, ci_curr = recent_pairs[i]

            gh_prev = float(g_highs.at[gi_prev, "Level"])
            gh_curr = float(g_highs.at[gi_curr, "Level"])
            ch_prev = float(c_highs.at[ci_prev, "Level"])
            ch_curr = float(c_highs.at[ci_curr, "Level"])

            # Bearish SMT: gold higher high, correlated lower high
            if gh_curr > gh_prev and ch_curr < ch_prev:
                if gi_curr not in seen_indices:
                    g_rise = (gh_curr - gh_prev) / gh_prev if gh_prev else 0
                    c_drop = (ch_prev - ch_curr) / ch_prev if ch_prev else 0
                    strength = round(min(1.0, (g_rise + c_drop) * 50), 2)
                    divergences.append({
                        "direction": "bearish",
                        "index": int(gi_curr),
                        "strength": strength,
                        "lookback_used": sl,
                    })
                    seen_indices.add(gi_curr)

    # Sort by recency (highest index = most recent)
    divergences.sort(key=lambda d: d["index"])
    return divergences


# ---------------------------------------------------------------------------
# Fibonacci extension (79 %)
# ---------------------------------------------------------------------------

def calculate_79_extension(
    swing_high: float,
    swing_low: float,
    direction: str,
) -> float:
    """Return the 79 % extension level of a swing move.

    For a *bullish* setup (after a sweep low) the extension is measured
    from the swing low upward.  For *bearish* it is from the swing high
    downward.
    """
    rng = swing_high - swing_low
    if direction == "bullish":
        return swing_low + rng * 0.79
    return swing_high - rng * 0.79


def price_reached_79_ext(
    df: pd.DataFrame,
    swing_high: float,
    swing_low: float,
    direction: str,
    lookback: int = 10,
) -> bool:
    """Check if recent price reached the 79 % extension."""
    level = calculate_79_extension(swing_high, swing_low, direction)
    tail = df.tail(lookback)
    if direction == "bullish":
        return bool((tail["high"] >= level).any())
    return bool((tail["low"] <= level).any())


# ---------------------------------------------------------------------------
# Equilibrium
# ---------------------------------------------------------------------------

def find_eq_zone(high: float, low: float) -> float:
    """Return the equilibrium (50 %) of a range."""
    return (high + low) / 2.0


def price_at_eq(
    price: float,
    high: float,
    low: float,
    tolerance_pct: float = 0.02,
) -> bool:
    """Return True if *price* is within *tolerance_pct* of the equilibrium."""
    eq = find_eq_zone(high, low)
    rng = high - low
    if rng == 0:
        return False
    return abs(price - eq) / rng <= tolerance_pct


# ---------------------------------------------------------------------------
# FVG zone check
# ---------------------------------------------------------------------------

def price_in_fvg(
    price: float,
    fvg_df: pd.DataFrame,
    direction: str,
    recent_n: int = 30,
) -> bool:
    """Return True if *price* sits inside a recent unmitigated FVG that
    matches *direction*."""
    fvg_val = 1 if direction == "bullish" else -1
    tail = fvg_df.tail(recent_n)
    for idx in tail.index:
        if tail.at[idx, "FVG"] != fvg_val:
            continue
        if pd.notna(tail.at[idx, "MitigatedIndex"]):
            continue  # already mitigated
        top = float(tail.at[idx, "Top"])
        bottom = float(tail.at[idx, "Bottom"])
        if bottom <= price <= top:
            return True
    return False


# ---------------------------------------------------------------------------
# BOS detection helper (recent)
# ---------------------------------------------------------------------------

def recent_bos(
    bos_df: pd.DataFrame,
    direction: str,
    after_index: int = 0,
) -> bool:
    """Return True if a BOS in *direction* occurred at or after *after_index*."""
    bos_val = 1 if direction == "bullish" else -1
    subset = bos_df.loc[after_index:]
    return bool((subset["BOS"] == bos_val).any())


def recent_choch(
    bos_df: pd.DataFrame,
    direction: str,
    after_index: int = 0,
) -> bool:
    """Return True if a CHoCH in *direction* occurred at or after *after_index*."""
    choch_val = 1 if direction == "bullish" else -1
    subset = bos_df.loc[after_index:]
    return bool((subset["CHOCH"] == choch_val).any())


# ---------------------------------------------------------------------------
# Draw-on-liquidity targets (TP)
# ---------------------------------------------------------------------------

def find_liquidity_targets(
    df: pd.DataFrame,
    swing_hl: pd.DataFrame,
    session_levels: list[SessionLevel],
    direction: str,
    current_price: float,
    max_targets: int = 3,
) -> list[float]:
    """Find unswept liquidity pools in the trade direction for TP targeting.

    For a *bullish* trade, look for **highs** above current price that
    haven't been swept.  For *bearish*, look for **lows** below.
    """
    targets: list[float] = []

    # Swing-point targets
    for idx in swing_hl.index:
        val = swing_hl.at[idx, "HighLow"]
        lvl = swing_hl.at[idx, "Level"]
        if pd.isna(val) or pd.isna(lvl):
            continue
        lvl = float(lvl)
        if direction == "bullish" and val == 1 and lvl > current_price:
            targets.append(lvl)
        elif direction == "bearish" and val == -1 and lvl < current_price:
            targets.append(lvl)

    # Session-level targets
    for sl in session_levels:
        if direction == "bullish" and sl.high > current_price:
            targets.append(sl.high)
        elif direction == "bearish" and sl.low < current_price:
            targets.append(sl.low)

    # Sort: nearest first for bullish (ascending), bearish (descending)
    if direction == "bullish":
        targets = sorted(set(targets))
    else:
        targets = sorted(set(targets), reverse=True)

    return targets[:max_targets]


# ---------------------------------------------------------------------------
# Current session helper
# ---------------------------------------------------------------------------

def get_current_session(
    sessions: dict[str, dict[str, str]],
    now: datetime | None = None,
) -> str:
    """Return the name of the active session or ``'off-hours'``."""
    if now is None:
        now = datetime.now(timezone.utc)
    t = now.time()
    for name, cfg in sessions.items():
        sh, sm = (int(x) for x in cfg["start_utc"].split(":"))
        eh, em = (int(x) for x in cfg["end_utc"].split(":"))
        if time(sh, sm) <= t <= time(eh, em):
            return name
    return "off-hours"


def in_kill_zone(sessions: dict[str, dict[str, str]], now: datetime | None = None) -> bool:
    """Return True if current time is within London or New York session."""
    sess = get_current_session(sessions, now)
    return sess in ("london", "new_york")
