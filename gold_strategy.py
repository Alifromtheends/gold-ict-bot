"""ICT Smart Money Concepts strategy orchestrator for XAUUSD.

Implements the 6-step entry model:
  1. Liquidity sweep on H4 / H1
  2. M5 confirmation  (BOS / IFVG / SMT / 79 % ext)
  3. M5 continuation  (EQ / FVG, or SMT if Step 2b)
  4. M1 final confirmation (BOS / IFVG / SMT / 79 % ext)
  5. Entry signal with SL at sweep wick
  6. TP — target previous draws on liquidity

Additional filter: EMA-80 trend filter on H1.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

import gold_smc as smc_engine

log = logging.getLogger("gold_strategy")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TradeSignal:
    direction: str          # "buy" or "sell"
    entry_price: float
    stop_loss: float
    take_profit: float      # TP3 (primary / furthest)
    tp1: float              # 100 pips from entry
    tp2: float              # 200 pips from entry
    tp3: float              # 400 pips from entry
    lot_size: float
    quality: float          # 0–1 confidence score
    reason: str


@dataclass
class SetupState:
    """Tracks the progress of a single potential trade setup."""
    sweep: smc_engine.LiquiditySweep
    direction: str  # "bullish" or "bearish"
    created_at: datetime
    expires_at: datetime

    # Step tracking
    step2_done: bool = False
    step2_type: str = ""
    step2b_applies: bool = False

    step3_done: bool = False
    step3_type: str = ""

    step4_done: bool = False
    step4_type: str = ""

    # Displacement range (set after Step 2 to measure EQ / 79 %)
    displacement_high: float = 0.0
    displacement_low: float = 0.0

    def is_expired(self, now: datetime) -> bool:
        if self.expires_at.tzinfo is None:
            return now.replace(tzinfo=None) > self.expires_at
        return now > self.expires_at

    def is_complete(self) -> bool:
        return self.step2_done and self.step3_done and self.step4_done


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

class GoldICTStrategy:
    """Stateful strategy that evaluates the 6-step ICT model each tick."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.strat = config["strategy"]
        self.risk = config["risk"]
        self.sessions = config["sessions"]
        self.active_setups: list[SetupState] = []
        # Cooldown: track last signal time per direction to avoid spam
        self._last_signal_time: dict[str, datetime] = {}
        self._signal_cooldown_minutes: int = 60  # min gap between same-direction signals (FAULT 4 FIX)

    # ----- public API -----

    def evaluate(
        self,
        h1_candles: list[dict],
        m5_candles: list[dict],
        m1_candles: list[dict],
        h4_candles: list[dict] | None = None,
        corr_candles: list[dict] | None = None,
        account_balance: float = 10_000.0,
        current_time: datetime | None = None,
    ) -> TradeSignal | None:
        """Run the full evaluation pipeline. Returns a *TradeSignal* when all
        six steps are satisfied, otherwise ``None``.

        Pass *current_time* in backtests so that time-based logic (expiry,
        cooldowns, session detection) uses the simulated bar timestamp rather
        than the real wall-clock time.
        """

        now = current_time if current_time is not None else datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        # Convert candles to DataFrames
        h1_df = smc_engine.candles_to_df(h1_candles)
        m5_df = smc_engine.candles_to_df(m5_candles)
        m1_df = smc_engine.candles_to_df(m1_candles)
        h4_df = smc_engine.candles_to_df(h4_candles) if h4_candles else None
        corr_df = smc_engine.candles_to_df(corr_candles) if corr_candles else None

        # ---- Step 0: EMA-80 trend filter on H1 ----
        trend = smc_engine.ema_trend_filter(h1_df, self.strat["ema_period"])
        if trend == "neutral":
            log.debug("EMA-80 filter: neutral — no trade")
            return None

        # ---- ADX momentum filter: skip ranging markets ----
        if self.strat.get("adx_filter", True):
            atr_period = self.strat.get("atr_period", 14)
            adx_thresh = float(self.strat.get("adx_threshold", 20.0))
            if not smc_engine.adx_strong_trend(h1_df, period=atr_period, threshold=adx_thresh):
                adx_val = float(smc_engine.compute_adx(h1_df, atr_period).iloc[-1])
                log.debug("ADX filter: %.1f < %.1f (ranging) — no trade", adx_val, adx_thresh)
                return None

        # ---- MACD zero-line filter: confirm momentum alignment ----
        if self.strat.get("macd_filter", True):
            if not smc_engine.macd_aligned(
                h1_df,
                trend,
                tolerance=float(self.strat.get("macd_tolerance", 5.0)),
            ):
                log.debug("MACD filter: not aligned with %s trend — no trade", trend)
                return None

        # Kill-zone filter
        if self.strat.get("kill_zones_only") and not smc_engine.in_kill_zone(
            self.sessions, now
        ):
            log.debug("Outside kill zone — skipping")
            return None

        # Purge setups that have expired relative to *now* (simulated or real)
        self.active_setups = [s for s in self.active_setups if not s.is_expired(now)]

        # ---- Step 1: Detect liquidity sweeps on H1 (and H4 if available) ----
        # FAULT 3 FIX: pass BOTH directions — EMA filter allows trend side,
        # but we also detect counter-trend sweeps when EMA is near neutral (within 0.5%)
        ema_val = smc_engine.compute_ema(h1_df["close"], self.strat["ema_period"]).iloc[-1]
        ema_gap_pct = abs(float(h1_df["close"].iloc[-1]) - float(ema_val)) / float(ema_val)
        allow_both = ema_gap_pct < 0.005  # within 0.5% of EMA → allow both directions
        self._detect_new_sweeps(h1_df, h4_df, now, trend, allow_both=allow_both)

        # ---- Steps 2-4: Advance existing setups ----
        for setup in self.active_setups:
            if setup.is_complete():
                continue
            if not setup.step2_done:
                self._step2_confirm(setup, m5_df, corr_df)
            if setup.step2_done and not setup.step3_done:
                self._step3_continuation(setup, m5_df, corr_df)
            if setup.step3_done and not setup.step4_done:
                self._step4_entry(setup, m1_df, corr_df)

        # ---- Step 5 & 6: Generate signal from first complete setup ----
        for setup in self.active_setups:
            if not setup.is_complete():
                continue
            # Cooldown check — prevent same-direction signals within N minutes
            last = self._last_signal_time.get(setup.direction)
            if last is not None:
                elapsed = (now - last).total_seconds() / 60
                if elapsed < self._signal_cooldown_minutes:
                    log.debug(
                        "Signal cooldown active for %s (%.0f min remaining)",
                        setup.direction,
                        self._signal_cooldown_minutes - elapsed,
                    )
                    continue
            signal = self._generate_signal(
                setup, h1_df, m1_df, account_balance
            )
            if signal is not None:
                self._last_signal_time[setup.direction] = now
                self.active_setups.remove(setup)
                return signal

        return None

    # ----- Step 1 -----

    def _sweep_quality(self, sw: smc_engine.LiquiditySweep, trend: str) -> float:
        """Score sweep quality 0–1. Higher = better entry candidate."""
        score = 0.5  # base
        # Same-session sweeps are higher quality (2b adds uncertainty)
        if not sw.is_different_session:
            score += 0.2
        # Session-based weighting: NY and London are best
        if sw.session in ("london", "new_york"):
            score += 0.15
        elif sw.session == "asian":
            score += 0.05
        # Wick size relative to level: larger wick = more liquidity taken
        wick_dist = abs(sw.sweep_wick - sw.level_swept)
        if wick_dist >= 5:
            score += 0.1
        elif wick_dist >= 2:
            score += 0.05
        return min(1.0, score)

    def _detect_new_sweeps(
        self,
        h1_df: pd.DataFrame,
        h4_df: pd.DataFrame | None,
        now: datetime,
        trend: str,
        allow_both: bool = False,
    ) -> None:
        swing_lookback = self.strat["swing_lookback_htf"]
        current_session = smc_engine.get_current_session(self.sessions, now)
        expiry = timedelta(minutes=self.strat["setup_expiry_minutes"])

        candidates: list[tuple[float, smc_engine.LiquiditySweep]] = []

        for df in ([h1_df] if h4_df is None else [h4_df, h1_df]):
            swing_hl = smc_engine.get_swing_points(df, swing_lookback)
            sess_levels = smc_engine.detect_session_levels(df, self.sessions)
            sweeps = smc_engine.detect_liquidity_sweeps(
                df, sess_levels, swing_hl, current_session, lookback=3
            )
            for sw in sweeps:
                # FAULT 3 FIX: allow both directions near EMA
                if not allow_both:
                    if trend == "bullish" and sw.direction != "bullish":
                        continue
                    if trend == "bearish" and sw.direction != "bearish":
                        continue
                # Skip if already tracked
                if any(
                    abs(s.sweep.level_swept - sw.level_swept) < 0.5
                    and s.direction == sw.direction
                    for s in self.active_setups
                ):
                    continue
                quality = self._sweep_quality(sw, trend)
                candidates.append((quality, sw))

        if not candidates:
            return

        # Only add the single highest-quality sweep per cycle
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_quality, best_sw = candidates[0]
        self.active_setups.append(
            SetupState(
                sweep=best_sw,
                direction=best_sw.direction,
                created_at=now,
                expires_at=now + expiry,
                step2b_applies=best_sw.is_different_session,
            )
        )
        log.info(
            "Step 1: %s sweep at %.2f (session=%s 2b=%s quality=%.2f) — best of %d candidates",
            best_sw.direction, best_sw.level_swept,
            best_sw.session, best_sw.is_different_session,
            best_quality, len(candidates),
        )

    # ----- Step 2 -----

    def _check_bos_or_choch(
        self,
        bos_df: pd.DataFrame,
        direction: str,
        after_index: int,
    ) -> str | None:
        """Check for BOS or CHoCH in *direction*. Returns type or None."""
        if smc_engine.recent_bos(bos_df, direction, after_index=after_index):
            return "bos"
        if smc_engine.recent_choch(bos_df, direction, after_index=after_index):
            return "choch"
        return None

    def _step2_confirm(
        self,
        setup: SetupState,
        m5_df: pd.DataFrame,
        corr_df: pd.DataFrame | None,
    ) -> None:
        """M5 confirmation: BOS / CHoCH / IFVG / SMT / 79 % extension."""
        direction = setup.direction
        swing_len = self.strat["swing_lookback_ltf"]

        swing_hl = smc_engine.get_swing_points(m5_df, swing_len)
        bos_df = smc_engine.get_bos_choch(m5_df, swing_hl)
        fvg_df = smc_engine.get_fvg(m5_df)
        ifvgs = smc_engine.detect_ifvg(m5_df, fvg_df)
        after = max(0, len(m5_df) - 20)

        # BOS or CHoCH
        struct = self._check_bos_or_choch(bos_df, direction, after)
        if struct:
            setup.step2_done = True
            setup.step2_type = struct
        # IFVG
        elif smc_engine.price_in_ifvg(m5_df["close"].iloc[-1], ifvgs, direction):
            setup.step2_done = True
            setup.step2_type = "ifvg"
        # SMT divergence
        elif corr_df is not None:
            smt = smc_engine.detect_smt_divergence(m5_df, corr_df, swing_len)
            if any(d["direction"] == direction for d in smt):
                setup.step2_done = True
                setup.step2_type = "smt"
        # 79 % extension
        if not setup.step2_done:
            highs = swing_hl[swing_hl["HighLow"] == 1].dropna(subset=["Level"])
            lows = swing_hl[swing_hl["HighLow"] == -1].dropna(subset=["Level"])
            if not highs.empty and not lows.empty:
                sh = float(highs["Level"].iloc[-1])
                sl = float(lows["Level"].iloc[-1])
                if smc_engine.price_reached_79_ext(m5_df, sh, sl, direction, lookback=10):
                    setup.step2_done = True
                    setup.step2_type = "79ext"

        if setup.step2_done:
            # Displacement = the impulsive move AFTER the sweep wick
            # Use last 10 candles to capture the actual displacement move
            recent = m5_df.tail(10)
            setup.displacement_high = float(recent["high"].max())
            setup.displacement_low = float(recent["low"].min())
            log.info("Step 2: confirmed via %s", setup.step2_type)

    # ----- Step 3 -----

    def _step3_continuation(
        self,
        setup: SetupState,
        m5_df: pd.DataFrame,
        corr_df: pd.DataFrame | None,
    ) -> None:
        """M5 continuation confirmation: EQ / FVG / SMT.

        Uses a graduated EQ tolerance so we don't block on minor
        distance differences, and expands FVG search window.
        """
        direction = setup.direction
        price = float(m5_df["close"].iloc[-1])
        swing_len = self.strat["swing_lookback_ltf"]
        fvg_df = smc_engine.get_fvg(m5_df)

        # ── FVG check (best signal — price in imbalance zone) ──
        if smc_engine.price_in_fvg(price, fvg_df, direction, recent_n=80):
            setup.step3_done = True
            setup.step3_type = "fvg"
            log.info("Step 3: confirmed — price in FVG")
            return

        # ── EQ check with progressive tolerance ──
        # Try strict first, then relax up to 50% (any pullback qualifies)
        for tol in (0.08, 0.20, 0.50):
            if smc_engine.price_at_eq(
                price,
                setup.displacement_high,
                setup.displacement_low,
                tolerance_pct=tol,
            ):
                setup.step3_done = True
                setup.step3_type = f"eq(tol={int(tol*100)}%)"
                log.info("Step 3: confirmed — price at EQ tol=%d%%", int(tol * 100))
                return

        # ── SMT divergence (valid for all setups as fallback) ──
        if corr_df is not None:
            smt = smc_engine.detect_smt_divergence(m5_df, corr_df, swing_len)
            matching = [d for d in smt if d["direction"] == direction]
            if matching:
                best = max(matching, key=lambda d: d.get("strength", 0))
                setup.step3_done = True
                setup.step3_type = f"smt(s={best.get('strength', '?')})"
                log.info(
                    "Step 3: confirmed via SMT (strength=%s, lookback=%s)",
                    best.get("strength"), best.get("lookback_used"),
                )

    # ----- Step 4 -----

    def _step4_entry(
        self,
        setup: SetupState,
        m1_df: pd.DataFrame,
        corr_df: pd.DataFrame | None,
    ) -> None:
        """M1 final confirmation: BOS / CHoCH / IFVG / SMT / 79 % ext."""
        direction = setup.direction
        swing_len = self.strat["swing_lookback_ltf"]

        swing_hl = smc_engine.get_swing_points(m1_df, swing_len)
        bos_df = smc_engine.get_bos_choch(m1_df, swing_hl)
        fvg_df = smc_engine.get_fvg(m1_df)
        ifvgs = smc_engine.detect_ifvg(m1_df, fvg_df)
        after = max(0, len(m1_df) - 20)

        # BOS or CHoCH
        struct = self._check_bos_or_choch(bos_df, direction, after)
        if struct:
            setup.step4_done = True
            setup.step4_type = struct
        # IFVG
        elif smc_engine.price_in_ifvg(m1_df["close"].iloc[-1], ifvgs, direction):
            setup.step4_done = True
            setup.step4_type = "ifvg"
        # SMT
        elif corr_df is not None:
            smt = smc_engine.detect_smt_divergence(m1_df, corr_df, swing_len)
            if any(d["direction"] == direction for d in smt):
                setup.step4_done = True
                setup.step4_type = "smt"
        # 79 % extension
        if not setup.step4_done:
            highs = swing_hl[swing_hl["HighLow"] == 1].dropna(subset=["Level"])
            lows = swing_hl[swing_hl["HighLow"] == -1].dropna(subset=["Level"])
            if not highs.empty and not lows.empty:
                sh = float(highs["Level"].iloc[-1])
                sl = float(lows["Level"].iloc[-1])
                if smc_engine.price_reached_79_ext(m1_df, sh, sl, direction, lookback=10):
                    setup.step4_done = True
                    setup.step4_type = "79ext"

        if setup.step4_done:
            log.info("Step 4: M1 confirmed via %s", setup.step4_type)

    # ----- Steps 5 & 6 -----

    def _generate_signal(
        self,
        setup: SetupState,
        h1_df: pd.DataFrame,
        m1_df: pd.DataFrame,
        balance: float,
    ) -> TradeSignal | None:
        """Create a 3-TP TradeSignal from a confirmed setup.

        3 simultaneous orders will be placed:
          TP1 = 100 pips ($10) — quick profit
          TP2 = 200 pips ($20) — medium target
          TP3 = 400 pips ($40) — full draw-on-liquidity
        All share the same SL at the sweep wick.
        """
        direction = setup.direction
        entry_price = float(m1_df["close"].iloc[-1])
        sign = 1 if direction == "bullish" else -1

        # SL at sweep wick (already validated direction in step 2/3/4)
        stop_loss = setup.sweep.sweep_wick
        sl_distance = abs(entry_price - stop_loss)

        # ── Validate SL side ──
        if direction == "bullish" and stop_loss >= entry_price:
            log.warning("SL above entry for BUY — stale setup, skipping")
            return None
        if direction == "bearish" and stop_loss <= entry_price:
            log.warning("SL below entry for SELL — stale setup, skipping")
            return None

        # ── ATR-based dynamic SL cap ──
        # Use ATR × multiplier for a volatility-adjusted maximum SL distance.
        # This replaces the crude fixed-pip cap with one that adapts to current
        # market conditions (Gold H1 ATR is typically $5–20).
        atr_period = self.strat.get("atr_period", 14)
        atr_mult = float(self.strat.get("atr_sl_multiplier", 1.5))
        atr_val = float(smc_engine.compute_atr(h1_df, atr_period).iloc[-1])
        hard_cap = self.risk.get("max_sl_dollars", 80.0)
        min_sl = self.risk.get("min_sl_dollars", 2.0)

        if atr_val > 0:
            # Target SL = ATR × multiplier, bounded by hard dollar cap
            max_sl = min(atr_val * atr_mult, hard_cap)
        else:
            # Fallback: fixed pip cap (legacy)
            max_sl = min(self.strat.get("max_sl_pips", 30) * 0.10, hard_cap)

        if sl_distance > max_sl:
            stop_loss = round(entry_price - sign * max_sl, 2)
            sl_distance = max_sl
            log.debug(
                "SL capped to ATR-based: %.2f (ATR=%.2f × %.1f)",
                max_sl, atr_val, atr_mult,
            )
        if sl_distance < min_sl:
            log.warning("SL too tight after cap (%.2f) — skipping", sl_distance)
            return None

        # ── FAULT 2 FIX: TPs relative to SL (not fixed pips) ──
        # TP1 = 1.5 × SL  (1.5:1 R:R — enough distance to avoid broker min-stop rejection)
        # TP2 = 3.0 × SL  (3:1 R:R)
        # TP3 = 5.0 × SL  (5:1 R:R — or nearest liquidity draw)
        tp1 = round(entry_price + sign * sl_distance * 1.5, 2)
        tp2 = round(entry_price + sign * sl_distance * 3.0, 2)
        tp3 = round(entry_price + sign * sl_distance * 5.0, 2)

        # Optionally anchor TP3 to nearest liquidity draw if closer
        swing_hl = smc_engine.get_swing_points(h1_df, self.strat["swing_lookback_htf"])
        sess_levels = smc_engine.detect_session_levels(h1_df, self.sessions)
        liq_targets = smc_engine.find_liquidity_targets(
            h1_df, swing_hl, sess_levels, direction, entry_price, max_targets=3
        )
        if liq_targets:
            nearest = liq_targets[0]
            nearest_dist = abs(nearest - entry_price)
            # Only use if between TP2 and TP3 range (don't tighten below TP2)
            if abs(tp2 - entry_price) < nearest_dist <= abs(tp3 - entry_price):
                tp3 = round(nearest, 2)

        # Final R:R confirmation (TP1 must be ≥ 0.9:1)
        rr1 = abs(tp1 - entry_price) / sl_distance if sl_distance > 0 else 0
        if rr1 < 0.9:
            log.warning("R:R TP1=%.2f still too low — skipping", rr1)
            return None

        lot_size = self._calculate_lot_size(balance, sl_distance)
        quality = self._sweep_quality(setup.sweep, direction)
        trade_dir = "buy" if direction == "bullish" else "sell"
        rr3 = abs(tp3 - entry_price) / sl_distance if sl_distance > 0 else 0

        reason = (
            f"Sweep {setup.sweep.session} lvl {setup.sweep.level_swept:.2f} | "
            f"S2={setup.step2_type} S3={setup.step3_type} S4={setup.step4_type} | "
            f"SL={sl_distance:.1f}$ TP1={tp1:.2f} TP2={tp2:.2f} TP3={tp3:.2f} R:R3={rr3:.1f} Q={quality:.2f}"
        )
        log.info(
            "SIGNAL %s @ %.2f  SL=%.2f  TP1=%.2f TP2=%.2f TP3=%.2f  lot=%.2f  Q=%.2f",
            trade_dir, entry_price, stop_loss, tp1, tp2, tp3, lot_size, quality,
        )

        return TradeSignal(
            direction=trade_dir,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=tp3,
            tp1=tp1, tp2=tp2, tp3=tp3,
            lot_size=lot_size,
            quality=quality,
            reason=reason,
        )

    def _calculate_lot_size(self, balance: float, sl_distance: float) -> float:
        """Risk-based position sizing.

        For Gold (XAUUSD): 1 standard lot = 100 oz.
        $1 move in price = $100 per standard lot.
        """
        risk_amount = balance * self.risk["risk_pct"]
        if sl_distance <= 0:
            return self.risk["default_lot"]
        lot = risk_amount / (sl_distance * 100.0)
        lot = max(0.01, round(lot, 2))
        return lot
