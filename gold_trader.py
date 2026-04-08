#!/usr/bin/env python3
"""XAUUSD ICT Smart Money trading bot — MetaApi integration + main loop.

Usage:
    python gold_trader.py               # run with default config (dry-run)
    python gold_trader.py --live        # disable dry-run (real orders)
    python gold_trader.py --once        # single evaluation then exit

Requires environment variables (or .env file):
    METAAPI_TOKEN        — MetaApi auth token
    METAAPI_ACCOUNT_ID   — MetaApi account ID
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time as _time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, parse, request

from gold_strategy import GoldICTStrategy, TradeSignal
import gold_smc as smc_engine
import gold_news

STATE_FILE = "gold_state.json"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = "gold_config.json"
DEFAULT_BASE_URL = "https://mt-client-api-v1.new-york.agiliumtrade.ai"
DEFAULT_MARKET_DATA_URL = "https://mt-market-data-client-api-v1.new-york.agiliumtrade.ai"
DEFAULT_TIMEOUT = 15.0


# ---------------------------------------------------------------------------
# Env / config helpers  (reused from mt5_status.py)
# ---------------------------------------------------------------------------

def load_dotenv() -> None:
    dotenv_path = Path(__file__).resolve().with_name(".env")
    if not dotenv_path.exists():
        return
    for raw in dotenv_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key or key in os.environ:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ[key] = value


def required_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing env var: {name}")
    return val


# ---------------------------------------------------------------------------
# MetaApi HTTP helpers
# ---------------------------------------------------------------------------

def _api_request(
    url: str,
    *,
    token: str,
    method: str = "GET",
    body: dict | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        method=method,
        headers={
            "auth-token": token,
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read().decode("utf-8")
    except error.HTTPError as exc:
        msg = exc.read().decode("utf-8", errors="replace").strip() or exc.reason
        raise RuntimeError(f"MetaApi {exc.code} for {url}: {msg}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"MetaApi error for {url}: {exc}") from exc
    try:
        return json.loads(payload) if payload else None
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from {url}") from exc


# ---------------------------------------------------------------------------
# MetaApi high-level wrappers
# ---------------------------------------------------------------------------

class MetaApiClient:
    """Thin wrapper around the MetaApi REST endpoints we need."""

    def __init__(
        self,
        token: str,
        account_id: str,
        base_url: str = DEFAULT_BASE_URL,
        market_data_url: str = DEFAULT_MARKET_DATA_URL,
    ):
        self.token = token
        self.account_id = account_id
        self.base = base_url.rstrip("/")
        self.market_base = market_data_url.rstrip("/")

    def _url(self, path: str) -> str:
        return f"{self.base}/users/current/accounts/{self.account_id}/{path}"

    def _market_url(self, path: str) -> str:
        return f"{self.market_base}/users/current/accounts/{self.account_id}/{path}"

    # ---- Market data ----

    def get_candles(
        self, symbol: str, timeframe: str, limit: int = 300
    ) -> list[dict]:
        url = self._market_url(
            f"historical-market-data/symbols/{parse.quote(symbol)}"
            f"/timeframes/{timeframe}/candles"
            f"?limit={limit}"
        )
        data = _api_request(url, token=self.token)
        return data if isinstance(data, list) else []

    # ---- Account ----

    def get_account_info(self) -> dict:
        return _api_request(self._url("account-information"), token=self.token)

    def get_positions(self) -> list[dict]:
        data = _api_request(self._url("positions"), token=self.token)
        return data if isinstance(data, list) else []

    # ---- Trading ----

    def place_order(
        self,
        symbol: str,
        direction: str,
        volume: float,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        comment: str = "GoldICT",
    ) -> dict | None:
        action = "ORDER_TYPE_BUY" if direction == "buy" else "ORDER_TYPE_SELL"
        body: dict[str, Any] = {
            "actionType": action,
            "symbol": symbol,
            "volume": volume,
            "comment": comment,
        }
        if stop_loss is not None:
            body["stopLoss"] = round(stop_loss, 2)
        if take_profit is not None:
            body["takeProfit"] = round(take_profit, 2)
        return _api_request(
            self._url("trade"), token=self.token, method="POST", body=body
        )

    def modify_position(
        self,
        position_id: str,
        stop_loss: float | None = None,
        take_profit: float | None = None,
    ) -> dict | None:
        body: dict[str, Any] = {
            "actionType": "POSITION_MODIFY",
            "positionId": position_id,
        }
        if stop_loss is not None:
            body["stopLoss"] = round(stop_loss, 2)
        if take_profit is not None:
            body["takeProfit"] = round(take_profit, 2)
        return _api_request(
            self._url("trade"), token=self.token, method="POST", body=body
        )


# ---------------------------------------------------------------------------
# Position manager (breakeven / trailing)
# ---------------------------------------------------------------------------

def manage_open_positions(
    client: MetaApiClient,
    config: dict,
    dry_run: bool,
    log: logging.Logger,
) -> None:
    """Manage open position SLs: breakeven then progressive trailing stops.

    Trail schedule (measured in multiples of initial SL distance):
      Profit ≥ 1.0 × SL  →  SL moves to breakeven (entry)
      Profit ≥ 2.0 × SL  →  SL trails to +1.0 × SL (lock in 1R)
      Profit ≥ 3.5 × SL  →  SL trails to +2.0 × SL (lock in 2R)
    """
    positions = client.get_positions()
    symbol = config["symbol"]

    # Trail schedule: (profit_multiple, sl_lock_multiple_above_entry)
    TRAIL_LEVELS = [
        (3.5, 2.0),   # highest first so we only apply the best available
        (2.0, 1.0),
        (1.0, 0.0),   # breakeven
    ]

    for pos in positions:
        if pos.get("symbol") != symbol:
            continue
        entry = pos.get("openPrice", 0)
        current = pos.get("currentPrice", 0)
        sl = pos.get("stopLoss")
        pos_type = pos.get("type", "")
        pos_id = pos.get("id", "")

        if not entry or not current or not sl:
            continue

        sl_dist = abs(entry - sl)
        if sl_dist <= 0:
            continue

        is_long = "BUY" in pos_type
        sign = 1 if is_long else -1
        profit_dist = (current - entry) * sign

        # Find the best applicable trail level
        new_sl = float(sl)
        for profit_mult, lock_mult in TRAIL_LEVELS:
            if profit_dist >= profit_mult * sl_dist:
                candidate = round(entry + sign * lock_mult * sl_dist, 2)
                # Only tighten in our favour
                if (is_long and candidate > new_sl) or (not is_long and candidate < new_sl):
                    new_sl = candidate
                break  # apply only the highest reached level

        if new_sl != float(sl):
            log.info(
                "Trailing SL %s: %.2f → %.2f  (profit=%.2f, sl_dist=%.2f)",
                pos_id, sl, new_sl, profit_dist, sl_dist,
            )
            if not dry_run:
                try:
                    client.modify_position(pos_id, stop_loss=new_sl)
                except RuntimeError as exc:
                    log.error("Failed to trail SL for %s: %s", pos_id, exc)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("gold_bot")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Propagate to child loggers
    logging.getLogger("gold_strategy").setLevel(logging.DEBUG)
    logging.getLogger("gold_strategy").parent = logger

    return logger


# ---------------------------------------------------------------------------
# Self-improvement engine
# ---------------------------------------------------------------------------

def _self_improve(
    strategy: "GoldICTStrategy",
    client: "MetaApiClient",
    symbol: str,
    config: dict,
    log: logging.Logger,
) -> None:
    """Analyse recent closed trades and tune strategy parameters.

    Checks the last 10 closed positions for the symbol.
    Adjusts:
    - EQ tolerance (wider if winning, tighter if losing)
    - SL cap (wider if getting stopped too quickly, tighter if losing big)
    - Cooldown (longer if over-trading, shorter if missing moves)
    """
    try:
        # MetaApi history endpoint: get deals from last 7 days
        from datetime import timedelta
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=7)
        history = _api_request(
            client._url(
                f"history/deals?startTime={start.isoformat()}&endTime={end.isoformat()}"
            ),
            token=client.token,
        )
        if not isinstance(history, list) or not history:
            return

        # Filter only closed deals (DEAL_TYPE_SELL for closing longs)
        closed = [
            d for d in history
            if d.get("symbol") == symbol and d.get("profit") is not None
        ]
        if len(closed) < 5:
            return  # Not enough data

        recent = closed[-10:]  # Last 10 closed trades
        profits = [float(d.get("profit", 0)) for d in recent]
        wins = sum(1 for p in profits if p > 0)
        losses = sum(1 for p in profits if p < 0)
        win_rate = wins / len(profits) if profits else 0.5
        avg_win = sum(p for p in profits if p > 0) / max(wins, 1)
        avg_loss = abs(sum(p for p in profits if p < 0)) / max(losses, 1)

        strat = config["strategy"]
        current_eq_tol = strat.get("eq_tolerance_pct", 0.08)
        current_sl_pips = strat.get("max_sl_pips", 30)
        current_cooldown = strategy._signal_cooldown_minutes

        changed = []

        # Win rate adjustment
        if win_rate >= 0.65:
            # Winning well — can be slightly more aggressive
            new_eq = min(0.12, current_eq_tol + 0.01)
            if new_eq != current_eq_tol:
                strat["eq_tolerance_pct"] = new_eq
                changed.append(f"eq_tol {current_eq_tol:.2f}→{new_eq:.2f} (winning)")
        elif win_rate <= 0.35:
            # Losing — tighten EQ, require stronger pullback
            new_eq = max(0.04, current_eq_tol - 0.01)
            if new_eq != current_eq_tol:
                strat["eq_tolerance_pct"] = new_eq
                changed.append(f"eq_tol {current_eq_tol:.2f}→{new_eq:.2f} (losing)")

        # SL cap adjustment based on avg win vs avg loss ratio
        rr_ratio = avg_win / max(avg_loss, 0.01)
        if rr_ratio < 0.8 and current_sl_pips > 20:
            # Losses bigger than wins — tighten SL
            new_sl = max(20, current_sl_pips - 5)
            strat["max_sl_pips"] = new_sl
            changed.append(f"max_sl_pips {current_sl_pips}→{new_sl} (poor R:R)")
        elif rr_ratio > 2.0 and current_sl_pips < 40:
            # Wins much bigger than losses — can widen SL slightly
            new_sl = min(40, current_sl_pips + 5)
            strat["max_sl_pips"] = new_sl
            changed.append(f"max_sl_pips {current_sl_pips}→{new_sl} (great R:R)")

        # Cooldown adjustment based on signal frequency
        if losses > wins * 2 and current_cooldown < 90:
            # Too many losing trades — extend cooldown (be more patient)
            strategy._signal_cooldown_minutes = min(90, current_cooldown + 10)
            changed.append(f"cooldown {current_cooldown}→{strategy._signal_cooldown_minutes}min (too many losses)")

        if changed:
            log.info(
                "[SELF-IMPROVE] WR=%.0f%% AvgW=$%.2f AvgL=$%.2f RR=%.2f | → %s",
                win_rate * 100, avg_win, avg_loss, rr_ratio, " | ".join(changed),
            )
        else:
            log.debug("[SELF-IMPROVE] WR=%.0f%% RR=%.2f — parameters unchanged", win_rate * 100, rr_ratio)

    except Exception as exc:
        log.debug("Self-improve skipped: %s", exc)


# ---------------------------------------------------------------------------
# Yahoo Finance data fallback
# ---------------------------------------------------------------------------

def _yf_to_candles(df: "pd.DataFrame") -> list[dict]:
    """Convert a yfinance DataFrame to our candle dict format."""
    import pandas as pd

    candles: list[dict] = []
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


def fetch_yahoo_candles(log: logging.Logger) -> dict[str, list[dict]] | None:
    """Fetch XAUUSD + Silver data from Yahoo Finance. Returns None on failure."""
    try:
        import pandas as pd
        import yfinance as yf
    except ImportError:
        return None

    data: dict[str, list[dict]] = {}
    try:
        h1 = yf.download("GC=F", period="60d", interval="1h", progress=False)
        if isinstance(h1.columns, pd.MultiIndex):
            h1.columns = h1.columns.get_level_values(0)
        if h1.empty:
            return None
        data["h1"] = _yf_to_candles(h1)
        log.info("Yahoo: Gold H1 — %d candles", len(data["h1"]))

        h4 = h1.resample("4h").agg(
            {"Open": "first", "High": "max", "Low": "min",
             "Close": "last", "Volume": "sum"}
        ).dropna()
        data["h4"] = _yf_to_candles(h4)
        log.info("Yahoo: Gold H4 — %d candles", len(data["h4"]))

        m5 = yf.download("GC=F", period="5d", interval="5m", progress=False)
        if isinstance(m5.columns, pd.MultiIndex):
            m5.columns = m5.columns.get_level_values(0)
        if m5.empty:
            return None
        data["m5"] = _yf_to_candles(m5)
        log.info("Yahoo: Gold M5 — %d candles", len(data["m5"]))

        m1 = yf.download("GC=F", period="1d", interval="1m", progress=False)
        if isinstance(m1.columns, pd.MultiIndex):
            m1.columns = m1.columns.get_level_values(0)
        data["m1"] = _yf_to_candles(m1) if not m1.empty else data["m5"]
        log.info("Yahoo: Gold M1 — %d candles", len(data["m1"]))

        si = yf.download("SI=F", period="5d", interval="5m", progress=False)
        if isinstance(si.columns, pd.MultiIndex):
            si.columns = si.columns.get_level_values(0)
        data["corr"] = _yf_to_candles(si) if not si.empty else []
        log.info("Yahoo: Silver M5 — %d candles", len(data.get("corr", [])))

    except Exception as exc:
        log.error("Yahoo Finance error: %s", exc)
        return None
    return data


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(config_path: str, live: bool = False, once: bool = False) -> int:
    load_dotenv()

    with open(config_path) as f:
        config = json.load(f)

    dry_run = not live and config["execution"].get("dry_run", True)
    interval = config["execution"]["scan_interval_seconds"]
    symbol = config["symbol"]

    log = setup_logging(config["execution"]["log_file"])
    log.info("=== Gold ICT Bot starting ===")
    log.info("Symbol: %s  Dry-run: %s  Interval: %ds", symbol, dry_run, interval)

    # Determine data source
    client: MetaApiClient | None = None
    use_yahoo = False
    try:
        token = required_env("METAAPI_TOKEN")
        account_id = required_env("METAAPI_ACCOUNT_ID")
        client = MetaApiClient(token, account_id)
        log.info("Data source: MetaApi")
    except RuntimeError:
        log.info("MetaApi not configured — using Yahoo Finance")
        use_yahoo = True
        dry_run = True  # force dry-run without broker

    strategy = GoldICTStrategy(config)
    candle_limit = config["execution"]["candle_limit"]
    corr_symbol = config.get("correlated_symbol")

    iteration = 0
    while True:
        iteration += 1
        try:
            log.info("--- Iteration %d ---", iteration)
            balance = 10_000.0

            # ── Fetch data ──────────────────────────────────────────────
            if use_yahoo:
                yf_data = fetch_yahoo_candles(log)
                if yf_data is None:
                    log.warning("Yahoo data unavailable — retrying")
                    if once:
                        break
                    _time.sleep(interval)
                    continue
                h1_candles = yf_data["h1"]
                h4_candles = yf_data.get("h4")
                m5_candles = yf_data["m5"]
                m1_candles = yf_data["m1"]
                corr_candles = yf_data.get("corr") or None
            else:
                assert client is not None
                try:
                    acct = client.get_account_info()
                    balance = float(acct.get("balance", 10_000))
                except RuntimeError:
                    pass

                # Check existing positions
                positions = client.get_positions()
                gold_pos = [p for p in positions if p.get("symbol") == symbol]
                if len(gold_pos) >= config["risk"]["max_positions"]:
                    log.info("Max positions (%d) — managing", len(gold_pos))
                    manage_open_positions(client, config, dry_run, log)
                    if once:
                        break
                    _time.sleep(interval)
                    continue

                h1_candles = client.get_candles(symbol, "1h", candle_limit)
                m5_candles = client.get_candles(symbol, "5m", candle_limit)
                m1_candles = client.get_candles(symbol, "1m", candle_limit)
                try:
                    h4_candles = client.get_candles(symbol, "4h", candle_limit)
                except RuntimeError:
                    h4_candles = None
                corr_candles = None
                if corr_symbol:
                    try:
                        corr_candles = client.get_candles(corr_symbol, "5m", candle_limit)
                    except RuntimeError:
                        pass

            if not h1_candles or not m5_candles or not m1_candles:
                log.warning("Insufficient candle data — retrying")
                if once:
                    break
                _time.sleep(interval)
                continue

            # ── Compute market context for dashboard ─────────────────────
            h1_df = smc_engine.candles_to_df(h1_candles)
            m5_df = smc_engine.candles_to_df(m5_candles)
            last_price = float(h1_df["close"].iloc[-1])
            ema_val = float(smc_engine.compute_ema(h1_df["close"], config["strategy"]["ema_period"]).iloc[-1])
            trend = smc_engine.ema_trend_filter(h1_df, config["strategy"]["ema_period"])
            session = smc_engine.get_current_session(config["sessions"])
            kill_zone = smc_engine.in_kill_zone(config["sessions"])

            # ── News calendar (refresh every 15 min, cached on strategy obj) ───
            now_ts = datetime.now(timezone.utc)
            news_stale = (
                not hasattr(strategy, "_news_events")
                or (now_ts - getattr(strategy, "_news_last_fetch", now_ts)).total_seconds() > 900
            )
            if news_stale:
                try:
                    all_cal = gold_news.fetch_calendar()
                    strategy._news_events = gold_news.get_high_impact_usd(all_cal)
                    strategy._news_last_fetch = now_ts
                    log.debug(
                        "News calendar refreshed: %d high-impact USD events",
                        len(strategy._news_events),
                    )
                except Exception as exc:
                    log.debug("News fetch skipped: %s", exc)
                    if not hasattr(strategy, "_news_events"):
                        strategy._news_events = []

            pause_mins = int(config["strategy"].get("news_pause_minutes", 30))
            news_blackout = False
            news_event_name = ""
            if pause_mins > 0:
                blackout_flag, blackout_ev = gold_news.is_news_blackout(
                    getattr(strategy, "_news_events", []), pause_mins
                )
                if blackout_flag and blackout_ev:
                    news_blackout = True
                    news_event_name = blackout_ev.title

            upcoming_news = gold_news.events_to_dicts(
                gold_news.get_upcoming_events(
                    getattr(strategy, "_news_events", []), hours_ahead=24
                )
            )

            # ── Run strategy ────────────────────────────────────────
            signal = strategy.evaluate(
                h1_candles=h1_candles,
                m5_candles=m5_candles,
                m1_candles=m1_candles,
                h4_candles=h4_candles,
                corr_candles=corr_candles,
                account_balance=balance,
            )

            # Suppress signal during news blackout
            if news_blackout and signal is not None:
                log.warning(
                    "⚠ NEWS BLACKOUT: %s — signal suppressed", news_event_name
                )
                signal = None

            signal_dict = None

            # ── Self-improvement every 20 iterations ────────────────────────
            if iteration % 20 == 0 and client is not None and not use_yahoo:
                _self_improve(strategy, client, symbol, config, log)

            # ── Daily loss guard (reset at midnight UTC) ──────────────────
            today_date = now_ts.date()
            if getattr(strategy, "_day_date", None) != today_date:
                strategy._day_start_balance = balance
                strategy._day_date = today_date
                log.info(
                    "New trading day %s — daily loss counter reset (balance: $%.2f)",
                    today_date, balance,
                )
            daily_start_balance = strategy._day_start_balance
            daily_loss = daily_start_balance - balance
            daily_loss_limit = daily_start_balance * 0.05  # 5% of day-start balance
            if daily_loss >= daily_loss_limit:
                log.warning(
                    "Daily loss limit reached (lost $%.2f / $%.2f) — no new trades today",
                    daily_loss, daily_loss_limit,
                )
                signal = None

            if signal is not None:
                log.info(
                    ">>> 3-TP SIGNAL: %s @ %.2f  SL=%.2f  TP1=%.2f TP2=%.2f TP3=%.2f  lot=%.2f  Q=%.2f",
                    signal.direction.upper(), signal.entry_price,
                    signal.stop_loss, signal.tp1, signal.tp2, signal.tp3,
                    signal.lot_size, signal.quality,
                )
                signal_dict = {
                    "direction": signal.direction,
                    "entry": signal.entry_price,
                    "sl": signal.stop_loss,
                    "tp": signal.take_profit,
                    "tp1": signal.tp1, "tp2": signal.tp2, "tp3": signal.tp3,
                    "lot": signal.lot_size,
                    "quality": signal.quality,
                    "reason": signal.reason,
                    "time": datetime.now(timezone.utc).isoformat(),
                }
                if dry_run:
                    log.info("[DRY RUN] 3 orders not placed.")
                elif client is not None:
                    # Place 3 separate orders: TP1, TP2, TP3
                    for label, tp_val in [
                        ("TP1", signal.tp1),
                        ("TP2", signal.tp2),
                        ("TP3", signal.tp3),
                    ]:
                        try:
                            result = client.place_order(
                                symbol=symbol,
                                direction=signal.direction,
                                volume=signal.lot_size,
                                stop_loss=signal.stop_loss,
                                take_profit=tp_val,
                                comment=f"ICT_{label}",
                            )
                            code = result.get('stringCode', '') if result else ''
                            if code == 'TRADE_RETCODE_DONE':
                                log.info("%s order placed: %s", label, result.get('positionId', ''))
                            else:
                                log.error("%s order failed: %s", label, result)
                        except RuntimeError as exc:
                            log.error("%s order error: %s", label, exc)
            else:
                log.info("No signal this iteration.")

            # Manage existing positions
            if client is not None and not use_yahoo:
                manage_open_positions(client, config, dry_run, log)

            # ── Write state for dashboard ────────────────────────────
            setups_list = []
            for s in strategy.active_setups:
                setups_list.append({
                    "direction": s.direction,
                    "sweep_level": s.sweep.level_swept,
                    "sweep_wick": s.sweep.sweep_wick,
                    "session": s.sweep.session,
                    "step2b": s.step2b_applies,
                    "s2": {"done": s.step2_done, "type": s.step2_type},
                    "s3": {"done": s.step3_done, "type": s.step3_type},
                    "s4": {"done": s.step4_done, "type": s.step4_type},
                    "complete": s.is_complete(),
                })
            # Fetch open positions for dashboard
            open_positions = []
            if client is not None and not use_yahoo:
                try:
                    raw_pos = client.get_positions()
                    for p in raw_pos:
                        if p.get("symbol") == symbol:
                            open_positions.append({
                                "id": p.get("id"),
                                "type": p.get("type", ""),
                                "volume": p.get("volume"),
                                "open_price": p.get("openPrice"),
                                "current_price": p.get("currentPrice"),
                                "profit": p.get("profit"),
                                "sl": p.get("stopLoss"),
                                "tp": p.get("takeProfit"),
                                "comment": p.get("comment", ""),
                            })
                except RuntimeError:
                    pass

            state = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "iteration": iteration,
                "symbol": symbol,
                "price": last_price,
                "ema80": round(ema_val, 2),
                "trend": trend,
                "session": session,
                "kill_zone": kill_zone,
                "balance": balance,
                "daily_loss": round(getattr(strategy, "_day_start_balance", balance) - balance, 2),
                "daily_loss_limit": round(getattr(strategy, "_day_start_balance", balance) * 0.05, 2),
                "dry_run": dry_run,
                "data_source": "yahoo" if use_yahoo else "metaapi",
                "setups": setups_list,
                "signal": signal_dict,
                "signal_log": getattr(strategy, "_signal_log", []),
                "open_positions": open_positions,
                "upcoming_news": upcoming_news,
                "news_blackout": news_blackout,
                "news_event": news_event_name,
            }
            # Append to signal log
            if signal_dict:
                if not hasattr(strategy, '_signal_log'):
                    strategy._signal_log = []
                strategy._signal_log.append(signal_dict)
                strategy._signal_log = strategy._signal_log[-50:]  # keep last 50
                state["signal_log"] = strategy._signal_log
            try:
                with open(STATE_FILE, "w") as sf:
                    json.dump(state, sf, indent=2, default=str)
            except Exception:
                pass

        except KeyboardInterrupt:
            log.info("Interrupted by user.")
            break
        except Exception as exc:
            log.exception("Unhandled error: %s", exc)

        if once:
            break
        _time.sleep(interval)

    log.info("=== Gold ICT Bot stopped ===")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="XAUUSD ICT Smart Money Trading Bot")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"Path to config JSON (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Disable dry-run — place real orders",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single evaluation cycle then exit",
    )
    args = parser.parse_args()
    return run(args.config, live=args.live, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())
