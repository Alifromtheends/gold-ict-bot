#!/usr/bin/env python3
"""
WeatherBet — Polymarket Weather Trading Bot
============================================
Finds mispriced temperature markets on Polymarket using:
  - ECMWF + GFS forecasts  (Open-Meteo, FREE, no key)
  - METAR real-time obs     (Aviation Weather, FREE, no key)
  - Expected Value filter   (only enter if math is positive)
  - Kelly Criterion sizing  (scales with forecast confidence)
  - Stop-loss + trailing    (20% hard stop, moves to breakeven at +20%)
  - Self-calibration        (learns forecast accuracy per city over time)

KEY INSIGHT: Every Polymarket weather market resolves on a specific
airport METAR station — NOT city center. Using city center = 3-8°F error.

Usage:
  python weatherbet.py           # start — scans every hour
  python weatherbet.py status    # balance + open positions
  python weatherbet.py report    # resolved markets full breakdown
  python weatherbet.py test      # test forecasts without trading
"""

from __future__ import annotations

import os, re, sys, json, math, time, argparse, requests
from datetime import datetime, timezone, timedelta
from pathlib import Path
from dotenv import load_dotenv
from weather_intel import WeatherIntel

load_dotenv()

# Shared WeatherIntel instance (used for richer forecasts + world alerts)
_WI = WeatherIntel()

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DIR      = Path(__file__).parent
CFG_FILE = DIR / "config.json"
DATA_DIR = DIR / "data"
MKT_DIR  = DATA_DIR / "markets"
CAL_FILE = DATA_DIR / "calibration.json"

def _default_config() -> dict:
    return {
        "balance":          80.0,   # starting USDC bankroll
        "max_bet":          10.0,   # max USDC per single trade
        "min_ev":           0.05,   # min expected value (5%) to enter
        "max_price":        0.45,   # never buy above 45¢ (edge too small)
        "min_volume":       500,    # skip markets with less USDC volume
        "min_hours":        2.0,    # don't enter < 2h to resolution
        "max_hours":        72.0,   # don't enter > 72h out
        "kelly_fraction":   0.25,   # quarter-Kelly for safety
        "max_slippage":     0.04,   # skip if yes+no spread > $0.04
        "scan_interval":    3600,   # scan every hour (seconds)
        "calibration_min":  20,     # resolved trades before using calibration
        "sigma_default":    2.5,    # default forecast uncertainty °F
        "stop_loss_pct":    0.20,   # 20% stop-loss below entry
        "breakeven_pct":    0.20,   # move stop to breakeven at +20% gain
        "dry_run":          False,  # True = never place real orders
    }

def load_cfg() -> dict:
    if not CFG_FILE.exists():
        cfg = _default_config()
        CFG_FILE.write_text(json.dumps(cfg, indent=2))
    with open(CFG_FILE) as f:
        cfg = json.load(f)
    # Back-fill any new keys
    for k, v in _default_config().items():
        cfg.setdefault(k, v)
    return cfg

CFG = load_cfg()

# ─────────────────────────────────────────────────────────────────────────────
# COLORS & LOGGING
# ─────────────────────────────────────────────────────────────────────────────

class C:
    G="\033[92m"; Y="\033[93m"; R="\033[91m"
    B="\033[94m"; M="\033[95m"; CY="\033[96m"
    DIM="\033[90m"; BOLD="\033[1m"; RST="\033[0m"

def ok(m):   print(f"{C.G}  ✅ {m}{C.RST}")
def warn(m): print(f"{C.Y}  ⚠️  {m}{C.RST}")
def bad(m):  print(f"{C.R}  ❌ {m}{C.RST}")
def info(m): print(f"{C.B}  ℹ️  {m}{C.RST}")
def dim(m):  print(f"{C.DIM}     {m}{C.RST}")
def trade(m):print(f"{C.G}{C.BOLD}  📊 {m}{C.RST}")

# ─────────────────────────────────────────────────────────────────────────────
# TELEGRAM
# ─────────────────────────────────────────────────────────────────────────────

TG_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID",   "")

def tg(text: str) -> None:
    """Fire-and-forget Telegram notification."""
    if not TG_TOKEN or not TG_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=5,
        )
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────────────
# AIRPORT STATION COORDINATES
# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL: Polymarket weather markets resolve on airport METAR stations.
# Using city center coordinates = 3-8°F error = guaranteed bad trades.
# Each entry: exact lat/lon of the airport + ICAO station code.

LOCATIONS: dict[str, dict] = {
    # ── United States ────────────────────────────────────────────────────────
    "new-york":    {"lat": 40.7772, "lon": -73.8726, "station": "KLGA", "name": "New York"},
    "chicago":     {"lat": 41.9742, "lon": -87.9073, "station": "KORD", "name": "Chicago"},
    "miami":       {"lat": 25.7959, "lon": -80.2870, "station": "KMIA", "name": "Miami"},
    "dallas":      {"lat": 32.8471, "lon": -96.8518, "station": "KDAL", "name": "Dallas"},
    "seattle":     {"lat": 47.4502, "lon":-122.3088, "station": "KSEA", "name": "Seattle"},
    "atlanta":     {"lat": 33.6407, "lon": -84.4277, "station": "KATL", "name": "Atlanta"},
    "los-angeles": {"lat": 33.9425, "lon":-118.4081, "station": "KLAX", "name": "Los Angeles"},
    "phoenix":     {"lat": 33.4373, "lon":-112.0078, "station": "KPHX", "name": "Phoenix"},
    "denver":      {"lat": 39.8561, "lon":-104.6737, "station": "KDEN", "name": "Denver"},
    "boston":      {"lat": 42.3631, "lon": -71.0064, "station": "KBOS", "name": "Boston"},
    # ── Europe ───────────────────────────────────────────────────────────────
    "london":      {"lat": 51.5048, "lon":   0.0495, "station": "EGLC", "name": "London"},
    "paris":       {"lat": 49.0097, "lon":   2.5478, "station": "LFPG", "name": "Paris"},
    "berlin":      {"lat": 52.3667, "lon":  13.5033, "station": "EDDB", "name": "Berlin"},
    "amsterdam":   {"lat": 52.3086, "lon":   4.7639, "station": "EHAM", "name": "Amsterdam"},
    # ── Asia ─────────────────────────────────────────────────────────────────
    "tokyo":       {"lat": 35.5494, "lon": 139.7798, "station": "RJTT", "name": "Tokyo"},
    "singapore":   {"lat":  1.3644, "lon": 103.9915, "station": "WSSS", "name": "Singapore"},
    "dubai":       {"lat": 25.2532, "lon":  55.3657, "station": "OMDB", "name": "Dubai"},
    # ── South America ────────────────────────────────────────────────────────
    "sao-paulo":   {"lat":-23.4356, "lon": -46.4731, "station": "SBGR", "name": "São Paulo"},
    # ── Oceania ──────────────────────────────────────────────────────────────
    "sydney":      {"lat":-33.9399, "lon": 151.1753, "station": "YSSY", "name": "Sydney"},
    "melbourne":   {"lat":-37.6690, "lon": 144.8410, "station": "YMML", "name": "Melbourne"},
}

MONTHS = ["january","february","march","april","may","june",
          "july","august","september","october","november","december"]

# ─────────────────────────────────────────────────────────────────────────────
# CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

def load_cal() -> dict:
    if CAL_FILE.exists():
        with open(CAL_FILE) as f:
            return json.load(f)
    return {}

def save_cal(c: dict):
    DATA_DIR.mkdir(exist_ok=True)
    with open(CAL_FILE, "w") as f:
        json.dump(c, f, indent=2)

def city_sigma(city: str, cal: dict) -> float:
    """
    Forecast uncertainty (sigma °F) for a city.
    More resolved trades → lower sigma → higher confidence → bigger Kelly bet.
    Uncalibrated: sigma_default (2.5°F). Well-calibrated: ~1.0-1.5°F.
    """
    d = cal.get(city, {})
    n = d.get("trades", 0)
    if n < CFG["calibration_min"]:
        return CFG["sigma_default"]
    acc = d.get("accuracy", 0.5)
    # Map: 90% accuracy → sigma ~1.0, 50% → sigma ~3.0
    return round(max(0.8, 3.5 - acc * 2.5), 2)

def update_cal(city: str, correct: bool, cal: dict) -> dict:
    d = cal.setdefault(city, {"trades": 0, "correct": 0, "accuracy": 0.5})
    d["trades"]  += 1
    d["correct"] += int(correct)
    d["accuracy"] = round(d["correct"] / d["trades"], 3)
    d["updated"]  = datetime.now().isoformat()
    return cal

# ─────────────────────────────────────────────────────────────────────────────
# FORECASTS — Open-Meteo (ECMWF + GFS, FREE, no key)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_openmeteo(lat: float, lon: float) -> dict[str, dict]:
    """
    Fetch daily max temperature forecasts (°F) from Open-Meteo.
    Returns {date: {"ecmwf": float, "gfs": float}}
    Uses two models for cross-validation.
    """
    result: dict[str, dict] = {}

    # ECMWF IFS — global, most accurate for medium-range
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "daily": "temperature_2m_max",
                "temperature_unit": "fahrenheit",
                "forecast_days": 7,
                "models": "ecmwf_ifs04",
                "timezone": "auto",
            },
            timeout=12,
        )
        d = r.json()
        for date, t in zip(d["daily"]["time"], d["daily"]["temperature_2m_max"]):
            if t is not None:
                result.setdefault(date, {})["ecmwf"] = round(float(t), 1)
    except Exception as e:
        warn(f"ECMWF fetch failed: {e}")

    # GFS seamless — good US coverage, hourly → derive daily max
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "hourly": "temperature_2m",
                "temperature_unit": "fahrenheit",
                "forecast_days": 3,
                "models": "gfs_seamless",
                "timezone": "auto",
            },
            timeout=12,
        )
        d = r.json()
        daily_max: dict[str, float] = {}
        for ts, t in zip(d["hourly"]["time"], d["hourly"]["temperature_2m"]):
            if t is None: continue
            date = ts[:10]
            daily_max[date] = max(daily_max.get(date, -999), round(float(t), 1))
        for date, t in daily_max.items():
            result.setdefault(date, {})["gfs"] = t
    except Exception as e:
        warn(f"GFS fetch failed: {e}")

    return result

# ─────────────────────────────────────────────────────────────────────────────
# METAR REAL-TIME OBSERVATIONS (Aviation Weather, FREE, no key)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_metar(station: str) -> dict[str, float]:
    """
    Real observed temperatures from airport METAR station.
    Returns {date: max_temp_f_observed}
    """
    daily_max: dict[str, float] = {}
    try:
        url = f"https://aviationweather.gov/api/data/metar?ids={station}&hours=24&format=json"
        r = requests.get(url, timeout=10)
        for obs in r.json():
            if not isinstance(obs, dict): continue
            tc = obs.get("temp")
            if tc is None: continue
            tf = round(float(tc) * 9/5 + 32)
            # obsTime can be int (Unix) or ISO string depending on API version
            ot = obs.get("obsTime") or obs.get("receiptTime") or ""
            if isinstance(ot, (int, float)):
                from datetime import datetime as _dt
                date = _dt.utcfromtimestamp(int(ot)).strftime("%Y-%m-%d")
            else:
                date = str(ot)[:10]
            if date:
                daily_max[date] = max(daily_max.get(date, -999), tf)
    except Exception as e:
        warn(f"METAR {station}: {e}")
    return daily_max

# ─────────────────────────────────────────────────────────────────────────────
# CONSENSUS FORECAST
# ─────────────────────────────────────────────────────────────────────────────

def get_forecast(city_slug: str, date: str) -> dict | None:
    """
    Get best temperature estimate using ALL available sources via WeatherIntel.
    Falls back to basic Open-Meteo if WeatherIntel fails.
    Returns {"temp": avg_f, "sources": n, condition, wind_mph, alerts, ...}
    """
    loc = LOCATIONS[city_slug]
    try:
        fc = _WI.full_forecast(
            city_slug = city_slug,
            date      = date,
            lat       = loc["lat"],
            lon       = loc["lon"],
            station   = loc["station"],
        )
        if fc:
            result = {
                "temp":      fc.temp_f,
                "sources":   fc.sources,
                "condition": fc.condition,
                "wind_mph":  fc.wind_mph,
                "precip_mm": fc.precip_mm,
                "alerts":    fc.alerts,
                "sigma":     fc.sigma,
                **fc.raw,
            }
            return result
    except Exception:
        pass

    # Fallback to original method
    omdf = fetch_openmeteo(loc["lat"], loc["lon"])
    metar_obs = fetch_metar(loc["station"])
    day = omdf.get(date, {})
    day["metar"] = metar_obs.get(date)
    temps = [v for v in day.values() if v is not None]
    if not temps:
        return None
    return {"temp": round(sum(temps) / len(temps), 1), "sources": len(temps), **day}

# ─────────────────────────────────────────────────────────────────────────────
# MATH: EV + KELLY
# ─────────────────────────────────────────────────────────────────────────────

def _ncdf(x: float, mu: float, sigma: float) -> float:
    """Normal CDF — probability that X ≤ x."""
    return 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))

def prob_in_bucket(forecast: float, low: float, high: float, sigma: float) -> float:
    """
    P(actual temp ∈ [low, high]) given forecast ± sigma.
    Extends bounds by 0.5°F for integer rounding.
    """
    p = _ncdf(high + 0.5, forecast, sigma) - _ncdf(low - 0.5, forecast, sigma)
    return max(0.0, min(1.0, p))

def calc_ev(p_win: float, market_price: float, taker_fee: float = 0.015) -> float:
    """EV = probability_of_winning - price_paid - taker_fee"""
    return p_win - market_price - taker_fee

def calc_kelly(ev: float, price: float, balance: float) -> float:
    """
    Fractional Kelly position size (USDC).
    f* = (p × b - q) / b   where b = (1 - price) / price
    Apply kelly_fraction, cap at max_bet.
    """
    if ev <= 0 or price <= 0 or price >= 1:
        return 0.0
    p = price + ev + 0.015  # recover true p_win (taker_fee was subtracted in calc_ev)
    q = 1.0 - p
    b = (1 - price) / price # net payout per dollar if win
    if b <= 0:
        return 0.0
    fk = max(0.0, (p * b - q) / b)
    bet = balance * fk * CFG["kelly_fraction"]
    return min(bet, CFG["max_bet"])

# ─────────────────────────────────────────────────────────────────────────────
# POLYMARKET API
# ─────────────────────────────────────────────────────────────────────────────

GAMMA = "https://gamma-api.polymarket.com"

def find_weather_event(city: str, month: str, day: int, year: int) -> dict | None:
    """Find a Polymarket weather event by its slug."""
    slug = f"highest-temperature-in-{city}-on-{month}-{day}-{year}"
    try:
        r = requests.get(f"{GAMMA}/events", params={"slug": slug}, timeout=10)
        data = r.json()
        if data and isinstance(data, list):
            return data[0]
    except Exception as e:
        warn(f"Gamma API: {e}")
    return None

def parse_bucket(question: str) -> tuple[float, float] | None:
    """Extract (low, high) temperature range from a market question."""
    if not question:
        return None
    q = question
    if "or below" in q.lower():
        m = re.search(r'(\d+)', q)
        if m: return (-999.0, float(m.group(1)))
    if re.search(r'or (higher|above)', q, re.I):
        m = re.search(r'(\d+)', q)
        if m: return (float(m.group(1)), 999.0)
    m = re.search(r'(\d+)[–\-](\d+)\s*°?F', q, re.I)
    if m: return (float(m.group(1)), float(m.group(2)))
    m = re.search(r'between\s+(\d+)\s*and\s*(\d+)', q, re.I)
    if m: return (float(m.group(1)), float(m.group(2)))
    return None

def market_yes_price_token(market: dict) -> tuple[float, float, str] | None:
    """Returns (yes_price, no_price, yes_token_id) from a market dict."""
    try:
        raw = market.get("outcomePrices", "[0.5,0.5]")
        prices = json.loads(raw) if isinstance(raw, str) else raw
        yp = float(prices[0])
        np_ = float(prices[1]) if len(prices) > 1 else (1 - yp)
        tids = market.get("clobTokenIds", "[]")
        tids = json.loads(tids) if isinstance(tids, str) else tids
        yt = tids[0] if tids else ""
        return yp, np_, yt
    except Exception:
        return None

def hours_left(event: dict) -> float:
    try:
        end = event.get("endDate") or ""
        if not end: return 9999
        dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
        return max(0, (dt - datetime.now(timezone.utc)).total_seconds() / 3600)
    except Exception:
        return 9999

def market_volume(market: dict) -> float:
    v = market.get("volumeNum") or market.get("volume") or 0
    try: return float(v)
    except Exception: return 0.0

# ─────────────────────────────────────────────────────────────────────────────
# ORDER EXECUTION (Polymarket CLOB)
# ─────────────────────────────────────────────────────────────────────────────

_CLOB = None

def get_clob():
    global _CLOB
    if _CLOB: return _CLOB
    pk = os.getenv("POLY_PRIVATE_KEY", "")
    fa = os.getenv("POLY_FUNDER_ADDRESS", "")
    st = int(os.getenv("POLY_SIGNATURE_TYPE", "1"))
    if not pk or not fa:
        raise RuntimeError("POLY_PRIVATE_KEY and POLY_FUNDER_ADDRESS required in .env")
    from py_clob_client.client import ClobClient
    c = ClobClient(
        host="https://clob.polymarket.com",
        key=pk, chain_id=137,
        signature_type=st, funder=fa,
    )
    c.set_api_creds(c.create_or_derive_api_creds())
    _CLOB = c
    return c

def buy_yes(token_id: str, price: float, shares: float) -> str | None:
    """Place a limit buy (YES) order. Returns order_id or None."""
    if CFG.get("dry_run"):
        ok(f"[DRY RUN] BUY {shares:.1f} shares @ ${price:.3f}")
        return f"dry-{int(time.time())}"
    try:
        from py_clob_client.clob_types import OrderArgs, OrderType
        from py_clob_client.order_builder.constants import BUY
        clob = get_clob()
        signed = clob.create_order(OrderArgs(
            token_id=token_id,
            price=round(price, 2),
            size=round(shares, 2),
            side=BUY,
        ))
        resp = clob.post_order(signed, OrderType.GTC)
        if resp and resp.get("success"):
            return resp.get("orderID") or resp.get("id", "unknown")
        bad(f"Order rejected: {resp}")
        return None
    except Exception as e:
        s = str(e)
        if "403" in s and "region" in s.lower():
            bad("GEOBLOCK — VPN required. Connect to UK/EU and retry.")
        else:
            bad(f"Order error: {e}")
        return None

# ─────────────────────────────────────────────────────────────────────────────
# POSITION STORAGE
# ─────────────────────────────────────────────────────────────────────────────

def pos_file(mid: str) -> Path:
    return MKT_DIR / f"{mid[:60].replace('/', '_')}.json"

def save_pos(p: dict):
    MKT_DIR.mkdir(parents=True, exist_ok=True)
    with open(pos_file(p["market_id"]), "w") as f:
        json.dump(p, f, indent=2)

def load_pos(mid: str) -> dict | None:
    fp = pos_file(mid)
    return json.loads(fp.read_text()) if fp.exists() else None

def all_positions() -> list[dict]:
    if not MKT_DIR.exists(): return []
    return [json.loads(f.read_text()) for f in MKT_DIR.glob("*.json")]

def current_balance() -> float:
    """Balance = starting − open position costs + realized PnL."""
    positions = all_positions()
    locked = sum(p.get("cost", 0) for p in positions if p.get("status") == "open")
    realized = sum(p.get("pnl", 0) for p in positions
                   if p.get("pnl") is not None and p.get("status") != "open")
    return CFG["balance"] - locked + realized

# ─────────────────────────────────────────────────────────────────────────────
# STOP-LOSS MONITOR
# ─────────────────────────────────────────────────────────────────────────────

def check_stops():
    """Check all open positions for stop-loss / breakeven triggers."""
    opens = [p for p in all_positions() if p.get("status") == "open"]
    if not opens:
        return
    info(f"Checking stops on {len(opens)} open position(s)...")
    cal = load_cal()

    for p in opens:
        try:
            r = requests.get(f"{GAMMA}/markets/{p['market_id']}", timeout=6)
            mk = r.json()
            result = market_yes_price_token(mk)
            if not result: continue
            cur, _, _ = result

            entry   = p["entry_price"]
            stop    = p["stop_price"]
            gain    = (cur - entry) / entry if entry > 0 else 0

            # Move stop to breakeven once gain ≥ breakeven_pct
            if not p.get("breakeven_triggered") and gain >= CFG["breakeven_pct"]:
                p["stop_price"] = round(entry, 3)
                p["breakeven_triggered"] = True
                save_pos(p)
                ok(f"Stop → breakeven: {p['question'][:50]}")
                stop = entry

            # Trigger stop
            if cur <= stop:
                pnl = round((cur - entry) * p["shares"], 2)
                p.update({"status": "closed_sl", "pnl": pnl,
                           "exit_price": cur,
                           "closed_at": datetime.now().isoformat()})
                save_pos(p)
                warn(f"STOP HIT | {p['question'][:50]} | PnL: ${pnl:+.2f}")
                cal = update_cal(p["city"], False, cal)
                save_cal(cal)
                tg(f"🛑 <b>Stop-Loss Hit</b>\n{p['question'][:80]}\n"
                   f"Entry: ${entry:.3f} → Exit: ${cur:.3f}\n"
                   f"PnL: ${pnl:+.2f}")
            else:
                upnl = round((cur - entry) * p["shares"], 2)
                col  = "+" if upnl >= 0 else ""
                dim(f"{p['question'][:45]}... cur=${cur:.3f} | "
                    f"unrealised: {col}${upnl:.2f}")

        except Exception as e:
            warn(f"Stop check error {p.get('market_id','?')[:12]}: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN SCAN — runs every hour
# ─────────────────────────────────────────────────────────────────────────────

def scan():
    print(f"\n{C.BOLD}{C.CY}🌤 WeatherBet Scan — "
          f"{datetime.now().strftime('%Y-%m-%d %H:%M')}{C.RST}")
    print("─" * 56)

    cal     = load_cal()
    balance = current_balance()
    info(f"Balance: ${balance:.2f} | Cities: {len(LOCATIONS)} | "
         f"Dry-run: {CFG['dry_run']}")

    check_stops()

    new_trades = 0

    for city_slug, loc in LOCATIONS.items():
        print(f"\n  {C.BOLD}{loc['name']}{C.RST} ({loc['station']})")

        sigma = city_sigma(city_slug, cal)
        cal_n = cal.get(city_slug, {}).get("trades", 0)
        cal_acc = cal.get(city_slug, {}).get("accuracy", "—")
        dim(f"σ={sigma}°F | calibration: {cal_n} trades "
            f"({f'{cal_acc:.0%}' if isinstance(cal_acc, float) else cal_acc} acc)")

        # Scan next 3 days
        for days_ahead in range(1, 4):
            dt       = datetime.now(timezone.utc) + timedelta(days=days_ahead)
            date_str = dt.strftime("%Y-%m-%d")
            month    = MONTHS[dt.month - 1]
            day      = dt.day
            year     = dt.year

            # Get forecast
            fc = get_forecast(city_slug, date_str)
            if not fc:
                dim(f"{date_str}: no forecast data")
                continue

            ft = fc["temp"]
            # Use the better of calibration sigma and WeatherIntel source-agreement sigma
            eff_sigma = min(sigma, fc.get("sigma", sigma))
            dim(f"{date_str}: forecast {ft:.1f}°F ± {eff_sigma:.1f}°F "
                f"({fc['sources']} source(s))")

            # Find Polymarket event
            event = find_weather_event(city_slug, month, day, year)
            if not event:
                dim(f"{date_str}: no Polymarket market")
                continue

            hl = hours_left(event)
            if hl < CFG["min_hours"] or hl > CFG["max_hours"]:
                dim(f"{date_str}: {hl:.0f}h remaining — outside window")
                continue

            markets = event.get("markets", [])
            if not markets:
                continue

            # Check each temperature bucket
            for mkt in markets:
                mid      = mkt.get("id", "")
                question = mkt.get("question", "")

                # Skip if already in this market
                if load_pos(mid):
                    continue

                bucket = parse_bucket(question)
                if not bucket:
                    continue
                low, high = bucket

                prices = market_yes_price_token(mkt)
                if not prices:
                    continue
                yp, np_, yes_token = prices

                # Filters
                if yp > CFG["max_price"]:
                    continue  # already priced high

                spread = abs(1.0 - (yp + np_))
                if spread > CFG["max_slippage"]:
                    continue  # too wide

                vol = market_volume(mkt)
                if vol < CFG["min_volume"]:
                    continue  # illiquid

                # Calculate edge
                p_win = prob_in_bucket(ft, low, high, eff_sigma)
                ev    = calc_ev(p_win, yp)

                if ev < CFG["min_ev"]:
                    continue  # not enough edge

                # Kelly size
                size = calc_kelly(ev, yp, balance)
                if size < 5.0:
                    continue  # below Polymarket minimum

                shares = round(size / yp, 2)

                # ── ENTER TRADE ──────────────────────────────────────────
                trade(f"{question[:65]}")
                trade(f"  Forecast {ft:.1f}°F → P(bucket)={p_win:.0%} | "
                      f"Market=${yp:.3f} | EV={ev:+.1%} | ${size:.2f}")

                oid = buy_yes(yes_token, yp, shares)
                if oid:
                    stop = round(yp * (1 - CFG["stop_loss_pct"]), 3)
                    p = {
                        "market_id":           mid,
                        "question":            question,
                        "city":                city_slug,
                        "date":                date_str,
                        "bucket":              [low, high],
                        "forecast_temp":       ft,
                        "sigma":               eff_sigma,
                        "p_win":               round(p_win, 4),
                        "ev":                  round(ev, 4),
                        "entry_price":         yp,
                        "shares":              shares,
                        "cost":                round(size, 2),
                        "stop_price":          stop,
                        "breakeven_triggered": False,
                        "yes_token_id":        yes_token,
                        "order_id":            oid,
                        "status":              "open",
                        "pnl":                 None,
                        "entered_at":          datetime.now().isoformat(),
                        "sources":             fc.get("sources", 0),
                    }
                    save_pos(p)
                    balance -= size
                    new_trades += 1

                    tg(
                        f"🌤 <b>WeatherBet Entry</b>\n"
                        f"{question[:80]}\n"
                        f"Forecast: {ft:.1f}°F | P={p_win:.0%} | EV={ev:+.1%}\n"
                        f"Entry: ${yp:.3f} | Size: ${size:.2f} ({shares:.1f} sh)\n"
                        f"Stop: ${stop:.3f} | Balance after: ${balance:.2f}"
                    )
                    ok(f"Trade entered — order {oid}")

    print(f"\n  ✅ Scan complete — {new_trades} new trade(s). Balance: ${balance:.2f}")
    if new_trades > 0:
        tg(f"🌤 WeatherBet: {new_trades} new trade(s). Balance ${balance:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# STATUS
# ─────────────────────────────────────────────────────────────────────────────

def show_status():
    positions = all_positions()
    opens     = [p for p in positions if p.get("status") == "open"]
    balance   = current_balance()
    cal       = load_cal()

    print(f"\n{C.BOLD}{C.CY}🌤 WeatherBet — Status{C.RST}")
    print("═" * 50)
    print(f"  Balance:    ${balance:.2f}  (start ${CFG['balance']:.2f})")

    closed   = [p for p in positions if p.get("pnl") is not None]
    real_pnl = sum(p.get("pnl", 0) for p in closed)
    col      = C.G if real_pnl >= 0 else C.R
    print(f"  Realized PnL: {col}${real_pnl:+.2f}{C.RST}")

    if closed:
        wins = sum(1 for p in closed if p.get("pnl", 0) > 0)
        print(f"  Win rate:   {wins}/{len(closed)} ({wins/len(closed):.0%})")

    print(f"  Open:       {len(opens)} position(s)")

    if opens:
        print(f"\n  {C.BOLD}Open Positions:{C.RST}")
        for p in opens:
            try:
                r   = requests.get(f"{GAMMA}/markets/{p['market_id']}", timeout=5)
                res = market_yes_price_token(r.json())
                cur = res[0] if res else p["entry_price"]
            except Exception:
                cur = p["entry_price"]
            upnl = (cur - p["entry_price"]) * p["shares"]
            col  = C.G if upnl >= 0 else C.R
            print(f"\n  • {p['question'][:60]}")
            print(f"    Entry ${p['entry_price']:.3f} → Now ${cur:.3f}  |  "
                  f"Stop ${p['stop_price']:.3f}")
            print(f"    Cost ${p['cost']:.2f}  |  "
                  f"Unrealised {col}${upnl:+.2f}{C.RST}")

    if cal:
        print(f"\n  {C.BOLD}Calibration:{C.RST}")
        for city, d in sorted(cal.items(), key=lambda x: -x[1].get("trades", 0)):
            acc = d.get("accuracy", 0)
            n   = d.get("trades", 0)
            col = C.G if acc > 0.65 else C.Y if acc > 0.5 else C.R
            sig = city_sigma(city, cal)
            print(f"    {city:<16} {n:>3} trades | "
                  f"{col}{acc:.0%} acc{C.RST} | σ={sig}°F")

# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────

def show_report():
    positions = all_positions()
    closed    = [p for p in positions if p.get("pnl") is not None]

    print(f"\n{C.BOLD}{C.CY}🌤 WeatherBet — Full Report  "
          f"({len(closed)} resolved){C.RST}")
    print("═" * 60)

    if not closed:
        print("  No resolved trades yet. Check back after markets settle.")
        return

    total_pnl = sum(p.get("pnl", 0) for p in closed)
    total_bet = sum(p.get("cost", 0) for p in closed)
    wins      = sum(1 for p in closed if p.get("pnl", 0) > 0)
    roi       = total_pnl / total_bet * 100 if total_bet > 0 else 0

    col = C.G if total_pnl >= 0 else C.R
    print(f"\n  Total PnL:   {col}${total_pnl:+.2f}{C.RST}")
    print(f"  ROI:         {col}{roi:+.1f}%{C.RST}")
    print(f"  Win rate:    {wins}/{len(closed)}  ({wins/len(closed):.0%})")
    print(f"  Total wagered: ${total_bet:.2f}")

    # By city
    by_city: dict[str, dict] = {}
    for p in closed:
        c = p.get("city", "unknown")
        r = by_city.setdefault(c, {"pnl": 0, "n": 0, "wins": 0})
        r["pnl"]  += p.get("pnl", 0)
        r["n"]    += 1
        r["wins"] += int(p.get("pnl", 0) > 0)
    print(f"\n  {C.BOLD}By City:{C.RST}")
    for city, r in sorted(by_city.items(), key=lambda x: -x[1]["pnl"]):
        col = C.G if r["pnl"] >= 0 else C.R
        print(f"    {city:<16} {r['n']:>3} trades | "
              f"{col}${r['pnl']:+.2f}{C.RST} | {r['wins']}/{r['n']} wins")

    print(f"\n  {C.BOLD}All Trades:{C.RST}")
    for p in sorted(closed, key=lambda x: x.get("entered_at",""), reverse=True):
        pnl = p.get("pnl", 0)
        col = C.G if pnl >= 0 else C.R
        icon = "✅" if pnl > 0 else "❌"
        print(f"\n  {icon} {p['question'][:62]}")
        print(f"     ${p.get('entry_price',0):.3f} entry | "
              f"${p.get('cost',0):.2f} bet | "
              f"{col}${pnl:+.2f}{C.RST} | {p.get('status','?')}")

# ─────────────────────────────────────────────────────────────────────────────
# TEST MODE — show forecasts without trading
# ─────────────────────────────────────────────────────────────────────────────

def run_test():
    print(f"\n{C.BOLD}{C.CY}🌤 WeatherBet — Forecast Test{C.RST}")
    print("  Testing all 20 cities (no trades will be placed)...")
    print("═" * 56)
    cal = load_cal()
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")

    for city_slug, loc in LOCATIONS.items():
        fc    = get_forecast(city_slug, tomorrow)
        sigma = city_sigma(city_slug, cal)
        if fc:
            print(f"  {loc['name']:<18}  {fc['temp']:>5.1f}°F ± {sigma:.1f}°F  "
                  f"({fc['sources']} source(s))")
        else:
            warn(f"{loc['name']}: no forecast data")

    print("\n  ✅ Forecast test complete. If temperatures look right, run:")
    print("     python weatherbet.py\n")

# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    DATA_DIR.mkdir(exist_ok=True)
    MKT_DIR.mkdir(parents=True, exist_ok=True)

    p = argparse.ArgumentParser(description="WeatherBet — Polymarket Weather Bot")
    p.add_argument("cmd", nargs="?", default="run",
                   choices=["run","status","report","test","world"],
                   help="run | status | report | test | world")
    args = p.parse_args()

    if args.cmd == "status":
        show_status()

    elif args.cmd == "report":
        show_report()

    elif args.cmd == "test":
        run_test()

    elif args.cmd == "world":
        _WI.print_world_report()

    else:
        # run — scan now, then loop every scan_interval seconds
        print(f"\n{C.BOLD}{C.CY}🌤 WeatherBet Starting…{C.RST}")
        print(f"  Balance: ${current_balance():.2f} USDC")
        print(f"  Cities:  {len(LOCATIONS)}")
        print(f"  Mode:    {'DRY RUN' if CFG['dry_run'] else 'LIVE'}")
        print(f"  Scan:    every {CFG['scan_interval']//60} min")
        tg(f"🌤 <b>WeatherBet started</b>\n"
           f"Balance: ${current_balance():.2f} | Cities: {len(LOCATIONS)} | "
           f"Mode: {'dry-run' if CFG['dry_run'] else 'LIVE'}")

        while True:
            try:
                scan()
            except KeyboardInterrupt:
                print("\n  Stopped."); tg("🌤 WeatherBet stopped."); break
            except Exception as e:
                bad(f"Scan error: {e}"); tg(f"⚠️ WeatherBet error: {e}")

            nxt = datetime.now() + timedelta(seconds=CFG["scan_interval"])
            print(f"\n  Next scan: {nxt.strftime('%H:%M:%S')}")
            try:
                time.sleep(CFG["scan_interval"])
            except KeyboardInterrupt:
                print("\n  Stopped."); tg("🌤 WeatherBet stopped."); break

if __name__ == "__main__":
    main()
