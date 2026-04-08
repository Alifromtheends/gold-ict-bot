"""
weather_intel.py — Comprehensive Weather Intelligence
======================================================
Aggregates data from every available free weather source worldwide.
No API keys required for any source in this file.

Sources:
  FORECASTS (temperature accuracy)
  1.  Open-Meteo ECMWF IFS    — global, best medium-range, free, no key
  2.  Open-Meteo GFS seamless — global, US-optimised, hourly, free, no key
  3.  MET Norway LocationFcast — global, Nordic/European edge, free, no key
  4.  7Timer.info              — global backup, free, no key
  5.  METAR aviation obs       — real airport temps, free, no key

  EXTREME WEATHER ALERTS (edge detection)
  6.  NWS Active Alerts        — US severe weather, free, no key
  7.  GDACS 24h RSS            — global disasters (cyclones/floods/EQ), free
  8.  GDACS 7d RSS             — global disasters extended, free
  9.  NHC Tropical Outlooks    — hurricane/cyclone advisory, free
  10. NOAA Storm Prediction    — tornado/severe weather US, free

  ENRICHMENT
  11. Open-Meteo Air Quality   — PM2.5/AQI per city, free, no key
  12. Open-Meteo Historical    — past actuals for calibration, free, no key

Usage:
    from weather_intel import WeatherIntel
    wi = WeatherIntel()
    fc = wi.full_forecast("chicago", "2026-04-07")
    alerts = wi.global_alerts()
    wi.print_world_report()
"""

from __future__ import annotations

import json, math, time, re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests

# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ForecastResult:
    """Aggregated forecast for one city on one date."""
    city:         str
    date:         str
    temp_f:       float          # consensus max temperature (°F)
    sources:      int            # how many models agreed
    sigma:        float          # uncertainty (°F) — lower = more confident
    raw:          dict           # {ecmwf, gfs, met_norway, 7timer, metar}
    condition:    str = ""       # weather description ("Heavy rain", "Clear sky")
    wind_mph:     float = 0.0
    precip_mm:    float = 0.0
    aqi:          Optional[int] = None  # Air Quality Index
    alerts:       list = field(default_factory=list)  # local alerts


@dataclass
class ExtremeEvent:
    """A global extreme weather / disaster event."""
    event_type:   str    # Cyclone, Flood, Earthquake, Severe, Tornado, Fire
    title:        str
    location:     str
    severity:     str    # Green, Orange, Red, Moderate, High
    source:       str    # GDACS, NHC, NWS_SPC, NWS_ALERT
    url:          str = ""
    description:  str = ""
    issued_at:    str = ""


@dataclass
class HistoricalActual:
    """Historical observed maximum temperature for calibration."""
    city:   str
    date:   str
    temp_f: float
    source: str = "open-meteo-archive"

# ─────────────────────────────────────────────────────────────────────────────
# WMO WEATHER CODES → HUMAN DESCRIPTION
# ─────────────────────────────────────────────────────────────────────────────

WMO = {
    0: "Clear sky",     1: "Mainly clear",   2: "Partly cloudy",  3: "Overcast",
    45: "Fog",          48: "Icy fog",
    51: "Light drizzle",53: "Drizzle",       55: "Heavy drizzle",
    61: "Light rain",   63: "Moderate rain", 65: "Heavy rain",
    71: "Light snow",   73: "Snow",          75: "Heavy snow",    77: "Snow grains",
    80: "Rain showers", 81: "Showers",       82: "Violent showers",
    85: "Snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm+hail", 99: "Thunderstorm+heavy hail",
}

# ─────────────────────────────────────────────────────────────────────────────
# NWS GRID ENDPOINTS for US cities (for hourly precision)
# These endpoints give 1-hourly resolution for US cities — more precise than
# the 12-hourly GFS for short-range forecasts.
# ─────────────────────────────────────────────────────────────────────────────

NWS_GRIDS = {
    "new-york":    "https://api.weather.gov/gridpoints/OKX/37,39/forecast/hourly",
    "chicago":     "https://api.weather.gov/gridpoints/LOT/66,77/forecast/hourly",
    "miami":       "https://api.weather.gov/gridpoints/MFL/106,51/forecast/hourly",
    "dallas":      "https://api.weather.gov/gridpoints/FWD/87,107/forecast/hourly",
    "seattle":     "https://api.weather.gov/gridpoints/SEW/124,61/forecast/hourly",
    "atlanta":     "https://api.weather.gov/gridpoints/FFC/50,82/forecast/hourly",
    "los-angeles": "https://api.weather.gov/gridpoints/LOX/154,42/forecast/hourly",
    "phoenix":     "https://api.weather.gov/gridpoints/PSR/166,57/forecast/hourly",
    "denver":      "https://api.weather.gov/gridpoints/BOU/62,63/forecast/hourly",
    "boston":      "https://api.weather.gov/gridpoints/BOX/69,90/forecast/hourly",
}

# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS
# ─────────────────────────────────────────────────────────────────────────────

class WeatherIntel:
    """
    Comprehensive weather intelligence aggregator.
    Combines 12 free data sources into one interface.
    """

    def __init__(self, timeout: int = 10):
        self._s = requests.Session()
        self._s.headers.update({
            "User-Agent": "WeatherBet/2.0 (research bot; non-commercial)",
            "Accept":     "application/json, text/xml, application/xml, */*",
        })
        self._t = timeout
        # Alert caches
        self._gdacs_cache:  tuple | None = None
        self._gdacs_ts:     float = 0.0
        self._nws_cache:    tuple | None = None
        self._nws_ts:       float = 0.0

    # =========================================================================
    # 1. FULL FORECAST — combines all available sources
    # =========================================================================

    def full_forecast(
        self,
        city_slug: str,
        date: str,
        lat: float = 0,
        lon: float = 0,
        station: str = "",
    ) -> ForecastResult | None:
        """
        Get the best possible temperature forecast for city on date.
        Queries up to 5 sources and averages them.
        Returns ForecastResult with temp_f, sigma, condition, alerts.
        """
        raw: dict[str, float | None] = {
            "ecmwf":      None,
            "gfs":        None,
            "met_norway": None,
            "7timer":     None,
            "nws":        None,
            "metar":      None,
        }
        condition = ""
        wind_mph  = 0.0
        precip_mm = 0.0

        # ── ECMWF via Open-Meteo ──────────────────────────────────────────────
        try:
            r = self._s.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat, "longitude": lon,
                    "daily": "temperature_2m_max,weathercode,windspeed_10m_max,precipitation_sum",
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                    "forecast_days": 7,
                    "models": "ecmwf_ifs04",
                    "timezone": "auto",
                },
                timeout=self._t,
            )
            d = r.json()
            for idx, dt in enumerate(d["daily"]["time"]):
                if dt == date:
                    raw["ecmwf"] = round(float(d["daily"]["temperature_2m_max"][idx]), 1)
                    wc = d["daily"]["weathercode"][idx]
                    condition = WMO.get(wc, "") if wc else ""
                    ws = d["daily"]["windspeed_10m_max"][idx] or 0
                    wind_mph = round(float(ws), 1)
                    pr = d["daily"]["precipitation_sum"][idx] or 0
                    precip_mm = round(float(pr), 1)
                    break
        except Exception:
            pass

        # ── GFS via Open-Meteo (hourly → daily max) ──────────────────────────
        try:
            r = self._s.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat, "longitude": lon,
                    "hourly": "temperature_2m",
                    "temperature_unit": "fahrenheit",
                    "forecast_days": 3,
                    "models": "gfs_seamless",
                    "timezone": "auto",
                },
                timeout=self._t,
            )
            d = r.json()
            day_max: dict[str, float] = {}
            for ts, t in zip(d["hourly"]["time"], d["hourly"]["temperature_2m"]):
                if t is None: continue
                dt = ts[:10]
                day_max[dt] = max(day_max.get(dt, -999), round(float(t), 1))
            if date in day_max:
                raw["gfs"] = day_max[date]
        except Exception:
            pass

        # ── MET Norway (global compact forecast) ─────────────────────────────
        try:
            r = self._s.get(
                "https://api.met.no/weatherapi/locationforecast/2.0/compact",
                params={"lat": round(lat, 4), "lon": round(lon, 4)},
                timeout=self._t,
            )
            entries = r.json()["properties"]["timeseries"]
            day_max_c: dict[str, float] = {}
            for e in entries:
                dt = e["time"][:10]
                if dt != date:
                    continue
                try:
                    tc = e["data"]["instant"]["details"]["air_temperature"]
                    day_max_c[dt] = max(day_max_c.get(dt, -999), float(tc))
                except (KeyError, TypeError):
                    pass
            if date in day_max_c:
                raw["met_norway"] = round(day_max_c[date] * 9/5 + 32, 1)
        except Exception:
            pass

        # ── 7Timer (global backup) ────────────────────────────────────────────
        try:
            r = self._s.get(
                "http://www.7timer.info/bin/api.pl",
                params={
                    "lon": lon, "lat": lat,
                    "product": "civil", "output": "json",
                },
                timeout=self._t,
            )
            data = r.json()
            entries = data.get("dataseries", [])
            # Convert "timepoint" offset to actual date
            init_str = data.get("init", "")  # e.g. "2026040612"
            if init_str and len(init_str) >= 10:
                init_dt = datetime.strptime(init_str, "%Y%m%d%H")
                day_max_c2: dict[str, float] = {}
                for e in entries:
                    tp = int(e.get("timepoint", 0))
                    fc_dt = init_dt + timedelta(hours=tp)
                    dt = fc_dt.strftime("%Y-%m-%d")
                    # temp2m is in Celsius in 7Timer
                    tc = e.get("temp2m", None)
                    if tc is not None:
                        day_max_c2[dt] = max(day_max_c2.get(dt, -999), float(tc))
                if date in day_max_c2:
                    raw["7timer"] = round(day_max_c2[date] * 9/5 + 32, 1)
        except Exception:
            pass

        # ── NWS Hourly (US cities only) ───────────────────────────────────────
        nws_url = NWS_GRIDS.get(city_slug)
        if nws_url:
            try:
                r = self._s.get(nws_url, timeout=self._t)
                periods = r.json()["properties"]["periods"]
                day_max_f: dict[str, float] = {}
                for p in periods:
                    dt = p["startTime"][:10]
                    t = float(p["temperature"])
                    if p.get("temperatureUnit") == "C":
                        t = t * 9/5 + 32
                    day_max_f[dt] = max(day_max_f.get(dt, -999), t)
                if date in day_max_f:
                    raw["nws"] = round(day_max_f[date], 1)
            except Exception:
                pass

        # ── METAR (real-time airport observations) ────────────────────────────
        if station:
            try:
                url = f"https://aviationweather.gov/api/data/metar?ids={station}&hours=24&format=json"
                r = self._s.get(url, timeout=self._t)
                day_max_obs: dict[str, float] = {}
                for obs in r.json():
                    if not isinstance(obs, dict): continue
                    tc = obs.get("temp")
                    if tc is None: continue
                    tf = round(float(tc) * 9/5 + 32)
                    ot = obs.get("obsTime") or obs.get("receiptTime") or ""
                    if isinstance(ot, (int, float)):
                        from datetime import datetime as _dt
                        dt = _dt.utcfromtimestamp(int(ot)).strftime("%Y-%m-%d")
                    else:
                        dt = str(ot)[:10]
                    if dt:
                        day_max_obs[dt] = max(day_max_obs.get(dt, -999), tf)
                if date in day_max_obs:
                    raw["metar"] = day_max_obs[date]
            except Exception:
                pass

        # ── Consensus temperature ─────────────────────────────────────────────
        temps = [v for v in raw.values() if v is not None]
        if not temps:
            return None

        avg_temp = round(sum(temps) / len(temps), 1)
        n = len(temps)

        # Sigma: if multiple sources agree, sigma decreases (more confident)
        if n >= 4:
            sigma = 1.2
        elif n == 3:
            sigma = 1.6
        elif n == 2:
            sigma = 2.0
        else:
            sigma = 2.5

        # If spread across sources is large, increase sigma
        if n > 1:
            spread = max(temps) - min(temps)
            sigma = max(sigma, spread * 0.5)

        # ── Local alerts for this city ────────────────────────────────────────
        local_alerts = self._nws_alerts_for_city(lat, lon) if city_slug in NWS_GRIDS else []

        return ForecastResult(
            city=city_slug, date=date,
            temp_f=avg_temp, sources=n, sigma=round(sigma, 2),
            raw=raw, condition=condition,
            wind_mph=wind_mph, precip_mm=precip_mm,
            alerts=local_alerts,
        )

    # =========================================================================
    # 2. HISTORICAL ACTUALS — for calibration
    # =========================================================================

    def get_historical_actual(self, lat: float, lon: float, date: str) -> float | None:
        """
        Get actual observed max temperature for a past date.
        Uses Open-Meteo Historical Archive (free, back to 1940).
        """
        try:
            r = self._s.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lat, "longitude": lon,
                    "start_date": date, "end_date": date,
                    "daily": "temperature_2m_max",
                    "temperature_unit": "fahrenheit",
                    "timezone": "auto",
                },
                timeout=self._t,
            )
            d = r.json()
            temps = d.get("daily", {}).get("temperature_2m_max", [])
            if temps and temps[0] is not None:
                return round(float(temps[0]), 1)
        except Exception:
            pass
        return None

    # =========================================================================
    # 3. AIR QUALITY INDEX
    # =========================================================================

    def get_aqi(self, lat: float, lon: float) -> int | None:
        """
        Returns US AQI (0-500) for a location.
        Uses Open-Meteo Air Quality API (free, global).
        """
        try:
            r = self._s.get(
                "https://air-quality-api.open-meteo.com/v1/air-quality",
                params={
                    "latitude": lat, "longitude": lon,
                    "hourly": "us_aqi",
                    "forecast_days": 1,
                    "timezone": "auto",
                },
                timeout=self._t,
            )
            aqi_list = r.json().get("hourly", {}).get("us_aqi", [])
            valid = [a for a in aqi_list if a is not None]
            if valid:
                return int(sum(valid[:12]) / min(12, len(valid)))  # avg next 12h
        except Exception:
            pass
        return None

    # =========================================================================
    # 4. NWS ACTIVE ALERTS (US)
    # =========================================================================

    def _nws_alerts_for_city(self, lat: float, lon: float) -> list[str]:
        """Get active NWS alerts near a lat/lon point."""
        try:
            r = self._s.get(
                "https://api.weather.gov/alerts/active",
                params={"point": f"{lat:.4f},{lon:.4f}", "status": "actual"},
                timeout=8,
            )
            alerts = r.json().get("features", [])
            return [
                a["properties"]["event"]
                for a in alerts[:3]
                if "properties" in a
            ]
        except Exception:
            return []

    def get_us_active_alerts(self, severity: str = "Moderate,Severe,Extreme") -> list[ExtremeEvent]:
        """
        Fetch all active NWS weather alerts across the US.
        severity: comma-separated filter (Moderate, Severe, Extreme)
        Cached for 5 minutes.
        """
        now = time.time()
        if self._nws_cache and (now - self._nws_ts) < 300:
            return self._nws_cache

        events: list[ExtremeEvent] = []
        try:
            r = self._s.get(
                "https://api.weather.gov/alerts/active",
                params={"status": "actual", "severity": severity},
                timeout=10,
            )
            for feat in r.json().get("features", [])[:30]:
                p = feat.get("properties", {})
                events.append(ExtremeEvent(
                    event_type = p.get("event", "Alert"),
                    title      = p.get("headline", p.get("event", ""))[:100],
                    location   = p.get("areaDesc", "")[:80],
                    severity   = p.get("severity", ""),
                    source     = "NWS",
                    url        = p.get("web", ""),
                    description= p.get("description", "")[:200],
                    issued_at  = p.get("effective", "")[:16],
                ))
        except Exception:
            pass

        self._nws_cache = events
        self._nws_ts    = now
        return events

    # =========================================================================
    # 5. GDACS GLOBAL DISASTERS (cyclones, floods, earthquakes, wildfires)
    # =========================================================================

    def get_gdacs_alerts(self, hours: int = 48) -> list[ExtremeEvent]:
        """
        Fetch global disaster alerts from GDACS RSS feed.
        No auth. Updates every 6 minutes.
        Covers: Earthquakes, Tropical Cyclones, Floods, Volcanoes, Droughts, Wildfires.
        Cached for 15 minutes.
        """
        now = time.time()
        if self._gdacs_cache and (now - self._gdacs_ts) < 900:
            return self._gdacs_cache

        events: list[ExtremeEvent] = []
        url = "https://www.gdacs.org/xml/rss_24h.xml" if hours <= 24 else "https://www.gdacs.org/xml/rss.xml"
        try:
            r = self._s.get(url, timeout=12)
            root = ET.fromstring(r.text)
            ns = {
                "gdacs": "http://www.gdacs.org",
                "geo":   "http://www.w3.org/2003/01/geo/wgs84_pos#",
            }
            items = root.findall(".//item")
            for item in items[:40]:
                def _t(tag):
                    el = item.find(tag, ns)
                    return el.text.strip() if el is not None and el.text else ""

                title      = _t("title")
                desc       = _t("description")
                link       = _t("link")
                pub_date   = _t("pubDate")
                severity   = _t("gdacs:alertlevel") or "Unknown"
                ev_type    = _t("gdacs:eventtype") or "Event"
                country    = _t("gdacs:country") or ""
                population = _t("gdacs:population") or ""

                type_map = {
                    "EQ": "Earthquake", "TC": "Cyclone", "FL": "Flood",
                    "VO": "Volcano",    "DR": "Drought",  "WF": "Wildfire",
                }
                event_type = type_map.get(ev_type, ev_type)
                location   = f"{country}" + (f" ({population} pop)" if population else "")

                events.append(ExtremeEvent(
                    event_type  = event_type,
                    title       = title[:100],
                    location    = location[:80],
                    severity    = severity,
                    source      = "GDACS",
                    url         = link,
                    description = desc[:200],
                    issued_at   = pub_date[:16] if pub_date else "",
                ))
        except Exception as e:
            pass

        self._gdacs_cache = events
        self._gdacs_ts    = now
        return events

    # =========================================================================
    # 6. NHC TROPICAL WEATHER (hurricanes / typhoons)
    # =========================================================================

    def get_nhc_outlook(self) -> list[ExtremeEvent]:
        """
        Fetches active tropical weather advisories from NHC GIS RSS.
        Covers Atlantic, Eastern/Central Pacific.
        No auth required.
        """
        events: list[ExtremeEvent] = []
        urls = [
            "https://www.nhc.noaa.gov/index-at.xml",  # Atlantic
            "https://www.nhc.noaa.gov/index-ep.xml",  # Eastern Pacific
        ]
        for url in urls:
            try:
                r = self._s.get(url, timeout=8)
                root = ET.fromstring(r.text)
                for item in root.findall(".//item")[:10]:
                    title = (item.findtext("title") or "").strip()
                    desc  = (item.findtext("description") or "").strip()[:200]
                    link  = (item.findtext("link") or "").strip()
                    pub   = (item.findtext("pubDate") or "")[:16]

                    if not title or "there are no" in title.lower():
                        continue

                    # Estimate severity from title keywords
                    sev = "High" if any(k in title.upper() for k in
                          ["HURRICANE","TYPHOON","MAJOR","CATEGORY"]) else "Moderate"

                    events.append(ExtremeEvent(
                        event_type  = "Tropical Cyclone",
                        title       = title[:100],
                        location    = "Tropical",
                        severity    = sev,
                        source      = "NHC",
                        url         = link,
                        description = desc,
                        issued_at   = pub,
                    ))
            except Exception:
                pass
        return events

    # =========================================================================
    # 7. NOAA STORM PREDICTION CENTER (tornadoes / severe US weather)
    # =========================================================================

    def get_spc_outlooks(self) -> list[ExtremeEvent]:
        """
        Fetches NOAA Storm Prediction Center severe weather outlooks.
        Covers tornado, severe thunderstorm, fire weather risks.
        RSS feed, no auth.
        """
        events: list[ExtremeEvent] = []
        try:
            url = "https://www.spc.noaa.gov/products/spc_rss.xml"
            r = self._s.get(url, timeout=8)
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:10]:
                title = (item.findtext("title") or "").strip()
                desc  = (item.findtext("description") or "")[:200].strip()
                link  = (item.findtext("link") or "").strip()
                pub   = (item.findtext("pubDate") or "")[:16]

                if not title:
                    continue

                # Only alert-level outlooks
                t_upper = title.upper()
                if not any(k in t_upper for k in ["OUTLOOK","WATCH","TORNADO","RISK"]):
                    continue

                sev = "High" if any(k in t_upper for k in
                      ["TORNADO","WATCH","HIGH","MODERATE"]) else "Moderate"

                events.append(ExtremeEvent(
                    event_type  = "Severe Weather",
                    title       = title[:100],
                    location    = "United States",
                    severity    = sev,
                    source      = "NOAA_SPC",
                    url         = link,
                    description = desc,
                    issued_at   = pub,
                ))
        except Exception:
            pass
        return events

    # =========================================================================
    # 8. GLOBAL ALERTS — combines all alert sources
    # =========================================================================

    def global_alerts(self) -> list[ExtremeEvent]:
        """
        Returns all active extreme weather events worldwide.
        Combines: GDACS + NHC + NOAA SPC + NWS US.
        """
        events: list[ExtremeEvent] = []
        events.extend(self.get_gdacs_alerts())
        events.extend(self.get_nhc_outlook())
        events.extend(self.get_spc_outlooks())
        # Sort: Red/High first, then Orange/Moderate
        priority = {"Red": 0, "Orange": 1, "High": 0, "Moderate": 1,
                    "Green": 2, "Low": 2, "Unknown": 3}
        events.sort(key=lambda e: priority.get(e.severity, 3))
        return events

    # =========================================================================
    # 9. WORLD REPORT — print everything
    # =========================================================================

    def print_world_report(self):
        """
        Print a comprehensive global weather intelligence report.
        Shows all active extreme events + key metrics.
        """
        print("\n" + "═" * 60)
        print("  🌍 GLOBAL WEATHER INTELLIGENCE REPORT")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}")
        print("═" * 60)

        events = self.global_alerts()
        us_alerts = self.get_us_active_alerts()

        # ── Extreme events ────────────────────────────────────────────────────
        RED    = [e for e in events if e.severity in ("Red","High")]
        ORANGE = [e for e in events if e.severity in ("Orange","Moderate")]

        print(f"\n  🔴 HIGH SEVERITY  ({len(RED)} events):")
        if RED:
            for e in RED[:8]:
                print(f"    [{e.source}] {e.event_type} — {e.title[:55]}")
                if e.location:
                    print(f"           Location: {e.location[:55]}")
        else:
            print("    (none)")

        print(f"\n  🟠 MODERATE       ({len(ORANGE)} events):")
        for e in ORANGE[:6]:
            print(f"    [{e.source}] {e.event_type} — {e.title[:55]}")

        # ── US Severe Alerts ─────────────────────────────────────────────────
        if us_alerts:
            print(f"\n  🇺🇸 US ACTIVE ALERTS ({len(us_alerts)}):")
            for a in us_alerts[:8]:
                print(f"    [{a.severity}] {a.event_type} — {a.location[:45]}")

        # ── Cyclones ─────────────────────────────────────────────────────────
        cyclones = [e for e in events if e.event_type in ("Cyclone","Tropical Cyclone")]
        if cyclones:
            print(f"\n  🌀 ACTIVE CYCLONES ({len(cyclones)}):")
            for c in cyclones[:5]:
                print(f"    {c.title[:60]}")

        # ── Market impact ────────────────────────────────────────────────────
        if RED or cyclones:
            print(f"\n  📊 TRADING IMPACT:")
            print("    Extreme events detected — check weather markets for:")
            for e in (RED + cyclones)[:4]:
                cities = _extract_cities_from_event(e)
                if cities:
                    print(f"    • {e.event_type} → affects {', '.join(cities[:3])}")

        print()

    # =========================================================================
    # 10. HISTORICAL CALIBRATION BATCH
    # =========================================================================

    def fetch_historical_batch(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
    ) -> dict[str, float]:
        """
        Fetch all historical daily max temperatures between two dates.
        Returns {date: temp_f} dict.
        Useful for bulk calibration after 30+ markets resolve.
        """
        result: dict[str, float] = {}
        try:
            r = self._s.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lat, "longitude": lon,
                    "start_date": start_date,
                    "end_date":   end_date,
                    "daily":      "temperature_2m_max",
                    "temperature_unit": "fahrenheit",
                    "timezone":   "auto",
                },
                timeout=15,
            )
            d = r.json()
            for dt, t in zip(
                d.get("daily", {}).get("time", []),
                d.get("daily", {}).get("temperature_2m_max", []),
            ):
                if t is not None:
                    result[dt] = round(float(t), 1)
        except Exception:
            pass
        return result

# ─────────────────────────────────────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _extract_cities_from_event(e: ExtremeEvent) -> list[str]:
    """Try to extract city/country names from an event title/location."""
    known = [
        "Chicago","New York","Miami","Dallas","Seattle","Atlanta",
        "London","Paris","Berlin","Tokyo","Singapore","Dubai","Sydney",
        "Melbourne","São Paulo","Denver","Boston","Los Angeles","Phoenix",
        "Amsterdam","Florida","Texas","California","Gulf",
    ]
    found = []
    text = (e.title + " " + e.location + " " + e.description).lower()
    for c in known:
        if c.lower() in text:
            found.append(c)
    return found


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE USAGE
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    wi = WeatherIntel()
    wi.print_world_report()
