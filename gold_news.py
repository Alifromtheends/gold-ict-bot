"""Economic calendar & news filter for Gold trading.

Fetches high-impact USD events from ForexFactory's public JSON feed
and flags periods when trading should be paused.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib import request, error

log = logging.getLogger("gold_news")

FF_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

# Events that heavily move Gold
GOLD_MOVERS = {
    "Non-Farm Employment Change", "Nonfarm Payrolls", "NFP",
    "CPI m/m", "CPI y/y", "Core CPI", "Core CPI m/m",
    "Federal Funds Rate", "FOMC Statement", "FOMC",
    "FOMC Press Conference", "FOMC Meeting Minutes",
    "GDP q/q", "Advance GDP", "Prelim GDP",
    "PPI m/m", "Core PPI m/m",
    "Unemployment Rate", "Average Hourly Earnings m/m",
    "Retail Sales m/m", "Core Retail Sales m/m",
    "ISM Manufacturing PMI", "ISM Services PMI",
    "PCE Price Index m/m", "Core PCE Price Index m/m",
    "Crude Oil Inventories",
    "Powell Speaks", "Fed Chair Powell",
}


@dataclass
class NewsEvent:
    title: str
    country: str
    impact: str        # "High", "Medium", "Low"
    time_utc: datetime
    forecast: str
    previous: str


def fetch_calendar() -> list[NewsEvent]:
    """Fetch this week's economic calendar from ForexFactory."""
    try:
        req = request.Request(FF_URL, headers={"User-Agent": "GoldBot/1.0"})
        with request.urlopen(req, timeout=10) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except (error.URLError, json.JSONDecodeError) as exc:
        log.warning("Failed to fetch ForexFactory calendar: %s", exc)
        return []

    events: list[NewsEvent] = []
    for item in raw:
        try:
            dt = datetime.fromisoformat(
                item.get("date", "").replace("Z", "+00:00")
            )
        except (ValueError, TypeError):
            continue
        events.append(
            NewsEvent(
                title=item.get("title", ""),
                country=item.get("country", ""),
                impact=item.get("impact", ""),
                time_utc=dt,
                forecast=item.get("forecast", ""),
                previous=item.get("previous", ""),
            )
        )
    return events


def get_high_impact_usd(events: list[NewsEvent]) -> list[NewsEvent]:
    """Filter for high-impact USD events (the ones that move Gold)."""
    return [
        e for e in events
        if e.country == "USD"
        and (e.impact == "High" or e.title in GOLD_MOVERS)
    ]


def get_upcoming_events(
    events: list[NewsEvent],
    hours_ahead: int = 24,
) -> list[NewsEvent]:
    """Return events happening within the next *hours_ahead* hours."""
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(hours=hours_ahead)
    return [e for e in events if now <= e.time_utc <= cutoff]


def is_news_blackout(
    events: list[NewsEvent],
    pause_minutes: int = 30,
) -> tuple[bool, NewsEvent | None]:
    """Return True + the event if we're within *pause_minutes* of a
    high-impact USD event (before or after)."""
    now = datetime.now(timezone.utc)
    window = timedelta(minutes=pause_minutes)
    for e in events:
        if e.time_utc - window <= now <= e.time_utc + window:
            return True, e
    return False, None


def events_to_dicts(events: list[NewsEvent]) -> list[dict[str, Any]]:
    """Serialize events for JSON / dashboard."""
    return [
        {
            "title": e.title,
            "country": e.country,
            "impact": e.impact,
            "time": e.time_utc.isoformat(),
            "forecast": e.forecast,
            "previous": e.previous,
        }
        for e in events
    ]
