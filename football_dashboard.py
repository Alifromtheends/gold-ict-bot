#!/usr/bin/env python3
"""Live Football Match Scanner Dashboard (API-FOOTBALL).
Serves at http://localhost:8890 | Auto-refreshes every 2 seconds.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from typing import Dict, List

import requests

PORT = 8890
HTML_FILE = Path(__file__).resolve().with_name("football_dashboard.html")

DEFAULT_BASE_URL = "https://v3.football.api-sports.io"
DEFAULT_HOST = ""
DEFAULT_POLL_SECONDS = 10.0
DEFAULT_TIMEOUT_SECONDS = 12.0
DEFAULT_MAX_MATCHES = 6
RECENT_EVENTS = 6
MAX_EVENTS_PER_MATCH = 120


def iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def load_dotenv() -> None:
    dotenv_path = Path(__file__).resolve().with_name(".env")
    if not dotenv_path.exists():
        return
    for raw in dotenv_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key or key in os.environ:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ[key] = value


def required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def env_float(name: str, default: float, *, min_value: float | None = None) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number.") from exc
    if min_value is not None and value < min_value:
        raise RuntimeError(f"{name} must be >= {min_value}.")
    return value


def env_int(name: str, default: int, *, min_value: int | None = None) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer.") from exc
    if min_value is not None and value < min_value:
        raise RuntimeError(f"{name} must be >= {min_value}.")
    return value


def parse_int(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        return int(digits) if digits else 0
    return 0


def parse_percent(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        cleaned = value.replace("%", "").strip()
        return int(cleaned) if cleaned.isdigit() else parse_int(cleaned)
    return 0


def normalize_event_type(raw_type: str, detail: str) -> str:
    event_type = (raw_type or "").strip().lower()
    detail_lower = (detail or "").strip().lower()
    if event_type == "goal":
        return "goal"
    if event_type == "card":
        return "card"
    if event_type in {"subst", "substitution"}:
        return "substitution"
    if "penalty" in detail_lower and "miss" not in detail_lower and "save" not in detail_lower:
        return "goal"
    return event_type or "event"


def map_status(status: Dict | None) -> str:
    short = (status or {}).get("short") or ""
    short = short.upper()
    if short in {"HT"}:
        return "HT"
    if short in {"FT", "AET", "PEN"}:
        return "FT"
    return "LIVE"


def extract_stat(stats: List[Dict], labels: List[str]) -> object | None:
    label_set = {label.lower() for label in labels}
    for item in stats:
        item_label = str(item.get("type", "")).lower()
        if item_label in label_set:
            return item.get("value")
    return None


@dataclass
class EventMeta:
    seq: int
    seen_at: float


class ApiFootballClient:
    def __init__(self) -> None:
        self.api_key = required_env("FOOTBALL_API_KEY")
        self.base_url = os.getenv("FOOTBALL_API_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        self.host = os.getenv("FOOTBALL_API_HOST", DEFAULT_HOST).strip()
        leagues = os.getenv("FOOTBALL_API_LEAGUES", "").strip()
        live_param = os.getenv("FOOTBALL_API_LIVE", "").strip()
        self.live_param = leagues or live_param or "all"
        self.poll_seconds = env_float(
            "FOOTBALL_API_POLL_SECONDS", DEFAULT_POLL_SECONDS, min_value=2.0
        )
        self.timeout_seconds = env_float(
            "FOOTBALL_API_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, min_value=2.0
        )
        self.max_matches = env_int(
            "FOOTBALL_API_MAX_MATCHES", DEFAULT_MAX_MATCHES, min_value=1
        )
        self.event_poll_seconds = env_float(
            "FOOTBALL_API_EVENT_POLL_SECONDS", self.poll_seconds, min_value=2.0
        )

        self.session = requests.Session()
        headers = {"Accept": "application/json"}
        if self.host:
            headers.update(
                {
                    "x-rapidapi-host": self.host,
                    "x-rapidapi-key": self.api_key,
                }
            )
        else:
            headers["x-apisports-key"] = self.api_key
        self.session.headers.update(headers)

        self._last_fetch = 0.0
        self._cached_state: Dict | None = None
        self._event_meta: Dict[str, EventMeta] = {}
        self._event_seq = 1
        self._event_cache: Dict[int, Dict] = {}
        self._stats_cache: Dict[int, Dict] = {}

    def _request(self, path: str, params: Dict[str, str]) -> object:
        url = f"{self.base_url}/{path.lstrip('/')}"
        response = self.session.get(url, params=params, timeout=self.timeout_seconds)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and payload.get("errors"):
            raise RuntimeError(f"API returned errors: {payload.get('errors')}")
        if isinstance(payload, dict):
            if "response" in payload:
                return payload.get("response") or []
            if "data" in payload:
                return payload.get("data") or []
        return payload

    def _fetch_live_fixtures(self) -> List[Dict]:
        data = self._request("fixtures", {"live": self.live_param})
        return data if isinstance(data, list) else []

    def _get_events(self, fixture_id: int, now: float) -> List[Dict]:
        cached = self._event_cache.get(fixture_id)
        if cached and now - cached["fetched_at"] < self.event_poll_seconds:
            return cached["events"]
        data = self._request("fixtures/events", {"fixture": str(fixture_id)})
        events = data if isinstance(data, list) else []
        self._event_cache[fixture_id] = {"events": events, "fetched_at": now}
        return events

    def _get_statistics(self, fixture_id: int, now: float) -> List[Dict]:
        cached = self._stats_cache.get(fixture_id)
        if cached and now - cached["fetched_at"] < self.event_poll_seconds:
            return cached["stats"]
        data = self._request("fixtures/statistics", {"fixture": str(fixture_id)})
        stats = data if isinstance(data, list) else []
        self._stats_cache[fixture_id] = {"stats": stats, "fetched_at": now}
        return stats

    def _event_key(self, fixture_id: int, event: Dict) -> str:
        time_info = event.get("time") or {}
        elapsed = time_info.get("elapsed")
        extra = time_info.get("extra")
        team_id = (event.get("team") or {}).get("id")
        player_id = (event.get("player") or {}).get("id")
        event_type = event.get("type") or ""
        detail = event.get("detail") or ""
        return f"{fixture_id}:{elapsed}:{extra}:{team_id}:{player_id}:{event_type}:{detail}"

    def _convert_events(
        self,
        fixture_id: int,
        fixture: Dict,
        events: List[Dict],
        now: float,
    ) -> List[Dict]:
        fixture_info = fixture.get("fixture") or {}
        team_info = fixture.get("teams") or {}
        home = team_info.get("home") or {}
        away = team_info.get("away") or {}
        home_id = home.get("id")
        away_id = away.get("id")
        home_name = home.get("name") or "Home"
        away_name = away.get("name") or "Away"

        converted: List[Dict] = []
        for event in events:
            key = self._event_key(fixture_id, event)
            meta = self._event_meta.get(key)
            if meta is None:
                meta = EventMeta(seq=self._event_seq, seen_at=now)
                self._event_meta[key] = meta
                self._event_seq += 1

            time_info = event.get("time") or {}
            elapsed = parse_int(time_info.get("elapsed"))
            extra = parse_int(time_info.get("extra"))
            minute = elapsed + extra if extra else elapsed
            team = event.get("team") or {}
            team_id = team.get("id")
            team_name = team.get("name") or (home_name if team_id == home_id else away_name)
            team_side = "home" if team_id == home_id else "away"
            player_name = (event.get("player") or {}).get("name") or "Unknown"
            detail = event.get("detail") or event.get("comments") or "Event"
            event_type = normalize_event_type(event.get("type") or "", detail)

            event_payload = {
                "id": key,
                "seq": meta.seq,
                "match_id": fixture_id,
                "match": f"{home_name} vs {away_name}",
                "minute": minute,
                "team": team_side,
                "team_name": team_name,
                "type": event_type,
                "player": player_name,
                "detail": detail,
                "created_at": iso(meta.seen_at),
                "ts": meta.seen_at,
            }
            if event_type == "card":
                detail_lower = detail.lower()
                if "red" in detail_lower:
                    event_payload["card"] = "red"
                elif "yellow" in detail_lower:
                    event_payload["card"] = "yellow"
            converted.append(event_payload)

        converted.sort(key=lambda e: (e["minute"], e["seq"]))
        if len(converted) > MAX_EVENTS_PER_MATCH:
            converted = converted[-MAX_EVENTS_PER_MATCH:]
        return converted

    def _stats_for_team(self, stats: List[Dict], team_id: int | None) -> List[Dict]:
        if team_id is None:
            return []
        for entry in stats:
            team = entry.get("team") or {}
            if team.get("id") == team_id:
                return entry.get("statistics") or []
        return []

    def _build_match_snapshot(
        self, fixture: Dict, events: List[Dict], stats: List[Dict], now: float
    ) -> tuple[Dict, List[Dict]]:
        fixture_info = fixture.get("fixture") or {}
        league = fixture.get("league") or {}
        team_info = fixture.get("teams") or {}
        goals = fixture.get("goals") or {}

        home = team_info.get("home") or {}
        away = team_info.get("away") or {}
        home_id = home.get("id")
        away_id = away.get("id")
        home_name = home.get("name") or "Home"
        away_name = away.get("name") or "Away"
        fixture_id = fixture_info.get("id") or 0

        status = fixture_info.get("status") or {}
        minute = parse_int(status.get("elapsed"))
        status_label = map_status(status)

        home_stats = self._stats_for_team(stats, home_id)
        away_stats = self._stats_for_team(stats, away_id)
        shots_home = parse_int(
            extract_stat(home_stats, ["Total Shots", "Shots Total", "Shots"])
        )
        shots_away = parse_int(
            extract_stat(away_stats, ["Total Shots", "Shots Total", "Shots"])
        )
        shots_on_home = parse_int(
            extract_stat(home_stats, ["Shots on Goal", "Shots on Target"])
        )
        shots_on_away = parse_int(
            extract_stat(away_stats, ["Shots on Goal", "Shots on Target"])
        )
        poss_home = parse_percent(
            extract_stat(home_stats, ["Ball Possession", "Possession"])
        )
        poss_away = parse_percent(
            extract_stat(away_stats, ["Ball Possession", "Possession"])
        )
        if poss_home == 0 and poss_away == 0:
            poss_home, poss_away = 50, 50

        converted_events = self._convert_events(fixture_id, fixture, events, now)
        last_event = converted_events[-1] if converted_events else None
        recent_events = converted_events[-RECENT_EVENTS:] if converted_events else []

        snapshot = {
            "id": fixture_id,
            "league": league.get("name") or "League",
            "home": home_name,
            "away": away_name,
            "score": {
                "home": parse_int(goals.get("home")),
                "away": parse_int(goals.get("away")),
            },
            "minute": minute,
            "status": status_label,
            "possession": {"home": poss_home, "away": poss_away},
            "shots": {"home": shots_home, "away": shots_away},
            "shots_on_target": {"home": shots_on_home, "away": shots_on_away},
            "last_event": last_event,
            "recent_events": recent_events,
        }
        return snapshot, converted_events

    def state(self) -> Dict:
        now = time.time()
        if self._cached_state and (now - self._last_fetch) < self.poll_seconds:
            return self._cached_state

        fetch_start = time.time()
        fixtures = self._fetch_live_fixtures()
        fixtures = fixtures[: self.max_matches]

        matches: List[Dict] = []
        feed_events: List[Dict] = []
        for fixture in fixtures:
            fixture_id = (fixture.get("fixture") or {}).get("id")
            if not fixture_id:
                continue
            events = self._get_events(fixture_id, now)
            stats = self._get_statistics(fixture_id, now)
            snapshot, converted_events = self._build_match_snapshot(
                fixture, events, stats, now
            )
            matches.append(snapshot)
            feed_events.extend(converted_events)

        feed_events.sort(key=lambda e: e["ts"], reverse=True)
        feed = feed_events[:80]
        fetch_end = time.time()
        delay_ms = int((fetch_end - fetch_start) * 1000)
        events_5m = sum(1 for e in feed if fetch_end - e["ts"] <= 300)

        payload = {
            "timestamp": iso(fetch_end),
            "source": "api-football",
            "scan": {
                "status": "live",
                "last_scan": iso(fetch_end),
                "delay_ms": delay_ms,
                "steps_scanned": self._event_seq - 1,
            },
            "live_matches": len(matches),
            "events_5m": events_5m,
            "matches": matches,
            "feed": feed,
        }

        self._cached_state = payload
        self._last_fetch = fetch_end
        return payload


def error_state(message: str, now: float) -> Dict:
    return {
        "timestamp": iso(now),
        "source": "api-football",
        "scan": {
            "status": "error",
            "last_scan": iso(now),
            "delay_ms": 0,
            "steps_scanned": 0,
        },
        "live_matches": 0,
        "events_5m": 0,
        "matches": [],
        "feed": [],
        "error": message,
    }


load_dotenv()
CLIENT: ApiFootballClient | None = None
CLIENT_ERROR: str | None = None


def get_client() -> ApiFootballClient | None:
    global CLIENT, CLIENT_ERROR
    if CLIENT or CLIENT_ERROR:
        return CLIENT
    try:
        CLIENT = ApiFootballClient()
    except RuntimeError as exc:
        CLIENT_ERROR = str(exc)
        CLIENT = None
    return CLIENT


class DashboardHandler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            if HTML_FILE.exists():
                self.wfile.write(HTML_FILE.read_bytes())
            else:
                self.wfile.write(b"<h1>football_dashboard.html not found</h1>")
        elif self.path.startswith("/state"):
            now = time.time()
            payload = None
            client = get_client()
            if CLIENT_ERROR:
                payload = error_state(CLIENT_ERROR, now)
            elif client is None:
                payload = error_state("API client not configured.", now)
            else:
                try:
                    payload = client.state()
                except Exception as exc:
                    payload = error_state(str(exc), now)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())
        else:
            self.send_error(404)

    def log_message(self, *_: object) -> None:
        pass


def main() -> None:
    server = HTTPServer(("0.0.0.0", PORT), DashboardHandler)
    print(f"\n  ⚽  Football Scanner Dashboard → http://localhost:{PORT}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
