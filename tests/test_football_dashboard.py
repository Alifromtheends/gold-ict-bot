import os
import unittest
from unittest import mock

import football_dashboard as fd


class TestApiFootballClientHeaders(unittest.TestCase):
    def test_direct_api_headers(self):
        with mock.patch.dict(os.environ, {"FOOTBALL_API_KEY": "test-key"}, clear=True):
            client = fd.ApiFootballClient()
        headers = client.session.headers
        self.assertEqual(headers.get("x-apisports-key"), "test-key")
        self.assertNotIn("x-rapidapi-key", headers)
        self.assertNotIn("x-rapidapi-host", headers)

    def test_rapidapi_headers(self):
        with mock.patch.dict(
            os.environ,
            {
                "FOOTBALL_API_KEY": "rapid-key",
                "FOOTBALL_API_HOST": "v3.football.api-sports.io",
            },
            clear=True,
        ):
            client = fd.ApiFootballClient()
        headers = client.session.headers
        self.assertEqual(headers.get("x-rapidapi-key"), "rapid-key")
        self.assertEqual(headers.get("x-rapidapi-host"), "v3.football.api-sports.io")
        self.assertNotIn("x-apisports-key", headers)


class TestApiFootballStateMapping(unittest.TestCase):
    def build_client(self):
        with mock.patch.dict(
            os.environ, {"FOOTBALL_API_KEY": "test-key"}, clear=True
        ):
            client = fd.ApiFootballClient()

        fixture = {
            "fixture": {"id": 1001, "status": {"elapsed": 55, "short": "2H"}},
            "league": {"name": "Premier League"},
            "teams": {
                "home": {"id": 1, "name": "Arsenal"},
                "away": {"id": 2, "name": "Liverpool"},
            },
            "goals": {"home": 2, "away": 1},
        }

        events = [
            {
                "time": {"elapsed": 12, "extra": None},
                "team": {"id": 1, "name": "Arsenal"},
                "player": {"name": "A. Smith"},
                "type": "Goal",
                "detail": "Normal Goal",
            },
            {
                "time": {"elapsed": 34, "extra": None},
                "team": {"id": 2, "name": "Liverpool"},
                "player": {"name": "B. Jones"},
                "type": "Card",
                "detail": "Yellow Card",
            },
            {
                "time": {"elapsed": 50, "extra": None},
                "team": {"id": 1, "name": "Arsenal"},
                "player": {"name": "C. Lee"},
                "type": "Subst",
                "detail": "Substitution",
            },
        ]

        stats = [
            {
                "team": {"id": 1},
                "statistics": [
                    {"type": "Total Shots", "value": 9},
                    {"type": "Shots on Goal", "value": 4},
                    {"type": "Ball Possession", "value": "55%"},
                ],
            },
            {
                "team": {"id": 2},
                "statistics": [
                    {"type": "Total Shots", "value": 7},
                    {"type": "Shots on Goal", "value": 3},
                    {"type": "Ball Possession", "value": "45%"},
                ],
            },
        ]

        client._fetch_live_fixtures = lambda: [fixture]
        client._get_events = lambda fixture_id, now: events
        client._get_statistics = lambda fixture_id, now: stats
        return client

    def test_state_payload_maps_events_and_stats(self):
        client = self.build_client()
        payload = client.state()

        self.assertEqual(payload["source"], "api-football")
        self.assertEqual(payload["live_matches"], 1)
        self.assertEqual(payload["scan"]["steps_scanned"], 3)

        match = payload["matches"][0]
        self.assertEqual(match["league"], "Premier League")
        self.assertEqual(match["home"], "Arsenal")
        self.assertEqual(match["away"], "Liverpool")
        self.assertEqual(match["score"]["home"], 2)
        self.assertEqual(match["score"]["away"], 1)
        self.assertEqual(match["minute"], 55)
        self.assertEqual(match["status"], "LIVE")
        self.assertEqual(match["shots"]["home"], 9)
        self.assertEqual(match["shots"]["away"], 7)
        self.assertEqual(match["shots_on_target"]["home"], 4)
        self.assertEqual(match["shots_on_target"]["away"], 3)
        self.assertEqual(match["possession"]["home"], 55)
        self.assertEqual(match["possession"]["away"], 45)

        self.assertEqual(match["last_event"]["type"], "substitution")
        self.assertEqual(len(match["recent_events"]), 3)

        feed = payload["feed"]
        self.assertEqual(len(feed), 3)
        card_events = [event for event in feed if event["type"] == "card"]
        self.assertEqual(card_events[0]["card"], "yellow")

    def test_payload_has_dashboard_fields(self):
        client = self.build_client()
        payload = client.state()
        for key in ("matches", "feed", "scan", "timestamp", "events_5m"):
            self.assertIn(key, payload)
        self.assertIsInstance(payload["matches"], list)
        self.assertIsInstance(payload["feed"], list)


class TestHelpers(unittest.TestCase):
    def test_normalize_event_type(self):
        self.assertEqual(fd.normalize_event_type("Goal", "Normal Goal"), "goal")
        self.assertEqual(fd.normalize_event_type("Card", "Yellow Card"), "card")
        self.assertEqual(fd.normalize_event_type("Subst", "Substitution"), "substitution")
        self.assertEqual(fd.normalize_event_type("", "Penalty"), "goal")

    def test_parse_percent(self):
        self.assertEqual(fd.parse_percent("55%"), 55)
        self.assertEqual(fd.parse_percent("45"), 45)
        self.assertEqual(fd.parse_percent(None), 0)


if __name__ == "__main__":
    unittest.main()
