# Football Dashboard Deployment

This dashboard serves live football data from API-FOOTBALL and exposes a local HTTP server.

## Prerequisites
- Python 3.9+
- Dependencies installed from `requirements.txt`

## Configure environment
Set the API key (required):

```
FOOTBALL_API_KEY={{FOOTBALL_API_KEY}}
```

Optional settings:

```
# RapidAPI users (only if you use RapidAPI)
FOOTBALL_API_HOST=v3.football.api-sports.io

# Limit to specific league IDs (use API-FOOTBALL IDs, dash-separated)
FOOTBALL_API_LEAGUES=39-140

# Poll cadence and limits
FOOTBALL_API_POLL_SECONDS=10
FOOTBALL_API_EVENT_POLL_SECONDS=10
FOOTBALL_API_MAX_MATCHES=6
FOOTBALL_API_TIMEOUT_SECONDS=12
```

You can export these variables in your shell or place them in a `.env` file in the repo root.

## Install dependencies
Create and use a virtual environment:

```
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

## Run the server
```
./venv/bin/python football_dashboard.py
```

Open `http://localhost:8890` in your browser.
