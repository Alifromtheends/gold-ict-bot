#!/usr/bin/env python3
"""Print the current MetaApi account balance and open positions."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib import error, parse, request


DEFAULT_METAAPI_BASE_URL = "https://mt-client-api-v1.new-york.agiliumtrade.ai"
DEFAULT_TIMEOUT_SECONDS = 10.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch MetaTrader account balance and open positions via MetaApi. "
            "Required environment variables: METAAPI_TOKEN, METAAPI_ACCOUNT_ID."
        )
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Request a terminal-state refresh before fetching account data.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("METAAPI_BASE_URL", DEFAULT_METAAPI_BASE_URL),
        help=(
            "MetaApi client base URL. Defaults to METAAPI_BASE_URL if set, "
            f"otherwise {DEFAULT_METAAPI_BASE_URL}."
        ),
    )
    return parser


def load_local_dotenv() -> None:
    dotenv_path = Path(__file__).resolve().with_name(".env")
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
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


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_timeout_seconds() -> float:
    value = os.getenv("METAAPI_TIMEOUT_SECONDS")
    if value is None or not value.strip():
        return DEFAULT_TIMEOUT_SECONDS
    try:
        timeout = float(value)
    except ValueError as exc:
        raise RuntimeError("METAAPI_TIMEOUT_SECONDS must be a number.") from exc
    if timeout <= 0:
        raise RuntimeError("METAAPI_TIMEOUT_SECONDS must be greater than 0.")
    return timeout



def fetch_json(
    url: str,
    *,
    token: str,
    refresh_terminal_state: bool,
    timeout_seconds: float,
) -> Any:
    if refresh_terminal_state:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}{parse.urlencode({'refreshTerminalState': 'true'})}"

    req = request.Request(
        url,
        headers={
            "auth-token": token,
            "Accept": "application/json",
        },
    )
    try:
        with request.urlopen(req, timeout=timeout_seconds) as response:
            payload = response.read().decode("utf-8")
    except error.HTTPError as exc:
        message = exc.read().decode("utf-8", errors="replace").strip() or exc.reason
        raise RuntimeError(
            f"MetaApi request failed ({exc.code}) for {url}: {message}"
        ) from exc
    except error.URLError as exc:
        raise RuntimeError(f"MetaApi request failed for {url}: {exc}") from exc

    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"MetaApi returned invalid JSON for {url}.") from exc


def format_side(position_type: Any) -> str:
    if isinstance(position_type, str) and position_type.startswith("POSITION_TYPE_"):
        return position_type.removeprefix("POSITION_TYPE_")
    return str(position_type)


def format_price(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.5f}"
    return str(value)


def format_money(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def print_account_status(account: dict[str, Any]) -> None:
    currency = account.get("currency", "")
    balance = format_money(account.get("balance"))
    equity = format_money(account.get("equity"))
    margin_level = format_money(account.get("marginLevel"))

    print(f"Account login: {account.get('login', 'n/a')}")
    print(f"Name: {account.get('name', 'n/a')}")
    print(f"Broker: {account.get('broker', 'n/a')}")
    print(f"Server: {account.get('server', 'n/a')}")
    print(f"Balance: {balance} {currency}".rstrip())
    print(f"Equity: {equity} {currency}".rstrip())
    print(f"Margin level: {margin_level}")


def print_open_positions(positions: list[dict[str, Any]]) -> None:
    print()
    print(f"Open positions: {len(positions)}")

    if not positions:
        print("No open positions.")
        return

    for position in positions:
        print(
            f"- Ticket {position.get('id', 'n/a')} | "
            f"{format_side(position.get('type'))} | "
            f"{position.get('symbol', 'n/a')} | "
            f"Volume {format_money(position.get('volume'))} | "
            f"Open {format_price(position.get('openPrice'))} | "
            f"Current {format_price(position.get('currentPrice'))} | "
            f"Profit {format_money(position.get('profit'))}"
        )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        load_local_dotenv()
        token = required_env("METAAPI_TOKEN")
        account_id = required_env("METAAPI_ACCOUNT_ID")
        base_url = args.base_url.rstrip("/")
        refresh_terminal_state = args.refresh or env_flag(
            "METAAPI_REFRESH_TERMINAL_STATE"
        )
        timeout_seconds = env_timeout_seconds()

        account = fetch_json(
            f"{base_url}/users/current/accounts/{account_id}/account-information",
            token=token,
            refresh_terminal_state=refresh_terminal_state,
            timeout_seconds=timeout_seconds,
        )
        positions = fetch_json(
            f"{base_url}/users/current/accounts/{account_id}/positions",
            token=token,
            refresh_terminal_state=refresh_terminal_state,
            timeout_seconds=timeout_seconds,
        )

        print_account_status(account)
        print_open_positions(positions)
        return 0
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
