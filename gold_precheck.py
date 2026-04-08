#!/usr/bin/env python3
"""Pre-run validation for the Gold ICT bot.

Run this before launching gold_trader.py to catch all common errors.
Exit code 0 = all checks passed.  Exit code 1 = something needs fixing.
"""

from __future__ import annotations
import json, os, sys, ast
from pathlib import Path

DIR = Path(__file__).resolve().parent
PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
WARN = "\033[93m⚠\033[0m"
BOLD = "\033[1m"
RESET = "\033[0m"

errors: list[str] = []
warnings: list[str] = []

def ok(msg): print(f"  {PASS} {msg}")
def fail(msg):
    print(f"  {FAIL} {msg}")
    errors.append(msg)
def warn(msg):
    print(f"  {WARN} {msg}")
    warnings.append(msg)

print(f"\n{BOLD}⚜ Gold ICT Bot — Pre-Run Check{RESET}\n")

# ── 1. Environment variables ──────────────────────────────────────
print(f"{BOLD}1. Environment{RESET}")
dotenv = DIR / ".env"
if dotenv.exists():
    for line in dotenv.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().lstrip("export").strip()
        if k and k not in os.environ:
            os.environ[k] = v.strip().strip("'\"")

token = os.getenv("METAAPI_TOKEN", "").strip()
acct  = os.getenv("METAAPI_ACCOUNT_ID", "").strip()
if token:
    ok(f"METAAPI_TOKEN set ({len(token)} chars)")
else:
    fail("METAAPI_TOKEN missing — add to .env")
if acct:
    ok(f"METAAPI_ACCOUNT_ID set ({acct[:8]}...)")
else:
    fail("METAAPI_ACCOUNT_ID missing — add to .env")

# ── 2. Config file ────────────────────────────────────────────────
print(f"\n{BOLD}2. Config (gold_config.json){RESET}")
config_path = DIR / "gold_config.json"
config = None
if not config_path.exists():
    fail("gold_config.json not found")
else:
    try:
        config = json.loads(config_path.read_text())
        ok("Config parses as valid JSON")

        # Required keys
        for key in ["symbol", "sessions", "strategy", "risk", "execution"]:
            if key in config:
                ok(f"  {key}: present")
            else:
                fail(f"  {key}: MISSING")

        # Warn on dangerous settings
        if config.get("risk", {}).get("risk_pct", 0) > 0.02:
            warn(f"risk_pct={config['risk']['risk_pct']} — above 2%, high risk")
        if config.get("risk", {}).get("max_positions", 0) > 5:
            warn(f"max_positions={config['risk']['max_positions']} — very high")
        if not config.get("execution", {}).get("dry_run", True):
            warn("dry_run=false — LIVE mode, real money will be traded")
        max_sl = config.get("strategy", {}).get("max_sl_pips")
        if max_sl is None:
            fail("strategy.max_sl_pips missing — add to config")
        elif max_sl > 50:
            warn(f"max_sl_pips={max_sl} — SL wider than 50 pips ($5), consider reducing")
        else:
            ok(f"max_sl_pips={max_sl} pips (${max_sl*0.10:.1f} max SL)")

    except json.JSONDecodeError as e:
        fail(f"Config JSON invalid: {e}")

# ── 3. Python syntax checks ───────────────────────────────────────
print(f"\n{BOLD}3. Syntax check{RESET}")
for fname in ["gold_smc.py", "gold_strategy.py", "gold_trader.py"]:
    fpath = DIR / fname
    if not fpath.exists():
        fail(f"{fname}: file not found")
        continue
    try:
        ast.parse(fpath.read_text())
        ok(f"{fname}: syntax OK")
    except SyntaxError as e:
        fail(f"{fname}: SyntaxError line {e.lineno}: {e.msg}")

# ── 4. MetaApi connectivity ───────────────────────────────────────
print(f"\n{BOLD}4. MetaApi connectivity{RESET}")
if token and acct:
    try:
        from urllib import request as ureq, error as uerr
        req = ureq.Request(
            f"https://mt-client-api-v1.new-york.agiliumtrade.ai"
            f"/users/current/accounts/{acct}/account-information",
            headers={"auth-token": token, "Accept": "application/json"},
        )
        with ureq.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        login = data.get("login", "?")
        balance = data.get("balance", "?")
        currency = data.get("currency", "")
        broker = data.get("broker", "?")
        ok(f"Connected: {broker} | Login {login} | Balance {balance} {currency}")
    except uerr.HTTPError as e:
        fail(f"MetaApi HTTP {e.code}: {e.read().decode()[:200]}")
    except uerr.URLError as e:
        fail(f"MetaApi unreachable: {e}")
    except Exception as e:
        fail(f"MetaApi error: {e}")
else:
    warn("Skipping MetaApi check (no credentials)")

# ── 5. Symbol exists ──────────────────────────────────────────────
print(f"\n{BOLD}5. Symbol check{RESET}")
if config and token and acct:
    symbol = config.get("symbol", "XAUUSD.s")
    corr = config.get("correlated_symbol", "")
    try:
        from urllib import request as ureq, error as uerr, parse as uparse
        mkt = "https://mt-market-data-client-api-v1.new-york.agiliumtrade.ai"
        url = f"{mkt}/users/current/accounts/{acct}/historical-market-data/symbols/{uparse.quote(symbol)}/timeframes/1h/candles?limit=2"
        req = ureq.Request(url, headers={"auth-token": token, "Accept": "application/json"})
        with ureq.urlopen(req, timeout=10) as resp:
            candles = json.loads(resp.read())
        if candles:
            ok(f"Symbol '{symbol}' valid — last close: {candles[-1].get('close', '?')}")
        else:
            warn(f"Symbol '{symbol}' returned no candles")
    except uerr.HTTPError as e:
        fail(f"Symbol '{symbol}' not found on broker (HTTP {e.code})")
    except Exception as e:
        warn(f"Could not verify symbol: {e}")
else:
    warn("Skipping symbol check")

# ── 6. Account risk check ─────────────────────────────────────────
print(f"\n{BOLD}6. Risk sanity{RESET}")
if config:
    r = config.get("risk", {})
    balance_est = 173.0  # best known balance
    risk_amt = balance_est * r.get("risk_pct", 0.01)
    ok(f"Risk per trade: {r.get('risk_pct',0)*100:.1f}% = ~${risk_amt:.2f}")
    ok(f"Max positions: {r.get('max_positions', 1)}")
    ok(f"Min R:R: {r.get('min_rr', 1.5)}")
    daily_limit = balance_est * 0.05
    ok(f"Daily loss limit: 5% = ${daily_limit:.2f}")
    if risk_amt > 10:
        warn(f"Risk per trade ${risk_amt:.2f} is high for a small account")

# ── Result ────────────────────────────────────────────────────────
print()
if errors:
    print(f"{BOLD}\033[91m❌ {len(errors)} error(s) found — fix before running the bot:{RESET}")
    for e in errors:
        print(f"   • {e}")
    print()
    sys.exit(1)
elif warnings:
    print(f"{BOLD}\033[93m⚠ {len(warnings)} warning(s) — bot can run but review these:{RESET}")
    for w in warnings:
        print(f"   • {w}")
    print(f"\n{BOLD}\033[92m✓ Pre-check passed with warnings. Safe to run.{RESET}\n")
    sys.exit(0)
else:
    print(f"{BOLD}\033[92m✅ All checks passed — safe to run the bot.{RESET}\n")
    sys.exit(0)


if __name__ == "__main__":
    pass  # logic runs at module level
