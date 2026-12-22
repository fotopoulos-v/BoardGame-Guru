"""Database access for BoardGame Guru (Neon Postgres).

The app passes the connection URL from st.secrets; scripts use read_local_url().
Each operation opens its own short connection: Neon suspends idle databases and
closes their connections, so a long-lived connection would go stale.
"""

import os
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parent
SCHEMA_FILE = ROOT / "db" / "schema.sql"
CONNECT_TIMEOUT = 15  # seconds; a suspended Neon database takes a moment to wake up


def read_local_url():
    """Connection URL for scripts: NEON_URL, else [neon] url in .streamlit/secrets.toml."""
    url = os.getenv("NEON_URL")
    if url:
        return url
    secrets_file = ROOT / ".streamlit" / "secrets.toml"
    if secrets_file.exists():
        url = tomllib.loads(secrets_file.read_text()).get("neon", {}).get("url")
        if url:
            return url
    raise RuntimeError("No database URL: set NEON_URL or add [neon] url to .streamlit/secrets.toml")


def connect(url):
    return psycopg.connect(url, connect_timeout=CONNECT_TIMEOUT)


def apply_schema(url):
    with connect(url) as conn:
        conn.execute(SCHEMA_FILE.read_text())


def _today_utc():
    return datetime.now(timezone.utc).date()


def get_daily_usage(url, provider, day=None):
    """(tokens, requests) one provider used on a day; today in UTC unless a day is given."""
    with connect(url) as conn:
        row = conn.execute(
            "select tokens, requests from daily_usage where usage_date = %s and provider = %s",
            (day or _today_utc(), provider),
        ).fetchone()
    return (row[0], row[1]) if row else (0, 0)


def add_daily_usage(url, provider, tokens, day=None):
    """Add one request and its tokens to a day's total. Atomic, so simultaneous users can't overwrite each other."""
    with connect(url) as conn:
        conn.execute(
            """
            insert into daily_usage (usage_date, provider, tokens, requests)
            values (%s, %s, %s, 1)
            on conflict (usage_date, provider)
            do update set tokens = daily_usage.tokens + excluded.tokens,
                          requests = daily_usage.requests + 1
            """,
            (day or _today_utc(), provider, int(tokens)),
        )
