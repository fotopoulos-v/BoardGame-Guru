"""Create or update the database tables from db/schema.sql (safe to run again).

Usage, from the repository root:
    python scripts/setup_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import guru_db  # noqa: E402


def main():
    url = guru_db.read_local_url()
    guru_db.apply_schema(url)
    with guru_db.connect(url) as conn:
        tables = conn.execute(
            "select table_name from information_schema.tables "
            "where table_schema = 'public' order by table_name"
        ).fetchall()
    print("Schema applied. Tables:", ", ".join(t[0] for t in tables))


if __name__ == "__main__":
    main()
