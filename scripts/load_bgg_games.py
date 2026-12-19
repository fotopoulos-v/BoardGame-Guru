"""Copy the BGG game list from BoardGame Scout's database into Guru's bgg_games table.

Only the columns Guru needs are copied (id, title, year, expansion flag, images,
rank, voters). Rows are inserted or updated, never deleted, so documents that
point to a game keep working. Run it again whenever you want fresher data.

Usage, from the repository root:
    python scripts/load_bgg_games.py                  # Scout's local boardgames.db
    python scripts/load_bgg_games.py --sqlite PATH    # another copy of boardgames.db
    python scripts/load_bgg_games.py --download       # Scout's latest GitHub release
"""

import argparse
import io
import sqlite3
import sys
import tempfile
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import guru_db  # noqa: E402

DEFAULT_SQLITE = guru_db.ROOT.parent / "BoardGame-Scout-APP" / "boardgames.db"
RELEASE_ZIP_URL = (
    "https://github.com/fotopoulos-v/BoardGame-Scout/"
    "releases/download/boardgame-database/boardgames_db.zip"
)

COLUMNS = ["bgg_id", "title", "year_published", "is_expansion", "thumbnail", "image", "bgg_rank", "num_voters"]


def download_release(target_dir):
    print(f"Downloading {RELEASE_ZIP_URL} ...")
    response = requests.get(RELEASE_ZIP_URL, timeout=300)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        name = next(n for n in archive.namelist() if n.endswith("boardgames.db"))
        path = Path(target_dir) / "boardgames.db"
        path.write_bytes(archive.read(name))
    return path


def read_games(sqlite_path):
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            select id, title, year_published, coalesce(is_expansion, 0),
                   nullif(thumbnail, ''), nullif(image, ''), rank, num_voters
            from games
            where title is not null and title <> ''
            """
        ).fetchall()
    finally:
        conn.close()
    return [(r[0], r[1], r[2], bool(r[3]), r[4], r[5], r[6], r[7]) for r in rows]


def upsert_games(url, games):
    column_list = ", ".join(COLUMNS)
    updates = ", ".join(f"{c} = excluded.{c}" for c in COLUMNS if c != "bgg_id")
    with guru_db.connect(url) as conn:
        conn.execute(f"create temp table incoming (like bgg_games including defaults) on commit drop")
        with conn.cursor().copy(f"copy incoming ({column_list}) from stdin") as copy:
            for game in games:
                copy.write_row(game)
        conn.execute(
            f"""
            insert into bgg_games ({column_list})
            select {column_list} from incoming
            on conflict (bgg_id) do update set {updates}, updated_at = now()
            """
        )
        total = conn.execute("select count(*) from bgg_games").fetchone()[0]
        size = conn.execute("select pg_size_pretty(pg_total_relation_size('bgg_games'))").fetchone()[0]
    return total, size


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sqlite", type=Path, help="path to a boardgames.db file")
    source.add_argument("--download", action="store_true", help="download Scout's latest GitHub release")
    args = parser.parse_args()

    url = guru_db.read_local_url()
    with tempfile.TemporaryDirectory() as tmp:
        sqlite_path = download_release(tmp) if args.download else (args.sqlite or DEFAULT_SQLITE)
        if not Path(sqlite_path).exists():
            sys.exit(f"Not found: {sqlite_path}. Use --sqlite PATH or --download.")
        games = read_games(sqlite_path)

    print(f"Read {len(games):,} games. Uploading...")
    total, size = upsert_games(url, games)
    print(f"Done. bgg_games now holds {total:,} games ({size}).")


if __name__ == "__main__":
    main()
