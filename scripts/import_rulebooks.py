"""Add many rulebooks to the library at once, from a folder of PDFs and a CSV manifest.

The folder (rulebooks_inbox/ by default, not kept in git) holds the PDFs and manifest.csv,
one row per PDF:

    file         PDF file name in the folder
    bgg_id       BGG id of the game (the script guesses it from the file name)
    game         official BGG name, for you to check the guess (ignored on import)
    doc_type     rulebook, faq, errata, reference, expansion or other
    title        shown in citations; empty = the type's default title, e.g. "Rulebook"
    edition      optional, e.g. "2nd edition" or "v1.2"
    source_url   where the PDF officially comes from; empty only if no public copy exists
    is_current   yes or no (an older edition you want to keep)
    notes        anything you like; "english ok" imports a PDF the English check doubts

Usage, from the repository root:
    python scripts/import_rulebooks.py prepare   # add a row for every PDF not in the manifest yet
    python scripts/import_rulebooks.py check     # check every row and report; changes nothing
    python scripts/import_rulebooks.py import    # check, then add the good rows to the library

Rows that fail a check are skipped, never half-imported. After a row is imported its PDF
moves to imported/ and the row to imported/manifest.csv, so the inbox shows what is left.
Running it again is safe: a PDF already in the library is skipped.
"""

import os

# One thread for the maths libraries, set before numpy and torch load. On older processors
# without AVX, torch's multi-threaded code now and then crashes with "Illegal instruction";
# single-threaded it is reliable, and fast enough for a batch import.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import guru_db  # noqa: E402
import guru_library  # noqa: E402

DEFAULT_INBOX = ROOT / "rulebooks_inbox"
COLUMNS = ["file", "bgg_id", "game", "doc_type", "title", "edition", "source_url", "is_current", "notes"]
MAX_MB = 50
YES, NO = {"yes", "y", "true", "1", ""}, {"no", "n", "false", "0"}

# Words in file names that say what kind of document it is, not which game.
TYPE_WORDS = [
    ("errata", "errata"), ("faq", "faq"), ("player aid", "reference"), ("reference", "reference"),
    ("quick start", "other"), ("quickstart", "other"), ("expansion", "expansion"),
]
NOISE_WORDS = {
    "rulebook", "rules", "rule", "book", "faq", "errata", "reference", "player", "aid", "en", "eng",
    "english", "web", "final", "print", "digital", "version", "manual", "lowres", "low", "res", "hq",
    "pdf", "board", "boardgame", "quick", "start", "quickstart", "compressed",
}
# Very common English words: an English rulebook is full of them.
ENGLISH_WORDS = {"the", "and", "of", "to", "a", "in", "you", "is", "your", "each", "player", "card", "turn"}


# ---------- Manifest ----------

def read_manifest(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{c: (row.get(c) or "").strip() for c in COLUMNS} for row in csv.DictReader(f)]


def write_manifest(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# ---------- prepare ----------

def guess_from_file_name(name):
    """Return (search words for the game, document type) from a PDF's file name."""
    words = re.sub(r"([a-z])([A-Z])", r"\1 \2", Path(name).stem)
    words = re.sub(r"[_\-.+()\[\]]+", " ", words).lower()
    doc_type = next((t for w, t in TYPE_WORDS if w in words), "rulebook")
    query = [w for w in words.split() if w not in NOISE_WORDS and not re.fullmatch(r"v?\d+(\.\d+)*", w)]
    return " ".join(query), doc_type


def prepare(url, inbox, manifest):
    rows = read_manifest(manifest)
    listed = {r["file"] for r in rows}
    new = sorted(p.name for p in inbox.glob("*.pdf") if p.name not in listed)
    for name in new:
        query, doc_type = guess_from_file_name(name)
        matches = guru_library.search_bgg_games(url, query, limit=1) if query else []
        game = matches[0] if matches else None
        rows.append({
            "file": name,
            "bgg_id": str(game["bgg_id"]) if game else "",
            "game": f"{game['title']} ({game['year_published'] or '?'})" if game else "NOT FOUND, fill in bgg_id",
            "doc_type": doc_type, "title": "", "edition": "", "source_url": "", "is_current": "yes",
            "notes": "",
        })
        print(f"  {name}  ->  {rows[-1]['game']}  [{doc_type}]")
    write_manifest(manifest, rows)
    print(f"\n{len(new)} new row(s) added to {manifest}. Check the games and add the source links, "
          f"then run 'check'.")


# ---------- check ----------

def looks_english(pages):
    """True if most of the text is English (all pages count, so a translated or blank front part can't fool it)."""
    words = re.findall(r"[a-z]+", " ".join(pages).lower())
    return not words or sum(w in ENGLISH_WORDS for w in words) / len(words) >= 0.08


def check_row(url, inbox, row, seen_sha):
    """Return (problems, warnings, info) for a row; info has what the import needs."""
    problems, warnings = [], []
    info = {}
    path = inbox / row["file"]
    if not row["file"] or not path.is_file():
        return [f"file not found: {row['file'] or '(empty)'}"], [], info

    game = None
    if not row["bgg_id"].isdigit():
        problems.append("bgg_id missing or not a number")
    else:
        game = guru_library.get_bgg_game(url, int(row["bgg_id"]))
        if not game:
            problems.append(f"no BGG game with id {row['bgg_id']}")
        else:
            info["game"] = game
    if row["doc_type"] not in guru_library.DOC_TYPES:
        problems.append(f"doc_type must be one of: {', '.join(guru_library.DOC_TYPES)}")
    link = row["source_url"]
    if link and not link.startswith(("http://", "https://")):
        problems.append("source_url must start with https:// (or be empty)")
    elif not link:
        warnings.append("no source link (users get the BGG page)")
    if row["is_current"].lower() not in YES | NO:
        problems.append("is_current must be yes or no")

    size_mb = path.stat().st_size / 1e6
    if size_mb > MAX_MB:
        warnings.append(f"large file ({size_mb:.0f} MB)")
    data = path.read_bytes()
    try:
        sha256, pages = guru_library.read_pdf(data)
    except guru_library.DocumentRejected as e:
        return problems + [str(e)], warnings, info
    duplicate = guru_library.find_document_by_sha(url, sha256)
    if duplicate:
        problems.append(f"already in the library as '{duplicate['title']}' for {duplicate['game']}")
    if sha256 in seen_sha:
        problems.append(f"same PDF as {seen_sha[sha256]} in this manifest")
    seen_sha.setdefault(sha256, row["file"])
    if not looks_english(pages) and "english ok" not in row["notes"].lower():
        problems.append("doesn't look like English (write 'english ok' in notes if it is)")
    info.update(data=data, pages=len(pages), size_mb=size_mb)
    return problems, warnings, info


def check(url, inbox, manifest):
    rows = read_manifest(manifest)
    if not rows:
        print(f"No rows in {manifest}. Put PDFs in {inbox} and run 'prepare' first.")
        return []
    results, seen_sha = [], {}
    for row in rows:
        problems, warnings, info = check_row(url, inbox, row, seen_sha)
        results.append((row, problems, warnings, info))
        game = info.get("game")
        name = f"{game['title']} ({game['year_published'] or '?'})" if game else row["game"] or "?"
        title = row["title"] or guru_library.DEFAULT_TITLES.get(row["doc_type"], "?")
        size = f"{info['pages']} pages, {info['size_mb']:.1f} MB" if "pages" in info else ""
        mark = "SKIP" if problems else ("WARN" if warnings else "OK  ")
        print(f"{mark} {row['file']}\n     {name} · {title} · {size}")
        for p in problems:
            print(f"     ✗ {p}")
        for w in warnings:
            print(f"     ! {w}")
    ok = sum(1 for _, p, _, _ in results if not p)
    print(f"\n{ok} of {len(rows)} row(s) can be imported, {len(rows) - ok} will be skipped.")
    return results


# ---------- import ----------

def load_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(guru_library.EMBEDDING_MODEL_NAME)

    def embed(texts):
        return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False).astype("float32")
    return embed


def import_rows(url, inbox, manifest):
    results = check(url, inbox, manifest)
    todo = [(row, info) for row, problems, _, info in results if not problems]
    if not todo:
        return
    print(f"\nImporting {len(todo)} document(s)...")
    embed = load_embedder()
    done_dir = inbox / "imported"
    done_dir.mkdir(exist_ok=True)
    done_manifest = done_dir / "manifest.csv"
    remaining = [row for row, problems, _, _ in results if problems]
    imported = read_manifest(done_manifest)
    for row, info in todo:
        title = row["title"] or guru_library.DEFAULT_TITLES[row["doc_type"]]
        try:
            result = guru_library.store_pdf(
                url, info["data"], embed, bgg_id=info["game"]["bgg_id"], title=title,
                doc_type=row["doc_type"], edition=row["edition"], source_url=row["source_url"],
                is_current=row["is_current"].lower() in YES,
            )
        except Exception as e:  # keep going with the other rows
            print(f"  ✗ {row['file']}: {e}")
            remaining.append(row)
            continue
        shutil.move(inbox / row["file"], done_dir / row["file"])
        imported.append(row)
        print(f"  ✓ {info['game']['title']} · {title} ({result['pages']} pages, {result['chunks']} chunks)")
    # Save after every run, so the inbox manifest lists only what is left.
    write_manifest(done_manifest, imported)
    write_manifest(manifest, remaining)
    print(f"\nDone. {len(remaining)} row(s) left in {manifest}. The live app shows new games within "
          f"5 minutes (its library list is cached).")


def main():
    sys.stdout.reconfigure(line_buffering=True)  # show progress line by line, even when piped
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "check", "import"])
    parser.add_argument("--inbox", type=Path, default=DEFAULT_INBOX, help="folder with the PDFs and manifest.csv")
    args = parser.parse_args()
    inbox = args.inbox.resolve()
    inbox.mkdir(exist_ok=True)
    manifest = inbox / "manifest.csv"
    url = guru_db.read_local_url()
    {"prepare": prepare, "check": check, "import": import_rows}[args.command](url, inbox, manifest)


if __name__ == "__main__":
    main()
