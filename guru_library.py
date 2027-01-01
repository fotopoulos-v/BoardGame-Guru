"""Rulebook library: database queries for games, documents and their chunks.

No Streamlit here, so scripts can use it too. Every function takes the database URL.
"""

import hashlib
from difflib import SequenceMatcher
from urllib.parse import urlparse

import numpy as np

import guru_text
from guru_db import connect

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

DOC_TYPES = {
    "rulebook": "Rulebook",
    "faq": "FAQ",
    "errata": "Errata",
    "reference": "Reference / player aid",
    "expansion": "Expansion rules",
    "other": "Other",
}

# Title used when none is given.
DEFAULT_TITLES = {
    "rulebook": "Rulebook",
    "faq": "FAQ",
    "errata": "Errata",
    "reference": "Player aid",
    "expansion": "Expansion rules",
    "other": "Document",
}

# What a document's source link points to, worked out from the link itself.
SOURCE_KINDS = {
    "official": "official",
    "bgg": "BGG files",
    "archive": "archived copy, publisher site no longer online",
}


def source_kind(url):
    """'archive' for the Wayback Machine, 'bgg' for BoardGameGeek, otherwise 'official'."""
    host = (urlparse(url or "").hostname or "").lower()
    if host == "archive.org" or host.endswith(".archive.org"):
        return "archive"
    if host == "boardgamegeek.com" or host.endswith(".boardgamegeek.com"):
        return "bgg"
    return "official"


# Matches a search term anywhere in the title, or approximately (typos).
_TITLE_MATCH = "(g.title ilike '%%' || %(q)s || '%%' or g.title %% %(q)s)"
_TITLE_ORDER = """
    (lower(g.title) = lower(%(q)s)) desc,
    (g.title ilike %(q)s || '%%') desc,
    similarity(g.title, %(q)s) desc
"""


def rows_as_dicts(cursor):
    names = [c.name for c in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _vector_literal(vector):
    return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"


def _parse_vector(text):
    return np.array(text[1:-1].split(","), dtype="float32")


# ---------- BGG game list ----------

def game_label(game):
    """'Wingspan (2019) · BGG #266192', for lists where the user picks the exact game."""
    year = game["year_published"] or "?"
    expansion = " · expansion" if game["is_expansion"] else ""
    return f"{game['title']} ({year}){expansion} · BGG #{game['bgg_id']}"


def search_bgg_games(url, query, limit=15):
    """Search all BGG games by name, popular ones first among equally good matches."""
    with connect(url) as conn:
        cursor = conn.execute(
            f"""
            select g.bgg_id, g.title, g.year_published, g.is_expansion, g.thumbnail
            from bgg_games g
            where {_TITLE_MATCH}
            order by {_TITLE_ORDER}, g.num_voters desc nulls last
            limit %(limit)s
            """,
            {"q": query.strip(), "limit": limit},
        )
        return rows_as_dicts(cursor)


def get_bgg_game(url, bgg_id):
    with connect(url) as conn:
        cursor = conn.execute(
            "select bgg_id, title, year_published, is_expansion, thumbnail, image "
            "from bgg_games where bgg_id = %s",
            (bgg_id,),
        )
        rows = rows_as_dicts(cursor)
    return rows[0] if rows else None


# ---------- Library (approved documents) ----------

def list_library_games(url, query="", limit=30):
    """Games that have at least one approved document, matching the search if one is given."""
    query = query.strip()
    where = f"and {_TITLE_MATCH}" if query else ""
    order = f"{_TITLE_ORDER}," if query else ""
    with connect(url) as conn:
        cursor = conn.execute(
            f"""
            select g.bgg_id, g.title, g.year_published, g.is_expansion, g.thumbnail, g.image,
                   count(d.id) as num_documents
            from bgg_games g
            join documents d on d.bgg_id = g.bgg_id and d.status = 'approved'
            where true {where}
            group by g.bgg_id
            order by {order} g.title
            limit %(limit)s
            """,
            {"q": query, "limit": limit},
        )
        return rows_as_dicts(cursor)


def get_game_documents(url, bgg_id, status="approved"):
    with connect(url) as conn:
        cursor = conn.execute(
            """
            select id, title, doc_type, edition, is_current, source_url, num_pages
            from documents
            where bgg_id = %s and status = %s
            order by is_current desc, doc_type, title
            """,
            (bgg_id, status),
        )
        return rows_as_dicts(cursor)


def load_chunks(url, document_ids):
    """Chunks of the given documents, with their embeddings as a float32 array.

    Each chunk is {"text", "page_start", "page_end", "source"}, where source is the
    document title, so answers can cite it.
    """
    with connect(url) as conn:
        rows = conn.execute(
            """
            select c.text, c.page_start, c.page_end, d.title, c.embedding::text
            from chunks c join documents d on d.id = c.document_id
            where c.document_id = any(%s)
            order by c.document_id, c.chunk_index
            """,
            (list(document_ids),),
        ).fetchall()
    chunks = [
        {"text": text, "page_start": page_start, "page_end": page_end, "source": title}
        for text, page_start, page_end, title, _ in rows
    ]
    embeddings = np.vstack([_parse_vector(r[4]) for r in rows]) if rows else np.zeros((0, 384), "float32")
    return chunks, embeddings


# ---------- Admin ----------

def find_document_by_sha(url, sha256):
    with connect(url) as conn:
        cursor = conn.execute(
            "select d.id, d.title, d.status, g.title as game from documents d "
            "join bgg_games g on g.bgg_id = d.bgg_id where d.sha256 = %s",
            (sha256,),
        )
        rows = rows_as_dicts(cursor)
    return rows[0] if rows else None


class DocumentRejected(Exception):
    """The PDF can't be added; the message says why, in words for the admin."""


def read_pdf(data):
    """Return (sha256, page texts) of a PDF, or raise DocumentRejected if it has no readable text."""
    try:
        pages = guru_text.extract_pages(data)
    except Exception as e:
        raise DocumentRejected(f"The PDF can't be read ({e}).") from e
    if guru_text.is_scanned(pages):
        raise DocumentRejected("This PDF has no readable text (probably scanned images), so it can't be used.")
    return hashlib.sha256(data).hexdigest(), pages


def process_pdf(data, embed):
    """Turn a PDF into what the library stores: (sha256, page texts, chunks, embeddings)."""
    sha256, pages = read_pdf(data)
    chunks = guru_text.chunk_pages(pages)
    return sha256, pages, chunks, embed([c["text"] for c in chunks])


def store_pdf(url, data, embed, *, bgg_id, title, doc_type, edition, source_url, is_current,
              progress=lambda message: None):
    """Process a PDF and add it to the library as an approved document.

    `embed` turns a list of chunk texts into normalised float32 vectors, so the app can use
    its cached model and scripts their own. Raises DocumentRejected for duplicates and
    unreadable PDFs; a PDF that was only ever a rejected suggestion can be added. Returns {"id", "pages", "chunks"}.
    """
    sha256 = hashlib.sha256(data).hexdigest()
    duplicate = find_document_by_sha(url, sha256)
    if duplicate and duplicate["status"] == "pending":
        raise DocumentRejected(f"This exact PDF is waiting for your review, for {duplicate['game']}. "
                               "Approve it in the Pending view of the admin page.")
    if duplicate and duplicate["status"] == "approved":
        raise DocumentRejected(f"This exact PDF is already stored as '{duplicate['title']}' for "
                               f"{duplicate['game']}.")
    progress("Reading the PDF and building embeddings...")
    sha256, pages, chunks, embeddings = process_pdf(data, embed)
    progress("Saving to the database...")
    document_id = add_document(
        url, bgg_id=bgg_id, title=title, doc_type=doc_type, edition=edition, source_url=source_url,
        is_current=is_current, sha256=sha256, pages=pages, chunks=chunks, embeddings=embeddings,
        embedding_model=EMBEDDING_MODEL_NAME,
    )
    return {"id": document_id, "pages": len(pages), "chunks": len(chunks)}


def add_document(url, *, bgg_id, title, doc_type, edition, source_url, is_current, sha256,
                 pages, chunks, embeddings, embedding_model, status="approved"):
    """Store a processed document with its page texts and chunks, in one transaction.

    Replaces the leftover row of a rejected suggestion of the same PDF, if there is one.
    """
    with connect(url) as conn:
        conn.execute("delete from documents where sha256 = %s and status = 'rejected'", (sha256,))
        document_id = conn.execute(
            """
            insert into documents (bgg_id, title, doc_type, edition, is_current, source_url, sha256,
                                   num_pages, status, reviewed_at, embedding_model)
            values (%s, %s, %s, %s, %s, %s, %s, %s, %s,
                    case when %s then now() end, %s)
            returning id
            """,
            (bgg_id, title, doc_type, edition or None, is_current, source_url or None, sha256,
             len(pages), status, status == "approved", embedding_model),
        ).fetchone()[0]
        insert_text(conn, document_id, pages, chunks, embeddings)
    return document_id


def insert_text(conn, document_id, pages, chunks, embeddings):
    """Store a document's page texts and chunks, as part of the caller's transaction."""
    with conn.cursor() as cursor:
        cursor.executemany(
            "insert into document_pages (document_id, page_number, text) values (%s, %s, %s)",
            [(document_id, number, text) for number, text in enumerate(pages, start=1)],
        )
        cursor.executemany(
            """
            insert into chunks (document_id, chunk_index, page_start, page_end, text, embedding)
            values (%s, %s, %s, %s, %s, %s::vector)
            """,
            [
                (document_id, i, c["page_start"], c["page_end"], c["text"], _vector_literal(e))
                for i, (c, e) in enumerate(zip(chunks, embeddings))
            ],
        )


def matching_games(games, query):
    """Games whose title contains every typed word, allowing small typos ("wingspn")."""
    words = query.lower().split()
    if not words:
        return games

    def word_matches(word, title_words):
        return any(word in t or SequenceMatcher(None, word, t).ratio() >= 0.75 for t in title_words)

    return [g for g in games
            if all(word_matches(w, g["title"].lower().replace(":", " ").split()) for w in words)]


def list_documents(url):
    """Every approved document with its game and chunk count, for the admin page."""
    with connect(url) as conn:
        cursor = conn.execute(
            """
            select d.id, d.bgg_id, g.title as game, g.year_published, g.thumbnail,
                   d.title, d.doc_type, d.edition, d.is_current, d.source_url, d.num_pages,
                   d.status, d.submitted_at,
                   (select count(*) from chunks c where c.document_id = d.id) as num_chunks
            from documents d join bgg_games g on g.bgg_id = d.bgg_id
            where d.status = 'approved'
            order by g.title, d.is_current desc, d.doc_type, d.title
            """
        )
        return rows_as_dicts(cursor)


def update_document(url, document_id, *, title, doc_type, edition, source_url, is_current):
    with connect(url) as conn:
        conn.execute(
            """
            update documents
            set title = %s, doc_type = %s, edition = %s, source_url = %s, is_current = %s
            where id = %s
            """,
            (title, doc_type, edition or None, source_url or None, is_current, document_id),
        )


def delete_document(url, document_id):
    """Delete a document; its pages, chunks and any pending file go with it."""
    with connect(url) as conn:
        conn.execute("delete from documents where id = %s", (document_id,))


def database_size(url):
    with connect(url) as conn:
        return conn.execute("select pg_size_pretty(pg_database_size(current_database()))").fetchone()[0]
