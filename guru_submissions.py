"""Rulebooks suggested by users: limits, saving, and the owner's approve / reject.

No Streamlit here. A submission is a 'pending' row in documents, with its PDF in
pending_files. The PDF is deleted when the submission is approved or rejected; a rejected
row stays, so the same file can't be sent again.
"""

import hashlib
import re
from urllib.parse import urlparse

from psycopg.errors import UniqueViolation

import guru_library
import guru_text
from guru_db import connect
from guru_library import DocumentRejected

MAX_MB = 100
MAX_PAGES = 150
MAX_STORED_MB = 300  # all waiting PDFs together: the free database holds 1 GB
MAX_WAITING = 15     # submissions waiting for review, from all users together
MAX_PER_VISIT = 3    # counted by the app in the browser session
MAX_LINK_CHARS = 500
MAX_EDITION_CHARS = 60
MAX_NOTE_CHARS = 500

_WAITING_LOCK = 7300151  # any fixed number: makes simultaneous submissions queue for the limit check


def is_web_link(link):
    """True for a plausible http(s) address. Refuses characters that could break out of a link."""
    if len(link) > MAX_LINK_CHARS or re.search(r"[\s<>\"'`\\]", link):
        return False
    try:
        parts = urlparse(link)
        return parts.scheme in ("http", "https") and "." in (parts.hostname or "")
    except ValueError:
        return False


def is_too_large(data, pages):
    return len(data) > MAX_MB * 1_000_000 or len(pages) > MAX_PAGES


def submit(url, data, file_name, pages, *, bgg_id, doc_type, edition="", source_url="", note=""):
    """Save a user's rulebook for review. `pages` are its page texts, already extracted.

    Raises DocumentRejected, with a message for the user, if it can't be accepted. A PDF over
    the size or page limit, or with no storage left, is saved without the file. Returns {"id", "file_saved"}.
    """
    if not is_web_link(source_url):
        raise DocumentRejected("The source link must be a full web address starting with https://.")
    if doc_type not in guru_library.DOC_TYPES:
        raise DocumentRejected("Unknown document type.")
    if guru_text.is_scanned(pages):
        raise DocumentRejected("This PDF has no readable text (probably scanned images).")
    if not guru_text.looks_english(pages):
        raise DocumentRejected("This PDF doesn't look like English. The library has English rulebooks only.")

    sha256 = hashlib.sha256(data).hexdigest()
    try:
        with connect(url) as conn:
            conn.execute("select pg_advisory_xact_lock(%s)", (_WAITING_LOCK,))
            known = conn.execute("select status from documents where sha256 = %s", (sha256,)).fetchone()
            if known:
                raise DocumentRejected(_KNOWN_FILE[known[0]])
            waiting = conn.execute("select count(*) from documents where status = 'pending'").fetchone()[0]
            if waiting >= MAX_WAITING:
                raise DocumentRejected("Too many suggestions are waiting for review. Please try again in a few days.")
            stored = conn.execute("select coalesce(sum(octet_length(pdf)), 0) from pending_files").fetchone()[0]
            keep_file = not is_too_large(data, pages) and stored + len(data) <= MAX_STORED_MB * 1_000_000
            document_id = conn.execute(
                """
                insert into documents (bgg_id, title, doc_type, edition, source_url, sha256, num_pages,
                                       status, submitter_note)
                values (%s, %s, %s, %s, %s, %s, %s, 'pending', %s)
                returning id
                """,
                (bgg_id, guru_library.DEFAULT_TITLES[doc_type], doc_type,
                 _clean(edition, MAX_EDITION_CHARS), source_url, sha256, len(pages),
                 _clean(note, MAX_NOTE_CHARS)),
            ).fetchone()[0]
            if keep_file:
                conn.execute(
                    "insert into pending_files (document_id, file_name, pdf) values (%s, %s, %s)",
                    (document_id, _clean(file_name, 200) or "rulebook.pdf", data),
                )
    except UniqueViolation as e:  # the owner added the same PDF at this very moment
        raise DocumentRejected(_KNOWN_FILE["approved"]) from e
    return {"id": document_id, "file_saved": keep_file}


_KNOWN_FILE = {
    "approved": "This PDF is already in the library.",
    "pending": "This PDF has already been suggested and is waiting for review.",
    "rejected": "This PDF was reviewed before and wasn't accepted for the library.",
}


def _clean(text, limit):
    return (text or "").replace("\x00", "").strip()[:limit] or None


# ---------- Review ----------

def count_pending(url):
    with connect(url) as conn:
        return conn.execute("select count(*) from documents where status = 'pending'").fetchone()[0]


def list_pending(url):
    """Submissions waiting for review, oldest first. file_size is None if the PDF wasn't kept."""
    with connect(url) as conn:
        cursor = conn.execute(
            """
            select d.id, d.bgg_id, g.title as game, g.year_published, g.thumbnail, d.title, d.doc_type,
                   d.edition, d.source_url, d.num_pages, d.submitter_note, d.submitted_at,
                   f.file_name, octet_length(f.pdf) as file_size
            from documents d
            join bgg_games g on g.bgg_id = d.bgg_id
            left join pending_files f on f.document_id = d.id
            where d.status = 'pending'
            order by d.submitted_at, d.id
            """
        )
        return guru_library.rows_as_dicts(cursor)


def get_pending_pdf(url, document_id):
    with connect(url) as conn:
        row = conn.execute("select pdf from pending_files where document_id = %s", (document_id,)).fetchone()
    return bytes(row[0]) if row else None


def approve(url, document_id, embed, *, bgg_id, title, doc_type, edition, source_url, is_current,
            data=None, progress=lambda message: None):
    """Process a submission and publish it in the library, with the owner's corrections.

    `data` is the PDF for a submission that was too large to keep. Everything is saved in one
    transaction, so a failure leaves the submission waiting. Returns {"pages", "chunks"}.
    """
    data = data or get_pending_pdf(url, document_id)
    if not data:
        raise DocumentRejected("There is no PDF for this submission. It may have been reviewed already.")
    progress("Reading the PDF and building embeddings...")
    sha256, pages, chunks, embeddings = guru_library.process_pdf(data, embed)
    progress("Saving to the database...")
    try:
        with connect(url) as conn:
            updated = conn.execute(
                """
                update documents
                set bgg_id = %s, title = %s, doc_type = %s, edition = %s, source_url = %s, is_current = %s,
                    sha256 = %s, num_pages = %s, embedding_model = %s, status = 'approved', reviewed_at = now()
                where id = %s and status = 'pending'
                """,
                (bgg_id, title, doc_type, edition or None, source_url or None, is_current, sha256,
                 len(pages), guru_library.EMBEDDING_MODEL_NAME, document_id),
            ).rowcount
            if not updated:
                raise DocumentRejected("This submission was already reviewed.")
            guru_library.insert_text(conn, document_id, pages, chunks, embeddings)
            conn.execute("delete from pending_files where document_id = %s", (document_id,))
    except UniqueViolation as e:
        raise DocumentRejected("This exact PDF is already stored for another document.") from e
    return {"pages": len(pages), "chunks": len(chunks)}


def reject(url, document_id):
    """Delete the submission's PDF and note; its fingerprint stays. False if already reviewed."""
    with connect(url) as conn:
        updated = conn.execute(
            "update documents set status = 'rejected', reviewed_at = now(), submitter_note = null "
            "where id = %s and status = 'pending'",
            (document_id,),
        ).rowcount
        if updated:
            conn.execute("delete from pending_files where document_id = %s", (document_id,))
    return bool(updated)
