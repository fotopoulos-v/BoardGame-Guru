"""Requests to remove a rulebook from the library. No Streamlit here.

Nothing is removed automatically: the owner reads each request on the admin page.
"""

import re

import guru_library
from guru_db import connect

MAX_WAITING = 50     # open requests, from everyone together
MAX_PER_VISIT = 3    # counted by the app in the browser session
MAX_REASON_CHARS = 1000
MAX_EMAIL_CHARS = 200

_WAITING_LOCK = 7300152  # any fixed number: makes simultaneous requests queue for the limit check


class RequestRefused(Exception):
    """The request can't be saved; the message says why, in words for the person asking."""


def add_request(url, *, bgg_id, reason, contact_email):
    reason = reason.replace("\x00", "").strip()[:MAX_REASON_CHARS]
    contact_email = contact_email.strip()
    if not bgg_id:
        raise RequestRefused("Pick the game.")
    if not reason:
        raise RequestRefused("Tell us why it should be removed.")
    if len(contact_email) > MAX_EMAIL_CHARS or not re.fullmatch(r"[^\s@<>\x00]+@[^\s@<>\x00]+\.[^\s@<>\x00]+", contact_email):
        raise RequestRefused("Enter a valid email address, so we can answer you.")
    with connect(url) as conn:
        conn.execute("select pg_advisory_xact_lock(%s)", (_WAITING_LOCK,))
        if conn.execute("select count(*) from removal_requests").fetchone()[0] >= MAX_WAITING:
            raise RequestRefused("Too many requests are waiting right now. Please try again in a few days.")
        conn.execute(
            "insert into removal_requests (bgg_id, reason, contact_email) values (%s, %s, %s)",
            (bgg_id, reason, contact_email),
        )


def count_requests(url):
    with connect(url) as conn:
        return conn.execute("select count(*) from removal_requests").fetchone()[0]


def list_requests(url):
    """Open requests, oldest first, with how many documents the game still has in the library."""
    with connect(url) as conn:
        cursor = conn.execute(
            """
            select r.id, r.bgg_id, g.title as game, g.year_published, r.reason, r.contact_email, r.created_at,
                   (select count(*) from documents d
                    where d.bgg_id = r.bgg_id and d.status = 'approved') as num_documents
            from removal_requests r join bgg_games g on g.bgg_id = r.bgg_id
            order by r.created_at, r.id
            """
        )
        return guru_library.rows_as_dicts(cursor)


def close_request(url, request_id):
    """Delete a handled request, including the contact address."""
    with connect(url) as conn:
        conn.execute("delete from removal_requests where id = %s", (request_id,))
