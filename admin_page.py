"""Admin page for the rulebook library, opened with ?admin in the app's address.

Signs in with the password in the Streamlit secrets ([admin] password = "...").
Adding a document processes the PDF once and stores its page texts, chunks and
embeddings; the PDF itself is not kept.
"""

import hmac
import time
from collections import defaultdict
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import streamlit as st

import guru_activity
import guru_cache
import guru_library
import guru_removals
import guru_submissions

DEFAULT_TITLES = guru_library.DEFAULT_TITLES


VIEW_ADD = "➕ Add a document"
VIEW_LIBRARY = "📚 Library"
VIEW_PENDING = "📥 Pending"
VIEW_REMOVALS = "⚠️ Removals"
VIEW_ACTIVITY = "📊 Activity"
SOURCE_HELP = (
    "Where the PDF officially comes from. Users get this link, never the PDF. Use the publisher's page "
    "if it is online. If the publisher has closed, use a BGG Files page for the game, or a Wayback Machine "
    "(web.archive.org) snapshot of the publisher's rules or download page from before it closed. "
    "The app labels BGG and archived links automatically. Leave it empty only if no public copy exists "
    "anywhere: users then get the game's BGG page, and the document is marked ⚠️ here."
)

# Admin-only styles: the app's own CSS makes buttons and the upload box large, which
# wastes space in the admin lists.
COMPACT_CSS = """
<style>
div[data-testid="stVerticalBlock"] { gap: 0.45rem !important; }
div[data-testid="stButton"] > button, div[data-testid="stFormSubmitButton"] > button,
div[data-testid="stPopover"] button {
    width: auto !important; height: auto !important; min-height: 30px !important;
    padding: 2px 12px !important; font-size: 14px !important; transform: none !important;
}
div[data-testid="stFileUploader"] > section {
    padding: 10px !important; min-height: 0 !important; font-size: 14px !important;
}
.admin-game { font-size: 16px; font-weight: 700; color: #FFB703; line-height: 1.3; cursor: help; }
.admin-doc { font-size: 14px; line-height: 1.35; cursor: help; }
.admin-doc small { color: #B9A9CC; }
/* Streamlit gives text blocks a -1rem bottom margin that a paragraph's own margin normally
   cancels; the game rows use plain lines, so reset it or the text sits low in the box. */
div[class*="st-key-admin_game_"] div[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
/* A little tighter inside each game's box */
div[class*="st-key-admin_game_"] { padding: 6px 12px !important; }
div[class*="st-key-admin_game_"] div[data-testid="stVerticalBlock"] { gap: 0.35rem !important; }
/* ➕ Add and ✏️ Edit: side by side, exactly the same size (same widget, same rule) */
div[class*="st-key-admin_game_"] div[data-testid="stButton"] > button {
    width: 84px !important; min-width: 84px !important; max-width: 84px !important;
    height: 30px !important; min-height: 30px !important;
    padding: 0 6px !important; font-size: 13px !important; justify-content: center !important;
}
/* More room than the chat page */
div[data-testid="stMainBlockContainer"] { max-width: 1040px !important; }
/* Options as a grid of equal boxes. The Pending list stays a list: its lines are long. */
div:not(.st-key-admin_pending_pick) > div[data-testid="stRadio"] div[role="radiogroup"] {
    display: grid !important; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 8px !important; width: 100% !important;
    align-items: stretch !important;
}
div:not(.st-key-admin_pending_pick) > div[data-testid="stRadio"] div[role="radiogroup"] > label {
    margin: 0 !important; padding: 7px 10px !important; border: 1px solid #6A2B96; border-radius: 8px; cursor: pointer;
}
div:not(.st-key-admin_pending_pick) > div[data-testid="stRadio"] div[role="radiogroup"] > label:hover { border-color: #FFB703; }
div:not(.st-key-admin_pending_pick) > div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    border-color: #FFB703; background: #2D1940;
}
/* Sign out, Refresh and Delete: at the right edge of the page */
.st-key-admin_sign_out, .st-key-admin_activity_refresh, div[class*="st-key-admin_erase_"] { width: 100% !important; }
.st-key-admin_sign_out div[data-testid="stButton"], .st-key-admin_activity_refresh div[data-testid="stButton"],
div[class*="st-key-admin_erase_"] div[data-testid="stButton"] {
    display: flex !important; justify-content: flex-end; width: 100% !important;
}
.st-key-admin_sign_out p, .st-key-admin_activity_refresh p { white-space: nowrap; }
/* Activity: plain HTML tables, because Streamlit's own need pyarrow, which fails on Streamlit Cloud */
.act-totals { display: flex; flex-wrap: wrap; gap: 8px; }
.act-totals div { flex: 1 1 90px; border: 1px solid #6A2B96; border-radius: 8px; padding: 6px 10px; font-size: 13px; color: #B9A9CC; }
.act-totals b { display: block; font-size: 24px; line-height: 1.2; color: #FFB703; }
.act-table { width: 100%; border-collapse: collapse; font-size: 14px; }
.act-table th, .act-table td { border: none !important; border-bottom: 1px solid #3B2350 !important; padding: 4px 8px !important; text-align: right; }
.act-table th { color: #B9A9CC; font-weight: 600; }
.act-table th:first-child, .act-table td:first-child { text-align: left; overflow-wrap: anywhere; }
</style>
"""


def render(url):
    st.markdown(COMPACT_CSS, unsafe_allow_html=True)
    col_title, col_back, col_out = st.columns([5, 2, 1.3], vertical_alignment="center")
    col_title.markdown("<h3 style='color:#FAFAFA; margin:0;'>🛠️ Library admin</h3>", unsafe_allow_html=True)
    col_back.markdown("[← Back to the app](/?uncounted)",
                      help="Opens the app without counting your own use. Bookmark that address to use it every time.")
    if st.session_state.get("admin_ok") and col_out.button("Sign out", key="admin_sign_out"):
        st.session_state.pop("admin_ok", None)
        st.rerun()

    if not url:
        st.error("No database is configured. Add [neon] url to the Streamlit secrets.")
        return
    if not _signed_in():
        return

    view = st.radio("View", [VIEW_ADD, VIEW_LIBRARY, VIEW_PENDING, VIEW_REMOVALS, VIEW_ACTIVITY], horizontal=True, width="stretch",
                    label_visibility="collapsed", key="admin_view", on_change=_close_edit)

    # Not in the radio's own label: Streamlit resets a radio when one of its labels changes.
    if view != VIEW_PENDING:
        waiting = guru_submissions.count_pending(url)
        if waiting:
            st.info(f"📥 {waiting} suggested rulebook(s) waiting in the Pending view.")
    if view != VIEW_REMOVALS:
        requests = guru_removals.count_requests(url)
        if requests:
            st.warning(f"⚠️ {requests} removal request(s) waiting in the Removals view.")

    if view == VIEW_ADD:
        _add_document(url)
    elif view == VIEW_PENDING:
        _pending(url)
    elif view == VIEW_REMOVALS:
        _removals(url)
    elif view == VIEW_ACTIVITY:
        _activity(url)
    elif st.session_state.get("admin_edit_game"):
        _edit_page(url, st.session_state.admin_edit_game)
    else:
        _library(url)


# ---------- Sign-in ----------

def _signed_in():
    if st.session_state.get("admin_ok"):
        return True
    password = st.secrets.get("admin", {}).get("password", "")
    if not password:
        st.error('The admin password is not set. Add [admin] password = "..." to the Streamlit secrets.')
        return False
    with st.form("admin_sign_in"):
        attempt = st.text_input("Admin password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(attempt.encode(), password.encode()):
            st.session_state.admin_ok = True
            st.rerun()
        time.sleep(2)  # slows down guessing
        st.error("Wrong password.")
    return False


# ---------- Add a document ----------

def _next_game():
    """Start over with an empty game search."""
    st.session_state.pop("admin_last_added", None)
    st.session_state.admin_game_query = ""
    st.session_state.pop("admin_game", None)


def _same_game():
    """Add another document for the game just used.

    The search box and game picker were not on the "Added" page, so Streamlit forgot their
    values. Without putting them back, the form is lost when it is submitted.
    """
    added = st.session_state.pop("admin_last_added", None)
    if added:
        st.session_state.admin_game_query = added["query"]
        st.session_state.admin_game = added["bgg_id"]


def _add_document(url):
    added = st.session_state.get("admin_last_added")
    if added:
        st.success(f"✅ Added '{added['title']}' for {added['game']}: "
                   f"{added['pages']} pages, {added['chunks']} chunks.")
        st.markdown("What next?")
        col_next, col_same = st.columns(2)
        col_next.button("🎲 Next game", on_click=_next_game, key="admin_next_game",
                        help="Clear everything and add a rulebook for another game")
        col_same.button("➕ Same game", on_click=_same_game, key="admin_same_game",
                        help=f"Add another document (FAQ, expansion...) for {added['game']}")
        return

    query = st.text_input("1. Find the game on BoardGameGeek", placeholder="e.g. Wingspan", key="admin_game_query")
    if not query.strip():
        st.caption("Type part of the game's name.")
        return

    games = guru_library.search_bgg_games(url, query)
    if not games:
        st.warning("No BGG game matches that name. Try another spelling.")
        return
    labels = {g["bgg_id"]: guru_library.game_label(g) for g in games}
    bgg_id = st.selectbox("2. Pick the exact game", list(labels), format_func=labels.get, key="admin_game")
    game = next(g for g in games if g["bgg_id"] == bgg_id)

    col_image, col_info = st.columns([1, 9], vertical_alignment="center")
    with col_image:
        if game["thumbnail"]:
            st.image(game["thumbnail"], width=48)
    with col_info:
        existing = guru_library.get_game_documents(url, bgg_id)
        already = ("Already in the library: " + ", ".join(escape(d["title"]) for d in existing)) if existing \
            else "Nothing in the library yet"
        st.markdown(
            f"<p class='admin-doc'><b>{escape(game['title'])}</b> ({game['year_published'] or '?'}) · "
            f"<a href='https://boardgamegeek.com/boardgame/{bgg_id}' target='_blank'>BGG ↗</a><br>"
            f"<small>{already}</small></p>",
            unsafe_allow_html=True,
        )

    with st.form("admin_add_document", clear_on_submit=True):
        types = list(guru_library.DOC_TYPES)
        has_rulebook = any(d["doc_type"] == "rulebook" for d in existing)
        doc_type = st.radio("3. Document type", types, index=types.index("faq" if has_rulebook else "rulebook"),
                            format_func=guru_library.DOC_TYPES.get, horizontal=True, width="stretch")
        col_title, col_edition = st.columns(2)
        title = col_title.text_input("Title (shown in citations)", placeholder="Empty = the type, e.g. FAQ")
        edition = col_edition.text_input("Edition or version (optional)", placeholder="e.g. 2nd edition, v1.2")
        source_url = st.text_input("Source link (empty only if no public copy exists)", help=SOURCE_HELP,
                                   placeholder="Publisher page, BGG Files page, or a Wayback Machine copy")
        is_current = st.checkbox("Current version (untick for an older edition you want to keep)", value=True)
        pdf = st.file_uploader("PDF", type=["pdf"])
        submitted = st.form_submit_button("Add to library")

    if submitted:
        _store_document(url, game, doc_type, title.strip() or DEFAULT_TITLES[doc_type],
                        edition.strip(), source_url.strip(), is_current, pdf)


def _store_document(url, game, doc_type, title, edition, source_url, is_current, pdf):
    if pdf is None:
        st.error("Choose a PDF file.")
        return
    if not _valid_link(source_url):
        return

    with st.status(f"Adding '{title}' for {game['title']}...", expanded=True) as status:
        try:
            result = guru_library.store_pdf(
                url, pdf.getvalue(), lambda texts: guru_cache.embed_chunks(tuple(texts)),
                bgg_id=game["bgg_id"], title=title, doc_type=doc_type, edition=edition,
                source_url=source_url, is_current=is_current, progress=status.write,
            )
        except guru_library.DocumentRejected as e:
            status.update(label="Not added", state="error")
            st.error(str(e))
            return
        guru_cache.clear_library_caches()
        status.update(label="Added to the library", state="complete", expanded=False)

    st.session_state.admin_last_added = {
        "title": title, "game": game["title"], "pages": result["pages"], "chunks": result["chunks"],
        "bgg_id": game["bgg_id"], "query": st.session_state.admin_game_query,
    }
    st.rerun()


# ---------- Library list ----------

def _add_for_game(bgg_id, title):
    """Open the add form with this game already chosen (for a FAQ, errata, expansion...)."""
    st.session_state.admin_view = VIEW_ADD
    st.session_state.admin_game_query = title
    st.session_state.admin_game = bgg_id
    st.session_state.pop("admin_last_added", None)


GAMES_PER_PAGE = 20  # the browser needs about half a minute to draw every game at once


def _reset_game_count():
    st.session_state.admin_games_shown = GAMES_PER_PAGE


def _show_more_games():
    st.session_state.admin_games_shown += GAMES_PER_PAGE


def _library(url):
    documents = guru_library.list_documents(url)
    if not documents:
        st.info("The library is empty. Add the first document in the other view.")
        return

    by_game = defaultdict(list)
    for doc in documents:
        by_game[(doc["bgg_id"], doc["game"], doc["year_published"], doc["thumbnail"])].append(doc)
    flash = st.session_state.pop("admin_flash", None)
    if flash:
        st.success(flash)
    st.caption(f"{len(documents)} documents for {len(by_game)} games · "
               f"database size {guru_library.database_size(url)} of 1 GB · "
               f"✅ current · 🗄️ older edition · ⚠️ no source link · hover a game for details")

    # Streamlit forgets a widget that isn't on the page, so the search is kept apart while a game is edited.
    # Assigned on every run: otherwise the box can come back empty while the list is still filtered.
    st.session_state.setdefault("admin_games_shown", GAMES_PER_PAGE)
    st.session_state.admin_library_query = st.session_state.get(
        "admin_library_query", st.session_state.get("admin_library_kept", ""))
    query = st.text_input("Search the library", placeholder=f"🔍 Search {len(by_game)} games by name...",
                          label_visibility="collapsed", key="admin_library_query", on_change=_reset_game_count)
    st.session_state.admin_library_kept = query
    matches = guru_library.matching_games([{"title": key[1], "key": key} for key in by_game], query)
    shown = matches[:st.session_state.admin_games_shown]
    if not matches:
        st.info(f"No game in the library matches “{query.strip()}”.")
    elif len(shown) < len(matches) or query.strip():
        st.caption(f"Showing {len(shown)} of {len(matches)} games")

    for bgg_id, game, year, thumbnail in (match["key"] for match in shown):
        docs = by_game[(bgg_id, game, year, thumbnail)]
        with st.container(border=True, key=f"admin_game_{bgg_id}"):
            col_image, col_text, col_add, col_edit = st.columns([1, 9, 2, 2], vertical_alignment="center")
            with col_image:
                if thumbnail:
                    st.image(thumbnail, width=30)
            # Name plus a short line of document names; the details show on hover.
            details = _details_tooltip(docs)
            col_text.markdown(
                f"<div title='{details}'><div class='admin-game'>{escape(game)} ({year or '?'})</div>"
                f"<div class='admin-doc'>{' · '.join(_doc_name(d) for d in docs)}</div></div>",
                unsafe_allow_html=True,
            )
            col_add.button("➕ Add", key=f"admin_add_for_{bgg_id}", on_click=_add_for_game, args=(bgg_id, game),
                           help="Add a FAQ, errata, expansion rules... for this game")
            col_edit.button("✏️ Edit", key=f"admin_edit_for_{bgg_id}", on_click=_open_edit, args=(bgg_id,),
                            help="Edit or delete the documents of this game")
    if len(shown) < len(matches):
        st.button("Show more", key="admin_more_games", on_click=_show_more_games)


def _valid_link(source_url):
    """An empty link is allowed (no public copy exists); anything else must be a web address."""
    if not source_url or source_url.startswith(("http://", "https://")):
        return True
    st.error("The source link must start with https:// (or leave it empty if no public copy exists).")
    return False


def _link_kind(doc):
    kind = guru_library.source_kind(doc["source_url"])
    return "official link" if kind == "official" else guru_library.SOURCE_KINDS[kind]


def _doc_name(doc):
    """Short visible name of a document, with its official link."""
    marker = "✅" if doc["is_current"] else "🗄️"
    edition = f" ({escape(doc['edition'])})" if doc["edition"] else ""
    link = (f" <a href='{escape(doc['source_url'])}' target='_blank' title='{_link_kind(doc)}'>↗</a>"
            if doc["source_url"] else " <span title='No source link'>⚠️</span>")
    return f"{marker} {escape(doc['title'])}{edition}{link}"


def _details_tooltip(docs):
    """Hover text with each document's details, one line per document."""
    lines = []
    for doc in docs:
        edition = f" ({doc['edition']})" if doc["edition"] else ""
        state = "current" if doc["is_current"] else "older edition"
        lines.append(f"{doc['title']}{edition}: {guru_library.DOC_TYPES[doc['doc_type']]} · "
                     f"{doc['num_pages']} pages · {doc['num_chunks']} chunks · {state} · {doc['status']}"
                     + ("" if doc["source_url"] else " · no source link"))
    return "&#10;".join(escape(line, quote=True) for line in lines)  # &#10; = line break in a tooltip


# ---------- Pending submissions ----------

def _pending(url):
    """Review the rulebooks users suggested, one at a time."""
    flash = st.session_state.pop("admin_flash", None)
    if flash:
        st.success(flash)
    pending = guru_submissions.list_pending(url)
    if not pending:
        st.info("Nothing is waiting for review.")
        return

    by_id = {p["id"]: p for p in pending}
    if st.session_state.get("admin_pending_pick") not in by_id:
        st.session_state.pop("admin_pending_pick", None)  # reviewed since it was picked
    st.caption(f"{len(pending)} of at most {guru_submissions.MAX_WAITING} waiting, oldest first")
    picked = st.radio(
        "Submission", list(by_id), label_visibility="collapsed", key="admin_pending_pick",
        format_func=lambda i: f"{by_id[i]['game']} · {guru_library.DOC_TYPES[by_id[i]['doc_type']]} · "
                              f"{by_id[i]['submitted_at']:%d %b %Y}",
    )
    with st.container(border=True):
        _review(url, by_id[picked])


def _review(url, item):
    key = item["id"]
    has_file = item["file_size"] is not None
    col_image, col_text = st.columns([1, 9], vertical_alignment="center")
    with col_image:
        if item["thumbnail"]:
            st.image(item["thumbnail"], width=48)
    size = f"{item['file_size'] / 1e6:.1f} MB" if has_file else "PDF not stored"
    col_text.markdown(
        f"<div class='admin-game'>{escape(item['game'])} ({item['year_published'] or '?'})</div>"
        f"<div class='admin-doc'>{item['num_pages']} pages · {size} · "
        f"<a href='https://boardgamegeek.com/boardgame/{item['bgg_id']}' target='_blank'>BGG ↗</a> · "
        f"<a href='{escape(item['source_url'] or '')}' target='_blank' rel='noopener noreferrer'>Source link ↗</a></div>",
        unsafe_allow_html=True,
    )
    if item["submitter_note"]:
        st.text(f"Note from the user: {item['submitter_note']}")  # plain text: written by a stranger

    documents = guru_library.get_game_documents(url, item["bgg_id"])
    if documents:
        st.caption("Already in the library for this game: " + ", ".join(escape(d["title"]) for d in documents))

    replacement = None
    if has_file:
        st.download_button("📄 Open the PDF", data=lambda: guru_submissions.get_pending_pdf(url, key),
                           file_name=item["file_name"], mime="application/pdf",
                           key=f"admin_pending_pdf_{key}", on_click="ignore")
    else:
        replacement = st.file_uploader("Download the PDF from the source link and add it here",
                                       type=["pdf"], key=f"admin_pending_file_{key}")

    game = {"bgg_id": item["bgg_id"], "title": item["game"]}
    query = st.text_input("Wrong game? Search for the right one", key=f"admin_pending_game_{key}",
                          placeholder="Leave empty to keep the game above")
    if query.strip():
        games = {g["bgg_id"]: g for g in guru_library.search_bgg_games(url, query)}
        if not games:
            st.warning("No BGG game matches that name. Try another spelling.")
            return
        game = games[st.selectbox("Correct game", list(games), key=f"admin_pending_new_game_{key}",
                                  format_func=lambda i: guru_library.game_label(games[i]))]

    with st.form(f"admin_review_{key}"):
        types = list(guru_library.DOC_TYPES)
        doc_type = st.radio("Document type", types, index=types.index(item["doc_type"]),
                            format_func=guru_library.DOC_TYPES.get, horizontal=True, width="stretch")
        col_title, col_edition = st.columns(2)
        title = col_title.text_input("Title (shown in citations)", placeholder="Empty = the type, e.g. FAQ")
        edition = col_edition.text_input("Edition or version", value=item["edition"] or "")
        source_url = st.text_input("Source link", value=item["source_url"] or "", help=SOURCE_HELP)
        is_current = st.checkbox("Current version (untick for an older edition you want to keep)", value=True)
        col_approve, col_reject = st.columns(2)
        approved = col_approve.form_submit_button("✅ Approve")
        rejected = col_reject.form_submit_button("🚫 Reject")
        st.caption("Both delete the stored PDF. A rejected file can't be suggested again, but you can still add it.")

    if rejected:
        done = guru_submissions.reject(url, key)
        st.session_state.admin_flash = (f"🚫 Rejected the suggestion for {item['game']}." if done
                                        else "This submission was already reviewed.")
        st.rerun()
    if approved and _valid_link(source_url.strip()):
        _approve(url, item, game, replacement, title=title.strip() or DEFAULT_TITLES[doc_type], doc_type=doc_type,
                 edition=edition.strip(), source_url=source_url.strip(), is_current=is_current)


def _approve(url, item, game, replacement, **details):
    if item["file_size"] is None and replacement is None:
        st.error("Add the PDF first: it wasn't stored with the suggestion.")
        return
    with st.status(f"Adding '{details['title']}' for {game['title']}...", expanded=True) as status:
        try:
            result = guru_submissions.approve(
                url, item["id"], lambda texts: guru_cache.embed_chunks(tuple(texts)), bgg_id=game["bgg_id"],
                data=replacement.getvalue() if replacement else None, progress=status.write, **details,
            )
        except guru_library.DocumentRejected as e:
            status.update(label="Not added", state="error")
            st.error(str(e))
            return
    guru_cache.clear_library_caches()
    st.session_state.admin_flash = (f"✅ Added '{details['title']}' for {game['title']}: "
                                    f"{result['pages']} pages, {result['chunks']} chunks.")
    st.rerun()


# ---------- Removal requests ----------

def _removals(url):
    requests = guru_removals.list_requests(url)
    if not requests:
        st.info("There are no removal requests.")
        return
    st.caption("Delete the documents if the request is right, answer by email, then mark it as handled.")
    for r in requests:
        with st.container(border=True):
            st.markdown(f"<div class='admin-game'>{escape(r['game'])} ({r['year_published'] or '?'})</div>"
                        f"<div class='admin-doc'>{r['created_at']:%d %b %Y} · "
                        f"{r['num_documents']} document(s) in the library</div>", unsafe_allow_html=True)
            st.text(r["reason"])  # plain text: written by a stranger
            st.text(f"Email: {r['contact_email']}")
            col_open, col_done = st.columns(2)
            col_open.button("✏️ Open its documents", key=f"admin_removal_open_{r['id']}",
                            on_click=_open_game_documents, args=(r["bgg_id"],), disabled=not r["num_documents"])
            col_done.button("✅ Mark as handled", key=f"admin_removal_done_{r['id']}",
                            on_click=guru_removals.close_request, args=(url, r["id"]))


# ---------- Activity ----------

PERIODS = {"7 days": 7, "30 days": 30, "90 days": 90, "All time": None}
OUTCOMES = {"answered": "✅ answered", "not_found": "🔍 not in the rulebook", "error": "❌ error",
            None: "⏳ not finished"}
OWNER_TIMEZONE = ZoneInfo("Europe/Athens")
QUESTIONS_PER_PAGE = 25


def _table(headers, rows):
    """An HTML table; every value is escaped, because visitors wrote some of them."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    st.html(f"<table class='act-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")


def _reset_question_count():
    st.session_state.admin_questions_shown = QUESTIONS_PER_PAGE


def _show_more_questions():
    st.session_state.admin_questions_shown += QUESTIONS_PER_PAGE


def _remember_totals():
    """Before a refresh: keep what the page showed, to say what is new."""
    st.session_state.admin_activity_before = st.session_state.get("admin_activity_seen")


def _whats_new(period, totals):
    """'1 new visit, 2 new questions', right after a refresh; otherwise empty."""
    before = st.session_state.pop("admin_activity_before", None)
    st.session_state.admin_activity_seen = (period, totals)
    if not before or before[0] != period:
        return ""
    new = [(totals[k] - before[1][k], word) for k, word in (("visits", "visit"), ("questions", "question"))]
    parts = [f"{n} new {word}{'s' if n > 1 else ''}" for n, word in new if n > 0]
    return " · " + (f"**{', '.join(parts)}**" if parts else "nothing new") + " since the last update"


def _activity(url):
    st.session_state.setdefault("admin_questions_shown", QUESTIONS_PER_PAGE)
    period = st.radio("Period", list(PERIODS), index=1, horizontal=True, width="stretch", label_visibility="collapsed",
                      key="admin_activity_period", on_change=_reset_question_count)
    col_updated, col_refresh = st.columns([4, 1], vertical_alignment="center")
    col_refresh.button("🔄 Refresh", key="admin_activity_refresh", on_click=_remember_totals)
    days = PERIODS[period]
    data = guru_activity.summary(url, days)
    totals = data["totals"]
    col_updated.caption(f"Updated at {datetime.now(OWNER_TIMEZONE):%H:%M:%S}{_whats_new(period, totals)}")
    if not totals["questions"] and not data["games"] and not data["searches"] and not totals["visits"]:
        st.info("Nothing recorded in this period yet.")
        return

    boxes = [("visits", "Visits"), ("questions", "Questions"), ("games", "Library games used"),
             ("not_found", "Not in the rulebook"), ("errors", "Errors"), ("spoken", "Asked by voice"),
             ("own_pdf", "About own PDFs")]
    st.html("<div class='act-totals'>" + "".join(f"<div><b>{totals[k]}</b>{label}</div>" for k, label in boxes)
            + "</div>")
    st.caption("A visit is one browser session in which someone opened a game or asked something. "
               "Your own use isn't counted if you open the app with the link at the top of this page.")

    if data["games"]:
        st.markdown("**🎲 Games**")
        _table(["Game", "Opened", "Questions", "Not in the rulebook"],
               [(g["game"], g["opened"], g["questions"], g["not_found"]) for g in data["games"]])
    if data["models"]:
        st.markdown("**🤖 Models**")
        _table(["Provider", "Chosen", "Answered", "As a backup", "Average time"],
               [(m["provider"], m["chosen"], m["answered"], m["backup"],
                 f"{m['seconds']:.1f} s" if m["seconds"] is not None else "–") for m in data["models"]])
    if data["searches"]:
        st.markdown("**🔎 Searches with no game found**")
        _table(["Search", "Visits", "Last time"],
               [(s["search"], s["visits"], f"{s['last'].astimezone(OWNER_TIMEZONE):%d %b %Y}")
                for s in data["searches"]])

    shown = st.session_state.admin_questions_shown
    questions = guru_activity.recent_questions(url, days, shown)
    if questions:
        st.markdown("**💬 Recent questions**")
    for q in questions:
        _question_box(url, q)
    if totals["questions"] > shown:
        st.button("Show more", key="admin_more_questions", on_click=_show_more_questions)


def _question_box(url, q):
    own_pdf = q["source"] == "own_pdf"
    model = q["model"] or q["chosen_provider"] or "?"
    if q["answered_by"] and q["answered_by"] != q["chosen_provider"]:
        model += f" (backup for {q['chosen_provider']})"
    details = [f"{q['created_at'].astimezone(OWNER_TIMEZONE):%d %b %Y %H:%M}", model]
    if q["seconds"] is not None:
        details.append(f"{q['seconds']:.1f} s")
    details.append(OUTCOMES[q["outcome"]])
    if q["spoken"]:
        details.append("🎤 voice")
    details.append(f"visit {str(q['visit_id'])[:4]}")
    with st.container(border=True, key=f"admin_game_q_{q['id']}"):
        col_text, col_delete = st.columns([6, 1], vertical_alignment="center")
        with col_text:
            st.markdown(f"<div class='admin-game' style='cursor:auto'>{escape('Own PDF' if own_pdf else q['game'] or '?')}"
                        f"</div><div class='admin-doc' style='cursor:auto'><small>{escape(' · '.join(details))}</small></div>",
                        unsafe_allow_html=True)
            if q["typed"]:
                st.text(q["typed"])  # plain text: written by a stranger
            else:
                st.caption("The question isn't saved for own PDFs." if own_pdf else "Text deleted.")
        if q["typed"]:
            col_delete.button("Delete", key=f"admin_erase_{q['id']}", on_click=guru_activity.erase_question,
                              args=(url, q["id"]), help="Deletes this text for good. The question still counts.")


def _open_game_documents(bgg_id):
    st.session_state.admin_view = VIEW_LIBRARY
    st.session_state.admin_edit_game = bgg_id


# ---------- Edit page ----------

def _open_edit(bgg_id):
    st.session_state.admin_edit_game = bgg_id


def _close_edit():
    st.session_state.pop("admin_edit_game", None)


def _edit_page(url, bgg_id):
    """Full page for editing or deleting the documents of one game."""
    docs = [d for d in guru_library.list_documents(url) if d["bgg_id"] == bgg_id]
    if not docs:  # its last document was deleted
        _close_edit()
        st.rerun()

    st.button("← Back to the library", key="admin_edit_back", on_click=_close_edit)
    game = docs[0]
    col_image, col_name = st.columns([1, 9], vertical_alignment="center")
    with col_image:
        if game["thumbnail"]:
            st.image(game["thumbnail"], width=48)
    col_name.markdown(
        f"<div class='admin-game'>✏️ {escape(game['game'])} ({game['year_published'] or '?'})</div>"
        f"<div class='admin-doc'><a href='https://boardgamegeek.com/boardgame/{bgg_id}' target='_blank'>BGG ↗</a>"
        f" · {len(docs)} document(s)</div>",
        unsafe_allow_html=True,
    )

    if len(docs) == 1:
        doc = docs[0]
    else:
        labels = {d["id"]: f"{d['title']} ({guru_library.DOC_TYPES[d['doc_type']]})" for d in docs}
        doc_id = st.radio("Document to edit", list(labels), format_func=labels.get, horizontal=True, width="stretch",
                          key=f"admin_pick_doc_{bgg_id}")
        doc = next(d for d in docs if d["id"] == doc_id)

    st.caption(f"{doc['num_pages']} pages · {doc['num_chunks']} chunks · {doc['status']}"
               + (f" · [{_link_kind(doc)} ↗]({doc['source_url']})" if doc["source_url"]
                  else " · ⚠️ no source link"))

    with st.form(f"admin_edit_{doc['id']}"):
        types = list(guru_library.DOC_TYPES)
        doc_type = st.radio("Document type", types, index=types.index(doc["doc_type"]),
                            format_func=guru_library.DOC_TYPES.get, horizontal=True, width="stretch")
        col_title, col_edition = st.columns(2)
        title = col_title.text_input("Title (shown in citations)", value=doc["title"])
        edition = col_edition.text_input("Edition or version", value=doc["edition"] or "")
        source_url = st.text_input("Source link (empty only if no public copy exists)",
                                   value=doc["source_url"] or "", help=SOURCE_HELP)
        is_current = st.checkbox("Current version (untick for an older edition you want to keep)",
                                 value=doc["is_current"])
        if st.form_submit_button("💾 Save changes"):
            if not title.strip():
                st.error("The title can't be empty.")
            elif _valid_link(source_url.strip()):
                guru_library.update_document(
                    url, doc["id"], title=title.strip(), doc_type=doc_type,
                    edition=edition.strip(), source_url=source_url.strip(), is_current=is_current,
                )
                guru_cache.clear_library_caches()
                st.session_state.admin_flash = f"✅ Saved '{title.strip()}' for {game['game']}."
                _close_edit()
                st.rerun()

    with st.container(border=True):
        st.markdown("**Delete this document**")
        st.caption("Removes its text and chunks from the library. This can't be undone.")
        confirm = st.checkbox(f"Yes, delete '{doc['title']}'", key=f"admin_confirm_delete_{doc['id']}")
        if st.button("🗑️ Delete", key=f"admin_delete_{doc['id']}", disabled=not confirm):
            guru_library.delete_document(url, doc["id"])
            guru_cache.clear_library_caches()
            st.session_state.admin_flash = f"🗑️ Deleted '{doc['title']}' from {game['game']}."
            _close_edit()
            st.rerun()
