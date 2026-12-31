"""What visitors do in the app, for the owner's Activity view. No Streamlit here.

Stores no names, emails or IP addresses: a visit is only a random number.
Writing happens in the background, so visitors never wait for it, and a failure is only printed.
"""

import threading
import uuid

import guru_library
from guru_db import connect

MAX_QUESTION_CHARS = 4000
MAX_SEARCH_CHARS = 100
MAX_SEARCHES_PER_VISIT = 30  # searches without a result; counted by the app in the browser session

_COLUMNS = ("id", "visit_id", "kind", "source", "bgg_id", "typed", "spoken",
            "chosen_provider", "answered_by", "model", "seconds", "outcome")
_INSERT = (f"insert into activity ({', '.join(_COLUMNS)}) "
           f"values ({', '.join(f'%({c})s' for c in _COLUMNS)}) on conflict (id) ")
# A question is saved when asked and completed when answered. The two writes may arrive in either order.
_KEEP = _INSERT + "do nothing"
_COMPLETE = _INSERT + ("do update set answered_by = excluded.answered_by, model = excluded.model, "
                       "seconds = excluded.seconds, outcome = excluded.outcome")


def new_id():
    return str(uuid.uuid4())


def _clean(text, limit):
    return (text or "").replace("\x00", "").strip()[:limit] or None


def save(url, **event):
    """Save one event now. Give a question the same id twice to complete it."""
    row = {**dict.fromkeys(_COLUMNS), "spoken": False, **event}
    row["id"] = row["id"] or new_id()
    row["typed"] = _clean(row["typed"], MAX_SEARCH_CHARS if row["kind"] == "no_match" else MAX_QUESTION_CHARS)
    if row["source"] == "own_pdf":  # a visitor's own file: only that it was used
        row["typed"] = row["bgg_id"] = None
    with connect(url) as conn:
        conn.execute(_COMPLETE if row["outcome"] else _KEEP, row)


def record(url, **event):
    """Save one event in the background."""
    def work():
        try:
            save(url, **event)
        except Exception as e:
            print(f"Could not record activity: {type(e).__name__}")

    threading.Thread(target=work, daemon=True).start()


def question_outcome(answer, is_error):
    """'error', 'not_found' or 'answered', from the answer's text."""
    if is_error or "❌ Network error" in answer:
        return "error"
    # The prompt asks for this sentence. Later in a longer answer it covers only part of the question.
    if "not found in the rulebook" in answer[:150].lower():
        return "not_found"
    return "answered"


# ---------- For the admin page ----------

def summary(url, days=None):
    """Totals and rankings for the last days, or for all time."""
    since = "created_at >= now() - make_interval(days => %(days)s)" if days else "true"
    args = {"days": days}
    with connect(url) as conn:
        def rows(sql):
            return guru_library.rows_as_dicts(conn.execute(sql.replace("{since}", since), args))

        totals = rows("""
            select count(distinct visit_id) filter (where kind <> 'no_match') as visits,
                   count(*) filter (where kind = 'question') as questions,
                   count(distinct bgg_id) as games,
                   count(*) filter (where kind = 'question' and spoken) as spoken,
                   count(*) filter (where kind = 'question' and source = 'own_pdf') as own_pdf,
                   count(*) filter (where outcome = 'not_found') as not_found,
                   count(*) filter (where outcome = 'error') as errors
            from activity where {since}""")[0]
        games = rows("""
            select a.bgg_id, coalesce(g.title, 'BGG #' || a.bgg_id) as game,
                   count(*) filter (where a.kind = 'open') as opened,
                   count(*) filter (where a.kind = 'question') as questions,
                   count(*) filter (where a.outcome = 'not_found') as not_found
            from activity a left join bgg_games g on g.bgg_id = a.bgg_id
            where a.bgg_id is not null and {since}
            group by a.bgg_id, g.title order by questions desc, opened desc, game limit 20""")
        models = rows("""
            select provider, sum(chosen)::int as chosen, sum(answered)::int as answered,
                   sum(backup)::int as backup, avg(seconds) as seconds
            from (
                select chosen_provider as provider, 1 as chosen, 0 as answered, 0 as backup, null::real as seconds
                from activity where kind = 'question' and {since}
                union all
                select answered_by, 0, 1, (answered_by <> chosen_provider)::int, seconds
                from activity where kind = 'question' and answered_by is not null and {since}
            ) t where provider is not null group by provider order by answered desc, chosen desc, provider""")
        searches = rows("""
            select lower(typed) as search, count(distinct visit_id) as visits, max(created_at) as last
            from activity where kind = 'no_match' and typed is not null and {since}
            group by lower(typed) order by visits desc, last desc limit 30""")
    return {"totals": totals, "games": games, "models": models, "searches": searches}


def recent_questions(url, days=None, limit=25):
    """The newest questions first."""
    since = "a.created_at >= now() - make_interval(days => %(days)s)" if days else "true"
    with connect(url) as conn:
        return guru_library.rows_as_dicts(conn.execute(
            f"""
            select a.id, a.created_at, a.visit_id, a.source, a.typed, a.spoken, a.chosen_provider,
                   a.answered_by, a.model, a.seconds, a.outcome, coalesce(g.title, 'BGG #' || a.bgg_id) as game
            from activity a left join bgg_games g on g.bgg_id = a.bgg_id
            where a.kind = 'question' and {since}
            order by a.created_at desc, a.id limit %(limit)s
            """, {"days": days, "limit": limit}))


def erase_question(url, question_id):
    """Delete the text of one question; it still counts in the totals."""
    with connect(url) as conn:
        conn.execute("update activity set typed = null where id = %s and kind = 'question'", (question_id,))
