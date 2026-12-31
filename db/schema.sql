-- BoardGame Guru database schema (Neon Postgres).
-- Safe to run more than once: every statement only creates what is missing.
-- Apply with: python scripts/setup_db.py

create extension if not exists vector;   -- embeddings (pgvector)
create extension if not exists pg_trgm;  -- fuzzy search on game names


-- Slim copy of the BGG game list, loaded from BoardGame Scout's database
-- by scripts/load_bgg_games.py. Gives every rulebook its official BGG name and image.
create table if not exists bgg_games (
    bgg_id          integer primary key,
    title           text not null,
    year_published  integer,
    is_expansion    boolean not null default false,
    thumbnail       text,
    image           text,
    bgg_rank        integer,
    num_voters      integer,          -- used to list popular games first in search
    updated_at      timestamptz not null default now()
);
create index if not exists bgg_games_title_trgm
    on bgg_games using gin (title gin_trgm_ops);


-- One row per document: a rulebook, FAQ, errata, player aid...
-- A game can have several. Only 'approved' documents appear in the library.
create table if not exists documents (
    id              bigint generated always as identity primary key,
    bgg_id          integer not null references bgg_games (bgg_id),
    title           text not null,
    doc_type        text not null default 'rulebook'
                    check (doc_type in ('rulebook', 'faq', 'errata', 'reference', 'expansion', 'other')),
    language        text not null default 'en',
    edition         text,
    is_current      boolean not null default true,   -- false for older editions that are kept
    source_url      text,                            -- official download page (BGG or publisher)
    sha256          text unique,                     -- spots the same PDF submitted twice
    num_pages       integer,
    status          text not null default 'pending'
                    check (status in ('pending', 'approved', 'rejected')),
    submitter_note  text,
    submitted_at    timestamptz not null default now(),
    reviewed_at     timestamptz,
    embedding_model text
);
create index if not exists documents_bgg_id on documents (bgg_id);
create index if not exists documents_status on documents (status);


-- The PDF of a submission waiting for review. Deleted once it is approved or
-- rejected: approved documents keep only their text, chunks and source_url.
create table if not exists pending_files (
    document_id     bigint primary key references documents (id) on delete cascade,
    file_name       text not null,
    pdf             bytea not null
);


-- Extracted text of each PDF page, kept so documents can be re-chunked or
-- re-embedded later without the PDF.
create table if not exists document_pages (
    document_id     bigint not null references documents (id) on delete cascade,
    page_number     integer not null,                -- 1-based PDF page
    text            text not null,
    primary key (document_id, page_number)
);


-- Retrieval chunks with their embeddings (all-MiniLM-L6-v2, 384 dimensions, normalised).
create table if not exists chunks (
    id              bigint generated always as identity primary key,
    document_id     bigint not null references documents (id) on delete cascade,
    chunk_index     integer not null,
    page_start      integer not null,
    page_end        integer not null,
    text            text not null,
    embedding       vector(384) not null,
    unique (document_id, chunk_index)
);


-- Daily LLM usage per provider. Dates follow each provider's own reset:
-- UTC for Groq, US Pacific time for Gemini.
create table if not exists daily_usage (
    usage_date      date not null,
    provider        text not null,
    tokens          bigint not null default 0,
    requests        integer not null default 0,
    primary key (usage_date, provider)
);


-- Requests from publishers or authors to take a game's rulebook out of the library.
-- Deleted once handled, together with the contact address.
create table if not exists removal_requests (
    id              bigint generated always as identity primary key,
    bgg_id          integer not null references bgg_games (bgg_id),
    reason          text not null,
    contact_email   text not null,
    created_at      timestamptz not null default now()
);


-- What visitors do, for the Activity view of the admin page. Kept without a time limit.
-- visit_id is a random number per browser session: no name, email or IP address is stored.
create table if not exists activity (
    id              uuid primary key,
    created_at      timestamptz not null default now(),
    visit_id        uuid not null,
    kind            text not null check (kind in ('open', 'question', 'no_match')),
    source          text check (source in ('library', 'own_pdf')),
    bgg_id          integer,                 -- library games only
    typed           text,                    -- the question or the search; never for a visitor's own PDF
    spoken          boolean not null default false,
    chosen_provider text,
    answered_by     text,                    -- differs from chosen_provider when a backup answered
    model           text,
    seconds         real,
    outcome         text check (outcome in ('answered', 'not_found', 'error'))  -- null: never finished
);
create index if not exists activity_created_at_idx on activity (created_at);
