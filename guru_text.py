"""PDF text extraction and page-aware chunking.

Shared by the app (uploads chatted with in memory) and by the library tools, so a
rulebook is split the same way wherever it is processed.
"""

import re
from bisect import bisect_right
from io import BytesIO

from pypdf import PdfReader

CHUNK_SIZE = 1200   # characters
CHUNK_OVERLAP = 200
MIN_CHARS_PER_PAGE = 20  # below this on average, the PDF is treated as scanned images
# Very common English words: an English rulebook is full of them.
ENGLISH_WORDS = {"the", "and", "of", "to", "a", "in", "you", "is", "your", "each", "player", "card", "turn"}


def extract_pages(pdf_bytes):
    """Return the text of each page, in order (index 0 = page 1).

    NUL characters, which some PDFs contain, are removed: Postgres text can't store them.
    """
    reader = PdfReader(BytesIO(pdf_bytes))
    return [(page.extract_text() or "").replace("\x00", "") for page in reader.pages]


def is_scanned(pages):
    """True if the PDF has (almost) no extractable text, as with scanned page images."""
    total = sum(len(p.strip()) for p in pages)
    return total < MIN_CHARS_PER_PAGE * max(len(pages), 1)


def looks_english(pages):
    """True if most of the text is English (all pages count, so a translated or blank front part can't fool it)."""
    words = re.findall(r"[a-z]+", " ".join(pages).lower())
    return not words or sum(w in ENGLISH_WORDS for w in words) / len(words) >= 0.08


def chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split the pages into overlapping chunks that remember which pages they cover.

    Returns a list of dicts: {"text", "page_start", "page_end"} with 1-based page numbers.
    Chunks may cross page boundaries; a chunk's end is moved back to the nearest
    whitespace so words are not cut in half.
    """
    text = ""
    page_offsets = []  # character offset where each page starts in `text`
    for page_text in pages:
        page_offsets.append(len(text))
        text += page_text + "\n"

    def page_at(offset):
        return bisect_right(page_offsets, offset)  # 1-based page number

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + chunk_size - 100, end)
            newline = text.rfind("\n", start + chunk_size - 100, end)
            cut = max(space, newline)
            if cut > start:
                end = cut
        piece = text[start:end]
        if piece.strip():
            chunks.append({
                "text": piece,
                "page_start": page_at(start),
                "page_end": page_at(max(end - 1, start)),
            })
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def page_label(chunk):
    if chunk["page_start"] == chunk["page_end"]:
        return f"p. {chunk['page_start']}"
    return f"pp. {chunk['page_start']}-{chunk['page_end']}"
