"""PDF text extraction and page-aware chunking.

Shared by the app (uploads chatted with in memory) and by the library tools, so a
rulebook is split the same way wherever it is processed.
"""

import re
import unicodedata
from bisect import bisect_right
from io import BytesIO

from pypdf import PdfReader
from pypdf._codecs.adobe_glyphs import adobe_glyphs  # {"/one": "1", "/parenleft": "(", ...}

CHUNK_SIZE = 1200   # characters
CHUNK_OVERLAP = 200
MIN_CHARS_PER_PAGE = 20  # below this on average, the PDF is treated as scanned images
# Very common English words: an English rulebook is full of them.
ENGLISH_WORDS = {"the", "and", "of", "to", "a", "in", "you", "is", "your", "each", "player", "card", "turn"}

# When pypdf doesn't know a font's character it writes the character's internal name instead,
# such as /uni00A0 (a space), /u0065 (e), /f_i (fi) or /three.pnum (3). The text that follows
# has no separator ("/f_irst", "/uni00A0Enemy"), so each part matches only what names can hold.
_STYLE = r"\.(?:alt\d?|sc|smcp|c2sc|case|cap|tab|uc|lf|tf|swsh(?:\.\d)?|norm|end|[a-z]num|lprp|short|ss\d\d|\d{3})"
_GLYPH_CODE = re.compile(
    r"/(?:"
    # More than one character only for joined letters: /uni00A02023 is a space and then "2023".
    rf"(?:uni|u)(?P<hex>(?:00[67][0-9A-F]){{2,}}|[0-9A-F]{{4}})(?:{_STYLE})?"
    # Some fonts also leave a gap of two spaces inside the word: "/f_i  gure", "A/f_t  er".
    rf"|(?P<joined>f_short|[A-Za-z](?:_[A-Za-z])+)(?:{_STYLE})?(?: {{2}}(?=[a-z]))?"
    rf"|(?P<name>[A-Za-z]+){_STYLE}"
    r")"
)
# Letters stored as one joined character (the "ff" of "effect"): the search model can't read them.
# Some fonts add a space per joined letter inside the word, so "ffi" is followed by three of them.
_JOINED_LETTERS = re.compile("[\ufb00-\ufb02\ufb05\ufb06](?: {2}(?=[a-z]))?|[\ufb03\ufb04](?: {3}(?=[a-z]))?")


def _glyph_text(match):
    if match["joined"]:
        return match["joined"].replace("_short", "").replace("_", "")
    if match["name"]:
        return adobe_glyphs.get("/" + match["name"], match[0])  # unknown name: leave the text alone
    digits = match["hex"]
    chars = [chr(int(digits[i:i + 4], 16)) for i in range(0, len(digits), 4)]
    # Every kind of space becomes a plain one. Control, private-use and half characters have no
    # readable form, and Postgres can't store some of them.
    return "".join(
        " " if unicodedata.category(c) == "Zs" else "" if unicodedata.category(c)[0] == "C" else c
        for c in chars
    )


def clean_text(text):
    """Repair what pypdf gets wrong: leftover character names and joined letters."""
    if "/" in text:
        text = _GLYPH_CODE.sub(_glyph_text, text)
    return _JOINED_LETTERS.sub(lambda m: unicodedata.normalize("NFKC", m[0].rstrip(" ")), text)


def extract_pages(pdf_bytes):
    """Return the text of each page, in order (index 0 = page 1).

    NUL characters, which some PDFs contain, are removed: Postgres text can't store them.
    Leftover character names and joined letters are turned into normal letters.
    """
    reader = PdfReader(BytesIO(pdf_bytes))
    return [clean_text((page.extract_text() or "").replace("\x00", "")) for page in reader.pages]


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
