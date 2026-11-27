
"""PDF extraction, cleaning and chunking with page metadata."""

from __future__ import annotations

import re
import fitz

MIN_TEXT_CHARS = 50
SHORT_DOC_CHARS = 1500

_LIGATURES = {
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb00": "ff",
    "\ufb03": "ffi",
    "\ufb04": "ffl"
}


class PDFError(Exception):
    """User-facing PDF problem."""


def clean_text(text: str) -> str:
    """Clean PDF text while preserving paragraph and line boundaries."""

    if not text:
        return ""

    for old, new in _LIGATURES.items():
        text = text.replace(old, new)

    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    cleaned_lines = []

    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()

        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        if re.fullmatch(r"(?i)(page\s*)?\d{1,4}", line):
            continue

        if re.search(
            r"google hereby grants permission|"
            r"permission to reproduce|"
            r"reproduce the tables and figures in this paper|"
            r"solely for use in journalistic or scholarly works",
            line,
            re.I
        ):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_pages(data: bytes) -> list[dict]:
    """Extract text from every PDF page."""

    if not data:
        raise PDFError("The uploaded file is empty (0 bytes).")

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        raise PDFError(
            "The file could not be opened. "
            "It is corrupted or not a valid PDF."
        )

    with doc:
        if doc.needs_pass:
            raise PDFError(
                "The PDF is password-protected. "
                "Please upload an unlocked copy."
            )

        if doc.page_count == 0:
            raise PDFError("The PDF has no pages.")

        pages = []
        failed = 0

        for i in range(doc.page_count):
            try:
                raw = doc.load_page(i).get_text("text")
                cleaned = clean_text(raw)
            except Exception:
                cleaned = ""
                failed += 1

            pages.append({
                "page": i + 1,
                "text": cleaned
            })

    if failed == len(pages):
        raise PDFError(
            "Every page failed to read. "
            "The PDF is probably corrupted."
        )

    total_chars = sum(len(p["text"]) for p in pages)

    if total_chars < MIN_TEXT_CHARS:
        raise PDFError(
            "No extractable text found. "
            "This looks like a scanned/image-only PDF. "
            "OCR is not currently supported."
        )

    return pages


def full_text(pages: list[dict]) -> str:
    """Combine extracted pages while preserving page boundaries."""

    return "\n\n".join(
        p["text"] for p in pages if p["text"]
    )


def _chunk_spans(
    text: str,
    chunk_size: int,
    overlap: int
) -> list[tuple[int, int]]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size"
        )

    spans = []
    pos = 0
    n = len(text)

    while pos < n:
        if pos > 0 and text[pos - 1] != " ":
            nxt = text.find(
                " ",
                pos,
                min(pos + chunk_size, n)
            )
            if nxt != -1:
                pos = nxt + 1

        end = min(pos + chunk_size, n)

        if end < n:
            window = pos + int(chunk_size * 0.7)

            cut = max(
                text.rfind(". ", window, end),
                text.rfind("? ", window, end),
                text.rfind("! ", window, end)
            )

            if cut != -1:
                end = cut + 1
            else:
                space = text.rfind(" ", window, end)
                if space != -1:
                    end = space

        if text[pos:end].strip():
            spans.append((pos, end))

        if end >= n:
            break

        pos = max(end - overlap, pos + 1)

    return spans


def split_text(
    text: str,
    chunk_size: int,
    overlap: int = 0
) -> list[str]:
    """Split plain text into chunks."""

    return [
        text[a:b].strip()
        for a, b in _chunk_spans(text, chunk_size, overlap)
    ]


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1000,
    overlap: int = 150
) -> list[dict]:
    """Chunk the document while retaining page information."""

    full = ""
    ranges = []

    for page in pages:
        if not page["text"]:
            continue

        start = len(full)
        full += page["text"] + " "
        ranges.append((start, len(full), page["page"]))

    chunks = []

    for a, b in _chunk_spans(full, chunk_size, overlap):
        covered = [
            pg for start, end, pg in ranges
            if start < b and end > a
        ]

        if not covered:
            continue

        chunks.append({
            "id": len(chunks),
            "text": full[a:b].strip(),
            "page_start": min(covered),
            "page_end": max(covered)
        })

    return chunks


def page_label(chunk: dict) -> str:
    start = chunk["page_start"]
    end = chunk["page_end"]

    return (
        f"Page {start}"
        if start == end
        else f"Pages {start}-{end}"
    )
