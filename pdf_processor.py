"""PDF extraction, layout-aware cleaning, and chunking utilities."""

from __future__ import annotations

import re
try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

MIN_TEXT_CHARS = 50
MIN_ALNUM_CHARS = 30
SHORT_DOC_CHARS = 1500

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}

_PROTECTED_HEADER_WORDS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "methodology",
    "methods",
    "experiments",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "references",
    "acknowledgments",
    "acknowledgements",
    "appendix",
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
    text = text.replace("\xad", "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    cleaned_lines = []

    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()

        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        if re.fullmatch(r"(?i)(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?", line):
            continue

        if re.search(
            r"google hereby grants permission|"
            r"permission to reproduce|"
            r"reproduce the tables and figures in this paper|"
            r"solely for use in journalistic or scholarly works",
            line,
            re.I,
        ):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def _block_to_text(block: dict) -> str:
    """Reconstruct text from a PyMuPDF dict text block, preserving line breaks."""

    lines_out = []
    for line in block.get("lines", []):
        spans = line.get("spans", [])
        parts = [span.get("text", "") for span in spans]
        line_text = "".join(parts).strip()
        if line_text:
            lines_out.append(line_text)
    return "\n".join(lines_out)


def _block_line_height(block: dict) -> float:
    """Estimate line height of a PyMuPDF text block."""

    lines = block.get("lines", [])
    if not lines:
        return max(10.0, float(block["y1"] - block["y0"]))
    heights = []
    for ln in lines:
        bbox = ln.get("bbox")
        if bbox and len(bbox) == 4:
            heights.append(max(6.0, float(bbox[3] - bbox[1])))
    if heights:
        return sum(heights) / len(heights)
    return max(10.0, (block["y1"] - block["y0"]) / max(1, len(lines)))


def _is_standalone_line(text: str) -> bool:
    """Return True for short headings, keyword labels, or list items."""

    stripped = text.strip()
    if not stripped or "\n" in stripped:
        return False
    words = stripped.split()
    if len(words) <= 10 and not stripped.endswith((".", "!", "?", ";", ",")):
        return True
    if re.match(r"^(?:keywords?|index terms|ccs concepts|abstract)\b", stripped, re.I):
        return True
    if re.match(r"^(?:\d+(?:\.\d+)*|[IVX]+)\.\s+[A-Z]", stripped) and len(words) <= 12:
        return True
    return False


def _merge_ordered_blocks(blocks: list[dict]) -> str:
    """Join ordered blocks while merging wrapped lines of the same paragraph."""

    if not blocks:
        return ""

    merged: list[str] = [blocks[0]["text"]]
    prev = blocks[0]

    for curr in blocks[1:]:
        y_gap = curr["y0"] - prev["y1"]
        same_role = curr.get("role") == prev.get("role")
        line_h = min(prev.get("line_height", 12.0), curr.get("line_height", 12.0))
        tight_vertical = -3.0 <= y_gap <= max(4.0, line_h * 0.48)
        prev_incomplete = not prev["text"].rstrip().endswith((".", "!", "?", ":"))
        neither_heading = (
            not _is_standalone_line(prev["text"])
            and not _is_standalone_line(curr["text"])
        )

        if same_role and tight_vertical and neither_heading and prev_incomplete:
            prev_text = merged[-1].rstrip()
            curr_text = curr["text"].lstrip()
            if prev_text.endswith("-") and curr_text and curr_text[0].islower():
                merged[-1] = prev_text[:-1] + curr_text
            else:
                merged[-1] = prev_text + " " + curr_text
        else:
            merged.append(curr["text"])

        prev = curr

    return "\n\n".join(merged)


def _extract_ordered_page_data(page: fitz.Page) -> tuple[str, list[str], list[str]]:
    """Extract page text in reading order plus top/bottom margin candidate lines."""

    page_dict = page.get_text("dict", sort=False)
    page_width = float(page.rect.width or 612.0)
    page_height = float(page.rect.height or 792.0)
    mid_x = page_width / 2.0
    gutter = page_width * 0.04
    top_margin_y = page_height * 0.11
    bottom_margin_y = page_height * 0.89

    blocks = []
    top_candidates = []
    bottom_candidates = []

    for blk in page_dict.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        bbox = blk.get("bbox", (0.0, 0.0, 0.0, 0.0))
        x0, y0, x1, y1 = (float(v) for v in bbox)
        text = _block_to_text(blk)
        if not text.strip():
            continue
        blk_info = {
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "width": max(0.0, x1 - x0),
            "line_height": _block_line_height(blk),
            "text": text,
        }
        blocks.append(blk_info)

        if y1 <= top_margin_y:
            top_candidates.extend(
                ln.strip() for ln in text.splitlines() if ln.strip()
            )
        elif y0 >= bottom_margin_y:
            bottom_candidates.extend(
                ln.strip() for ln in text.splitlines() if ln.strip()
            )

    if not blocks:
        return "", [], []

    left_blocks = []
    right_blocks = []

    for blk in blocks:
        spans_center = (
            blk["x0"] < (mid_x - gutter)
            and blk["x1"] > (mid_x + gutter)
            and blk["width"] > page_width * 0.48
        )
        if spans_center:
            blk["role"] = "full"
        elif blk["x1"] <= (mid_x + gutter) or ((blk["x0"] + blk["x1"]) / 2.0) < mid_x:
            blk["role"] = "left"
            left_blocks.append(blk)
        else:
            blk["role"] = "right"
            right_blocks.append(blk)

    is_two_column = _detect_two_column_layout(left_blocks, right_blocks)

    if not is_two_column:
        ordered = sorted(blocks, key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)))
        return _merge_ordered_blocks(ordered), top_candidates, bottom_candidates

    ordered = _order_two_column_bands(blocks)
    return _merge_ordered_blocks(ordered), top_candidates, bottom_candidates


def _detect_two_column_layout(
    left_blocks: list[dict],
    right_blocks: list[dict],
) -> bool:
    """Detect whether a page uses a genuine two-column body layout."""

    left_substantive = [b for b in left_blocks if len(b["text"]) >= 40]
    right_substantive = [b for b in right_blocks if len(b["text"]) >= 40]

    if len(left_substantive) < 2 or len(right_substantive) < 2:
        return False

    # Confirm left and right blocks actually share vertical bands on the page.
    overlap_count = 0
    for lb in left_substantive:
        for rb in right_substantive:
            if min(lb["y1"], rb["y1"]) - max(lb["y0"], rb["y0"]) > 5.0:
                overlap_count += 1
                break

    return overlap_count >= 1


def _order_two_column_bands(blocks: list[dict]) -> list[dict]:
    """Order blocks in two-column pages while respecting full-width banners."""

    full_sorted = sorted(
        (b for b in blocks if b["role"] == "full"),
        key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)),
    )
    col_blocks = [b for b in blocks if b["role"] in ("left", "right")]

    ordered = []
    band_top = float("-inf")

    for fb in full_sorted:
        band_bottom = fb["y0"]
        band_items = [
            b for b in col_blocks
            if band_top <= b["y0"] < band_bottom
        ]
        ordered.extend(_sort_column_band(band_items))
        ordered.append(fb)
        band_top = fb["y0"]

    remaining = [b for b in col_blocks if b["y0"] >= band_top]
    ordered.extend(_sort_column_band(remaining))

    return ordered


def _sort_column_band(band_blocks: list[dict]) -> list[dict]:
    """Emit left column top-to-bottom, then right column top-to-bottom."""

    left = sorted(
        (b for b in band_blocks if b["role"] == "left"),
        key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)),
    )
    right = sorted(
        (b for b in band_blocks if b["role"] == "right"),
        key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)),
    )
    return left + right


def _normalize_edge_line(line: str) -> str:
    """Normalize digits in candidate running headers/footers for repetition checks."""

    norm = re.sub(r"\d+", "#", line.strip().lower())
    return re.sub(r"\s+", " ", norm)


def _is_protected_edge_line(norm: str) -> bool:
    """Avoid stripping section headings or long body sentences as headers/footers."""

    if len(norm) < 4 or len(norm) > 100:
        return True
    if norm in _PROTECTED_HEADER_WORDS:
        return True
    if re.match(r"^(?:section|chapter|part|table|figure|fig\.?)\s+[#\d]+", norm):
        return True
    return False


def _strip_repeated_headers_footers(
    pages: list[dict],
    page_edges: list[tuple[list[str], list[str]]] | None = None,
) -> list[dict]:
    """Remove repeated running headers and footers across multi-page documents."""

    non_empty_indices = [i for i, p in enumerate(pages) if p["text"]]
    if len(non_empty_indices) < 3 or page_edges is None:
        return pages

    top_counts: dict[str, int] = {}
    bottom_counts: dict[str, int] = {}

    for idx in non_empty_indices:
        top_lines, bottom_lines = page_edges[idx]

        seen_top = set()
        for ln in top_lines:
            norm = _normalize_edge_line(ln)
            if not _is_protected_edge_line(norm):
                seen_top.add(norm)
        for norm in seen_top:
            top_counts[norm] = top_counts.get(norm, 0) + 1

        seen_bottom = set()
        for ln in bottom_lines:
            norm = _normalize_edge_line(ln)
            if not _is_protected_edge_line(norm):
                seen_bottom.add(norm)
        for norm in seen_bottom:
            bottom_counts[norm] = bottom_counts.get(norm, 0) + 1

    threshold = max(3, int(len(non_empty_indices) * 0.5))
    repeated_tops = {k for k, v in top_counts.items() if v >= threshold}
    repeated_bottoms = {k for k, v in bottom_counts.items() if v >= threshold}

    if not repeated_tops and not repeated_bottoms:
        return pages

    cleaned_pages = []
    for idx, page in enumerate(pages):
        raw_lines = page["text"].splitlines()
        if not raw_lines:
            cleaned_pages.append(page)
            continue

        top_set = {_normalize_edge_line(ln) for ln in page_edges[idx][0]} & repeated_tops
        bottom_set = {_normalize_edge_line(ln) for ln in page_edges[idx][1]} & repeated_bottoms

        if not top_set and not bottom_set:
            cleaned_pages.append(page)
            continue

        non_empty_pos = [i for i, ln in enumerate(raw_lines) if ln.strip()]
        drop_pos = set()

        for pos in non_empty_pos[:3]:
            if _normalize_edge_line(raw_lines[pos]) in top_set:
                drop_pos.add(pos)

        for pos in non_empty_pos[-3:]:
            if _normalize_edge_line(raw_lines[pos]) in bottom_set:
                drop_pos.add(pos)

        kept_lines = [
            ln for pos, ln in enumerate(raw_lines)
            if pos not in drop_pos
        ]
        cleaned_pages.append(
            {
                "page": page["page"],
                "text": "\n".join(kept_lines).strip(),
            }
        )

    return cleaned_pages


def extract_pages(data: bytes) -> list[dict]:
    """Extract cleaned text from every PDF page while preserving page numbers."""

    if not data:
        raise PDFError("The uploaded file is empty (0 bytes).")

    if not isinstance(data, (bytes, bytearray)):
        raise PDFError("Invalid PDF input: expected binary file content.")

    try:
        doc = fitz.open(stream=bytes(data), filetype="pdf")
    except Exception:
        raise PDFError(
            "The file could not be opened. "
            "It appears corrupted or is not a valid PDF."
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
        page_edges = []
        failed = 0
        image_pages = 0

        for i in range(doc.page_count):
            try:
                page = doc.load_page(i)
                if page.get_images(full=False):
                    image_pages += 1
                raw, top_lines, bottom_lines = _extract_ordered_page_data(page)
                if not raw.strip():
                    raw = page.get_text("text")
                cleaned = clean_text(raw)
            except Exception:
                cleaned = ""
                top_lines, bottom_lines = [], []
                failed += 1

            pages.append(
                {
                    "page": i + 1,
                    "text": cleaned,
                }
            )
            page_edges.append((top_lines, bottom_lines))

    if failed == len(pages):
        raise PDFError(
            "Every page failed to read. "
            "The PDF is probably corrupted."
        )

    pages = _strip_repeated_headers_footers(pages, page_edges)

    combined = " ".join(p["text"] for p in pages if p["text"])
    total_chars = len(combined)
    alnum_chars = sum(ch.isalnum() for ch in combined)

    if total_chars < MIN_TEXT_CHARS or alnum_chars < MIN_ALNUM_CHARS:
        if image_pages > 0:
            raise PDFError(
                "This PDF appears to contain scanned page images with no "
                "searchable text layer. OCR (Optical Character Recognition) is "
                "required before uploading—please run OCR on the PDF and try again."
            )
        raise PDFError(
            "No extractable text was found in this PDF. "
            "If this is a scanned document, OCR is required before uploading."
        )

    return pages


def full_text(pages: list[dict]) -> str:
    """Combine extracted pages while preserving page boundaries."""

    return "\n\n".join(
        p["text"] for p in pages if p.get("text")
    )


_TERMINAL_SECTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|[IVX]+\.?\s+)?"
    r"(?:references?|bibliography|works?\s+cited|acknowledg(?:e)?ments?|"
    r"appendi(?:x|ces)|author\s+contributions?|funding|declarations?|"
    r"conflict(?:s)?\s+of\s+interest)\s*[:.]?\s*$",
    re.I,
)

_FRONT_ANCHOR_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?|[IVX]+\.?)\s+)?introduction\b|"
    r"^abstract\b",
    re.I,
)

_KEYWORDS_LINE_RE = re.compile(
    r"^(?:keywords?|key\s+words|index\s+terms|ccs\s+concepts)\s*[:.\-\u2014\u2013]",
    re.I,
)

_METADATA_LINE_RE = re.compile(
    r"^(?:arxiv:\s*\S+|doi:\s*\S+|preprint\b|submitted\s+to\b|"
    r"published\s+(?:in|as)\b|correspond(?:ing|ence)\s+(?:author|to)\b|"
    r"received\b.*\baccepted\b|©\s*\d{4}|\(c\)\s*\d{4})",
    re.I,
)

_EMAIL_LINE_RE = re.compile(
    r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:[,;\s]+[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})*$"
)


def strip_academic_noise(
    text: str,
    remove_front_matter: bool = True,
    remove_keywords: bool = True,
    remove_references: bool = True,
) -> str:
    """Remove front-matter metadata, keywords, and terminal references for summarization."""

    if not text or not text.strip():
        return ""

    lines = text.splitlines()

    if remove_front_matter:
        anchor_idx = None
        scan_limit = max(1, int(len(lines) * 0.35))
        for idx, raw_ln in enumerate(lines[:scan_limit]):
            ln = raw_ln.strip()
            if _FRONT_ANCHOR_RE.match(ln) and len(ln.split()) <= 10:
                anchor_idx = idx
                break
        if anchor_idx is not None and anchor_idx > 0:
            candidate_tail = "\n".join(lines[anchor_idx:]).strip()
            if len(candidate_tail.split()) >= 40:
                lines = lines[anchor_idx:]

    if remove_references:
        ref_idx = None
        min_ref_start = max(1, int(len(lines) * 0.35))
        for idx in range(min_ref_start, len(lines)):
            ln = lines[idx].strip()
            if _TERMINAL_SECTION_RE.match(ln):
                ref_idx = idx
                break
        if ref_idx is not None:
            lines = lines[:ref_idx]

    filtered: list[str] = []
    in_keywords_block = False

    for raw_ln in lines:
        ln = raw_ln.strip()

        if not ln:
            in_keywords_block = False
            if filtered and filtered[-1] != "":
                filtered.append("")
            continue

        if remove_keywords:
            if _KEYWORDS_LINE_RE.match(ln):
                in_keywords_block = True
                continue
            if in_keywords_block:
                if _FRONT_ANCHOR_RE.match(ln) or re.match(r"^(?:\d+\.|[IVX]+\.)\s+[A-Z]", ln):
                    in_keywords_block = False
                elif len(ln.split()) <= 15 and not ln.endswith("."):
                    continue
                else:
                    in_keywords_block = False

        if _METADATA_LINE_RE.match(ln) or _EMAIL_LINE_RE.match(ln):
            continue

        filtered.append(ln)

    return "\n".join(filtered).strip()


def _chunk_spans(
    text: str,
    chunk_size: int,
    overlap: int,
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
                min(pos + chunk_size, n),
            )
            if nxt != -1:
                pos = nxt + 1

        end = min(pos + chunk_size, n)

        if end < n:
            window = pos + int(chunk_size * 0.7)

            cut = max(
                text.rfind(". ", window, end),
                text.rfind("? ", window, end),
                text.rfind("! ", window, end),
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
    overlap: int = 0,
) -> list[str]:
    """Split plain text into chunks."""

    return [
        text[a:b].strip()
        for a, b in _chunk_spans(text, chunk_size, overlap)
    ]


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1000,
    overlap: int = 150,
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

        chunks.append(
            {
                "id": len(chunks),
                "text": full[a:b].strip(),
                "page_start": min(covered),
                "page_end": max(covered),
            }
        )

    return chunks


def page_label(chunk: dict) -> str:
    start = chunk["page_start"]
    end = chunk["page_end"]

    return (
        f"Page {start}"
        if start == end
        else f"Pages {start}-{end}"
    )
