"""Generalizable academic section detection and section-wise summarization."""

from __future__ import annotations

import re

SECTION_ALIASES = {
    "abstract": ["abstract", "summary"],
    "introduction": ["introduction", "overview"],
    "background": ["background", "preliminaries", "problem formulation"],
    "related work": [
        "related work",
        "literature review",
        "prior work",
        "review of existing applications",
        "existing work",
    ],
    "methodology": [
        "methodology",
        "methods",
        "method",
        "proposed method",
        "proposed methodology",
        "proposed approach",
        "proposed framework",
        "approach",
        "model architecture",
        "system architecture",
        "materials and methods",
    ],
    "experiments": [
        "experiments",
        "experimental setup",
        "experimental design",
        "evaluation",
        "implementation",
        "implementation details",
    ],
    "results": [
        "results",
        "experimental results",
        "results and discussion",
        "findings",
        "empirical results",
    ],
    "discussion": ["discussion", "analysis", "ablation study"],
    "conclusion": [
        "conclusion",
        "conclusions",
        "concluding remarks",
        "conclusion and future work",
        "conclusions and future work",
    ],
    "future work": [
        "future work",
        "limitations",
        "limitations and future work",
    ],
}

_ALIAS_TO_CANONICAL = {
    alias: canonical
    for canonical, aliases in SECTION_ALIASES.items()
    for alias in aliases
}

END_MARKERS = {
    "references",
    "reference",
    "bibliography",
    "works cited",
    "acknowledgements",
    "acknowledgments",
    "appendix",
    "appendices",
    "author contributions",
    "funding",
    "declarations",
    "conflict of interest",
    "conflicts of interest",
}

_NUMBERED_PREFIX_RE = re.compile(
    r"^(?:section\s+)?(?P<num>(?:\d+(?:\.\d+){0,2}|[IVXLCDM]{1,5}|[A-Z]))(?:\.|\))\s+(?P<title>.+)$"
)
_BARE_NUMBER_RE = re.compile(r"^(?:\d+(?:\.\d+){0,2}|[IVXLCDM]{1,5})\.?$")
_SENTENCE_END_RE = re.compile(r"[.!?;,]$")


def _normalize_heading(line: str) -> str:
    """Normalize a candidate section heading for alias lookup."""

    cleaned = line.strip().lower()
    cleaned = re.sub(
        r"^(?:section\s+)?(?:\d+(?:\.\d+)*|[ivxlcdm]+|[a-z])(?:\.|\))?\s+",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" .:-—–")


def _is_valid_heading_title(title: str) -> bool:
    """Check whether text looks like an academic heading rather than body prose."""

    t = title.strip()
    if not t or len(t) > 90:
        return False
    if _SENTENCE_END_RE.search(t):
        return False
    if re.search(r"\b(?:19|20)\d{2}\b", t) and re.search(r"\(\d{4}\)", t):
        return False
    words = t.split()
    if not (1 <= len(words) <= 10):
        return False
    alpha_chars = sum(ch.isalpha() for ch in t)
    if alpha_chars < 3:
        return False
    if t[0].islower():
        return False
    # Reject lines with common citation/figure patterns
    if re.match(r"^(?:fig\.?|figure|table|eq\.?|algorithm)\s+\d+", t, re.I):
        return False
    if re.match(r"^(?:keywords?|index terms|ccs concepts)\b", t, re.I):
        return False
    return True


def _detect_heading(
    line: str,
    next_line: str | None = None,
    has_prior_section: bool = False,
) -> tuple[str | None, bool, bool]:
    """
    Inspect a line (and optional next line) to determine if it is a section heading.

    Returns (heading_name, is_terminal, consumed_next_line).
    """

    stripped = line.strip()
    if not stripped:
        return None, False, False

    norm_plain = re.sub(r"\s+", " ", stripped.lower()).strip(" .:-—–")
    if norm_plain in END_MARKERS:
        return None, True, False

    # Case 1: Split-line heading where section number is alone on the line.
    if _BARE_NUMBER_RE.match(stripped) and next_line:
        num_clean = stripped.rstrip(".")
        if num_clean.isdigit() and int(num_clean) > 30:
            return None, False, False
        candidate = next_line.strip()
        if _is_valid_heading_title(candidate):
            norm_cand = _normalize_heading(candidate)
            if norm_cand in END_MARKERS:
                return None, True, True
            canonical = _ALIAS_TO_CANONICAL.get(norm_cand, norm_cand)
            return canonical, False, True

    # Case 2: Numbered / Roman / Lettered heading on a single line.
    match = _NUMBERED_PREFIX_RE.match(stripped)
    if match:
        num = match.group("num")
        title = match.group("title").strip()
        first_num = num.split(".")[0]
        if first_num.isdigit() and int(first_num) > 30:
            return None, False, False
        # Avoid matching author initials like "A. Smith" before the paper body begins.
        if len(num) == 1 and num.isalpha() and num != "I" and not has_prior_section:
            return None, False, False
        if _is_valid_heading_title(title):
            norm_title = re.sub(r"\s+", " ", title.lower()).strip(" .:-—–")
            if norm_title in END_MARKERS:
                return None, True, False
            canonical = _ALIAS_TO_CANONICAL.get(norm_title, norm_title)
            return canonical, False, False

    # Case 3: Unnumbered canonical heading or short standalone ALL-CAPS heading.
    if len(stripped.split()) <= 6 and not _SENTENCE_END_RE.search(stripped):
        if norm_plain in _ALIAS_TO_CANONICAL:
            return _ALIAS_TO_CANONICAL[norm_plain], False, False
        if (
            stripped.isupper()
            and sum(ch.isalpha() for ch in stripped) >= 4
            and _is_valid_heading_title(stripped.title())
        ):
            return norm_plain, False, False

    return None, False, False


def extract_sections(text: str) -> dict:
    """Detect research sections across paper formats and exclude references/appendices."""

    if not text or not text.strip():
        return {}

    lines = text.splitlines()
    headings: list[tuple[int, str | None, int]] = []
    index = 0

    while index < len(lines):
        next_ln = lines[index + 1] if index + 1 < len(lines) else None
        name, is_terminal, consumed_next = _detect_heading(
            lines[index],
            next_ln,
            has_prior_section=bool(headings),
        )

        if is_terminal:
            headings.append((index, None, index + (2 if consumed_next else 1)))
            index += 2 if consumed_next else 1
            continue

        if name is not None:
            content_start = index + (2 if consumed_next else 1)
            headings.append((index, name, content_start))
            index = content_start
            continue

        index += 1

    sections: dict[str, str] = {}

    for i, (_start, name, content_start) in enumerate(headings):
        if name is None:
            continue

        end = headings[i + 1][0] if i + 1 < len(headings) else len(lines)
        content = "\n".join(lines[content_start:end]).strip()

        if name == "abstract":
            content = re.split(
                r"(?im)^\s*(?:keywords?|index terms|ccs concepts)\s*[:.\-\u2014\u2013]|^\s*arXiv:",
                content,
                maxsplit=1,
            )[0].strip()

        if not content:
            continue

        if name in sections:
            sections[name] = f"{sections[name]}\n\n{content}".strip()
        else:
            sections[name] = content

    return sections


def summarize_sections(text: str, summarizer) -> dict:
    """Summarize each detected section using the selected model."""

    sections = extract_sections(text)

    return {
        name: summarizer(content)
        for name, content in sections.items()
        if content.strip()
    }
