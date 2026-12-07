"""Sentence-aware and tokenizer-aware text chunking for long research papers."""

from __future__ import annotations

import re

_DOT_PLACEHOLDER = "\u2060"

_ABBREVIATIONS = (
    "et al.",
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "cf.",
    "fig.",
    "figs.",
    "eq.",
    "eqs.",
    "sec.",
    "secs.",
    "vol.",
    "no.",
    "pp.",
    "dr.",
    "prof.",
    "mr.",
    "mrs.",
    "ms.",
    "inc.",
    "ltd.",
    "u.s.",
    "u.k.",
    "al.",
)

_ABBREV_RE = re.compile(
    r"\b(" + "|".join(re.escape(abbr[:-1]) for abbr in _ABBREVIATIONS) + r")\.",
    re.I,
)
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_DECIMAL_RE = re.compile(r"(\d)\.(\d)")
_HEADING_LINE_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])(?:\.|\))\s+)?"
    r"[A-Z][A-Za-z0-9\s,&:/\-—–]{1,80}$"
)


def _is_heading_or_noise_line(line: str) -> bool:
    """Return True if a standalone line is a heading, keyword label, or citation noise."""

    s = line.strip()
    if not s:
        return True
    if re.match(r"^(?:keywords?|key\s+words|index\s+terms|ccs\s+concepts)\s*[:.\-]", s, re.I):
        return True
    if not s.endswith((".", "!", "?", ";")) and len(s.split()) <= 10:
        if _HEADING_LINE_RE.match(s) or re.match(r"^(?:abstract|introduction|methodology|conclusion|references)\b", s, re.I):
            return True
    return False


def _is_valid_academic_sentence(sentence: str) -> bool:
    """Filter out fragments, isolated headings, and citation/equation garbage."""

    s = sentence.strip()
    if len(s) < 25:
        return False
    words = s.split()
    if len(words) < 5:
        return False
    if not s.endswith((".", "!", "?")):
        return False
    if not (s[0].isupper() or s[0].isdigit() or s[0] in "\"'("):
        return False
    alpha_or_space = sum(ch.isalpha() or ch.isspace() for ch in s)
    if (alpha_or_space / max(1, len(s))) < 0.60:
        return False
    # Reject bare reference list items like "1. UNESCO. (2023). ..."
    if re.match(r"^(?:\[\d+\]|\d+\.)\s+[A-Z][A-Za-z.,&\s]+\(\d{4}\)", s):
        return False
    return True


def split_academic_sentences(text: str) -> list[str]:
    """Split academic text into clean, complete sentences while skipping headings."""

    if not text or not text.strip():
        return []

    paragraphs: list[str] = []
    current_lines: list[str] = []

    for raw_line in text.splitlines():
        ln = re.sub(r"\s+", " ", raw_line).strip()
        if not ln:
            if current_lines:
                paragraphs.append(" ".join(current_lines))
                current_lines = []
            continue
        if _is_heading_or_noise_line(ln):
            if current_lines:
                paragraphs.append(" ".join(current_lines))
                current_lines = []
            continue
        current_lines.append(ln)

    if current_lines:
        paragraphs.append(" ".join(current_lines))

    sentences: list[str] = []
    for para in paragraphs:
        protected = _ABBREV_RE.sub(lambda m: m.group(1) + _DOT_PLACEHOLDER, para)
        protected = _INITIAL_RE.sub(lambda m: m.group(1) + _DOT_PLACEHOLDER, protected)
        protected = _DECIMAL_RE.sub(lambda m: m.group(1) + _DOT_PLACEHOLDER + m.group(2), protected)

        parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", protected)
        for part in parts:
            restored = part.replace(_DOT_PLACEHOLDER, ".").strip()
            if _is_valid_academic_sentence(restored):
                sentences.append(restored)

    return sentences


def _split_oversized_sentence(sentence: str, max_words: int) -> list[str]:
    """Fallback split if a single sentence exceeds the word limit."""

    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
    ]


def split_into_chunks(text: str, max_words: int = 350, overlap: int = 50) -> list[str]:
    """Split text into sentence-aligned chunks bounded by word count."""

    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap < 0 or overlap >= max_words:
        raise ValueError("overlap must be non-negative and smaller than max_words")

    if not text or not text.strip():
        return []

    sentences = split_academic_sentences(text)
    if not sentences:
        words = text.split()
        if len(words) <= max_words:
            return [text.strip()]
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            chunks.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start = max(end - overlap, start + 1)
        return chunks

    expanded: list[str] = []
    for sent in sentences:
        expanded.extend(_split_oversized_sentence(sent, max_words))

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sent in expanded:
        w = len(sent.split())
        if current and current_words + w > max_words:
            chunks.append(" ".join(current))
            # Keep trailing sentences that fit inside the overlap budget.
            carried: list[str] = []
            carried_words = 0
            for prev_sent in reversed(current):
                pw = len(prev_sent.split())
                if carried_words + pw <= overlap:
                    carried.insert(0, prev_sent)
                    carried_words += pw
                else:
                    break
            current = carried
            current_words = carried_words

        current.append(sent)
        current_words += w

    if current:
        chunks.append(" ".join(current))

    return chunks


def split_into_token_chunks(
    text: str,
    tokenizer,
    max_tokens: int = 380,
    overlap_sentences: int = 1,
) -> list[str]:
    """Split text into complete-sentence chunks measured by the model tokenizer."""

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be non-negative")

    if not text or not text.strip():
        return []

    sentences = split_academic_sentences(text)
    if not sentences:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text.strip()))
            if s.strip()
        ]
    if not sentences:
        return [text.strip()]

    sent_tokens: list[tuple[str, int]] = []
    for sent in sentences:
        tok_len = len(tokenizer.encode(sent, add_special_tokens=False))
        if tok_len <= max_tokens:
            sent_tokens.append((sent, tok_len))
        else:
            # Break an abnormally long sentence along word spans inside max_tokens.
            words = sent.split()
            buf: list[str] = []
            for word in words:
                candidate = " ".join(buf + [word])
                if buf and len(tokenizer.encode(candidate, add_special_tokens=False)) > max_tokens:
                    piece = " ".join(buf)
                    sent_tokens.append((piece, len(tokenizer.encode(piece, add_special_tokens=False))))
                    buf = [word]
                else:
                    buf.append(word)
            if buf:
                piece = " ".join(buf)
                sent_tokens.append((piece, len(tokenizer.encode(piece, add_special_tokens=False))))

    chunks: list[str] = []
    current_sents: list[str] = []
    current_toks = 0

    for sent, tok_len in sent_tokens:
        if current_sents and current_toks + tok_len > max_tokens:
            chunks.append(" ".join(current_sents))
            if overlap_sentences > 0:
                carried = current_sents[-overlap_sentences:]
                # Guard against an empty progress step if carried + next still exceeds max_tokens
                while carried and (
                    sum(len(tokenizer.encode(s, add_special_tokens=False)) for s in carried) + tok_len > max_tokens
                ):
                    carried = carried[1:]
                current_sents = list(carried)
                current_toks = sum(
                    len(tokenizer.encode(s, add_special_tokens=False)) for s in current_sents
                )
            else:
                current_sents = []
                current_toks = 0

        current_sents.append(sent)
        current_toks += tok_len

    if current_sents:
        chunks.append(" ".join(current_sents))

    return chunks


def combine_summaries(summaries: list[str]) -> str:
    """Combine summaries while removing empty entries."""

    valid_summaries = [
        summary.strip()
        for summary in summaries
        if summary and summary.strip()
    ]

    return "\n\n".join(valid_summaries)
