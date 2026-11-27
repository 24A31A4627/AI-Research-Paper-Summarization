
"""Text chunking for long research papers."""

import re


def split_into_chunks(text: str, max_words: int = 350, overlap: int = 50):
    """Split long text into overlapping word-based chunks."""

    if not text or not text.strip():
        return []

    words = text.split()

    if len(words) <= max_words:
        return [text.strip()]

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + max_words, len(words))

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks


def combine_summaries(summaries: list[str]) -> str:
    """Combine summaries while removing empty entries."""

    valid_summaries = [
        summary.strip()
        for summary in summaries
        if summary and summary.strip()
    ]

    return "\n\n".join(valid_summaries)
