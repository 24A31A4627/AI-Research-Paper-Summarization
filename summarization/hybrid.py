
"""Hybrid TextRank + T5 summarization."""

from summarization.textrank import textrank_summary
from summarization.t5 import t5_summary


def hybrid_summary(
    text: str,
    max_words: int = 250,
    max_length: int = 120
) -> str:
    if not text or not text.strip():
        return "No text available for summarization."

    # Step 1: Extract important sentences using TextRank
    important_text = textrank_summary(
        text,
        max_words=max_words
    )

    if not important_text.strip():
        return "Unable to extract important sentences."

    # Step 2: Generate an abstractive summary using T5
    return t5_summary(
        important_text,
        max_length=max_length
    )
