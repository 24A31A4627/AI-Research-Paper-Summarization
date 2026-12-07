"""Hybrid summarization: section-aware TextRank extraction + narrative T5 synthesis."""

from __future__ import annotations

from pdf_processor import strip_academic_noise
from summarization.chunking import split_academic_sentences
from summarization.sections import extract_sections
from summarization.t5 import (
    clean_generated_summary,
    load_t5,
    summarize_chunk,
)
from summarization.textrank import extract_salient_sentences


def _extract_section_groups_for_hybrid(
    cleaned_text: str,
    max_words: int,
) -> list[str]:
    """
    Extract salient sentences per section via TextRank+MMR and group them into
    balanced narrative stages (e.g., Intro/Background, Method/Findings, Discussion/Conclusion).
    """

    sections = extract_sections(cleaned_text)
    body_sections = [
        (name, content)
        for name, content in sections.items()
        if name != "abstract" and content.strip()
    ]

    if len(body_sections) >= 3:
        per_sec_budget = max(55, max_words // len(body_sections))
        section_extracts: list[str] = []
        for _name, content in body_sections:
            sents = extract_salient_sentences(
                content,
                max_words=per_sec_budget,
                section_aware=False,
                mmr_lambda=0.70,
            )
            if sents:
                section_extracts.append(" ".join(sents))

        if len(section_extracts) >= 3:
            # Group into 3 narrative stages: Opening/Context, Core Method/Findings, Discussion/Conclusion
            n = len(section_extracts)
            cut1 = max(1, n // 3)
            cut2 = max(cut1 + 1, (2 * n) // 3)
            groups = [
                " ".join(section_extracts[:cut1]),
                " ".join(section_extracts[cut1:cut2]),
                " ".join(section_extracts[cut2:]),
            ]
            return [g for g in groups if g.strip()]

    # Fallback when fewer than 3 sections are detected (e.g., single section or unheaded paper)
    salient = extract_salient_sentences(
        cleaned_text,
        max_words=max_words,
        section_aware=True,
        mmr_lambda=0.70,
    )
    if not salient:
        salient = split_academic_sentences(cleaned_text)
    if not salient:
        return []
    if len(salient) <= 4:
        return [" ".join(salient)]

    mid = len(salient) // 2
    return [" ".join(salient[:mid]), " ".join(salient[mid:])]


def hybrid_summary(
    text: str,
    max_words: int = 450,
    max_length: int = 210,
) -> str:
    """
    Generate a hybrid summary in two stages:
    1. Section-aware TextRank + MMR extracts key sentences from every detected section
       (introduction, methodology, findings/discussion, and conclusion).
    2. T5 synthesizes each narrative stage with beam search and deduplicates into
       a cohesive, complete-sentence abstractive summary.
    """

    if not text or not text.strip():
        return "No text available for summarization."

    cleaned = strip_academic_noise(text)
    if not cleaned:
        cleaned = text.strip()

    narrative_groups = _extract_section_groups_for_hybrid(cleaned, max_words=max_words)
    if not narrative_groups:
        return "Unable to extract important sentences."

    tokenizer, model = load_t5()

    if len(narrative_groups) == 1:
        group_text = narrative_groups[0]
        min_len = min(50, max(18, len(group_text.split()) // 3))
        result = summarize_chunk(
            group_text,
            tokenizer,
            model,
            max_length=max(max_length, 130),
            min_length=min_len,
            num_beams=4,
            length_penalty=1.3,
        )
        return clean_generated_summary(result) or group_text

    per_stage_max = max(85, min(115, int(max_length * 0.55)))
    stage_summaries: list[str] = []

    for grp in narrative_groups:
        grp_words = len(grp.split())
        stage_min = min(55, max(25, grp_words // 3))
        summary = summarize_chunk(
            grp,
            tokenizer,
            model,
            max_length=per_stage_max,
            min_length=stage_min,
            num_beams=4,
            length_penalty=1.35,
        )
        if summary:
            stage_summaries.append(summary)

    if not stage_summaries:
        return " ".join(narrative_groups)

    final = clean_generated_summary(" ".join(stage_summaries))
    return final or " ".join(stage_summaries)
