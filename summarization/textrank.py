"""TextRank extractive summarization with Markov PageRank, MMR, and section coverage."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pdf_processor import strip_academic_noise
from summarization.chunking import split_academic_sentences
from summarization.sections import extract_sections


def split_sentences(text: str) -> list[str]:
    """Split academic text into clean, complete sentences."""

    return split_academic_sentences(text)


def _compute_textrank_scores(
    sentences: list[str],
    damping: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute stationary Markov TextRank scores and sentence cosine similarity."""

    n = len(sentences)
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    vectors = vectorizer.fit_transform(sentences)
    similarity = cosine_similarity(vectors)
    np.fill_diagonal(similarity, 0.0)

    out_degree = similarity.sum(axis=1)
    safe_degree = np.where(out_degree > 1e-10, out_degree, 1.0)
    scores = np.full(n, 1.0 / n, dtype=float)

    for _ in range(100):
        dangling_mass = scores[out_degree <= 1e-10].sum()
        new_scores = (
            (1.0 - damping + damping * dangling_mass) / n
            + damping * similarity.T.dot(scores / safe_degree)
        )
        total = new_scores.sum()
        if total > 0:
            new_scores /= total
        if np.allclose(scores, new_scores, atol=1e-6):
            scores = new_scores
            break
        scores = new_scores

    return scores, similarity


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize centrality scores into [0, 1]."""

    if len(scores) == 0:
        return scores
    min_v = float(scores.min())
    max_v = float(scores.max())
    if max_v - min_v < 1e-12:
        return np.ones_like(scores, dtype=float)
    return (scores - min_v) / (max_v - min_v)


def _mmr_pick(
    candidates: list[int],
    selected: list[int],
    norm_scores: np.ndarray,
    similarity: np.ndarray,
    mmr_lambda: float = 0.72,
) -> int | None:
    """Pick the candidate index maximizing Maximal Marginal Relevance (MMR)."""

    if not candidates:
        return None
    if not selected:
        return max(candidates, key=lambda idx: norm_scores[idx])

    best_idx = None
    best_mmr = float("-inf")
    for idx in candidates:
        max_sim = max(float(similarity[idx, s_idx]) for s_idx in selected)
        mmr_val = mmr_lambda * float(norm_scores[idx]) - (1.0 - mmr_lambda) * max_sim
        if mmr_val > best_mmr:
            best_mmr = mmr_val
            best_idx = idx
    return best_idx


def _partition_sentences_with_sections(cleaned_text: str) -> tuple[list[str], list[list[int]]]:
    """Return ordered sentences and index groups representing paper sections/segments."""

    sections = extract_sections(cleaned_text)
    valid_sections = [
        (name, content)
        for name, content in sections.items()
        if name != "abstract" and content.strip()
    ]

    if len(valid_sections) >= 2:
        all_sentences: list[str] = []
        groups: list[list[int]] = []
        for _name, content in valid_sections:
            sec_sents = split_sentences(content)
            if not sec_sents:
                continue
            start_idx = len(all_sentences)
            all_sentences.extend(sec_sents)
            groups.append(list(range(start_idx, len(all_sentences))))
        if len(all_sentences) >= 2 and len(groups) >= 2:
            return all_sentences, groups

    all_sentences = split_sentences(cleaned_text)
    if len(all_sentences) >= 8:
        # Fallback into 4 balanced positional segments when headings are absent.
        num_segments = 4
        groups = []
        step = len(all_sentences) / num_segments
        for seg in range(num_segments):
            s_i = int(round(seg * step))
            e_i = int(round((seg + 1) * step))
            if e_i > s_i:
                groups.append(list(range(s_i, e_i)))
        return all_sentences, groups

    return all_sentences, [list(range(len(all_sentences)))] if all_sentences else []


def extract_salient_sentences(
    text: str,
    max_words: int = 250,
    damping: float = 0.85,
    section_aware: bool = True,
    mmr_lambda: float = 0.72,
) -> list[str]:
    """Extract ordered, non-redundant salient sentences across document sections."""

    cleaned = strip_academic_noise(text)
    if not cleaned:
        return []

    if section_aware:
        sentences, groups = _partition_sentences_with_sections(cleaned)
    else:
        sentences = split_sentences(cleaned)
        groups = [list(range(len(sentences)))] if sentences else []

    if not sentences:
        return []
    if len(sentences) == 1:
        return sentences

    try:
        scores, similarity = _compute_textrank_scores(sentences, damping=damping)
    except ValueError:
        selected_fallback: list[str] = []
        words_used = 0
        for sent in sentences:
            w = len(sent.split())
            if words_used + w <= max_words or not selected_fallback:
                selected_fallback.append(sent)
                words_used += w
            else:
                break
        return selected_fallback

    norm_scores = _normalize_scores(scores)
    selected: list[int] = []
    word_count = 0

    # Phase 1: Ensure at least one representative sentence from each major section/segment.
    if len(groups) >= 2:
        for grp in groups:
            fitting = [
                idx for idx in grp
                if idx not in selected and (word_count + len(sentences[idx].split()) <= max_words)
            ]
            if not fitting:
                continue
            pick = _mmr_pick(fitting, selected, norm_scores, similarity, mmr_lambda=mmr_lambda)
            if pick is not None:
                selected.append(pick)
                word_count += len(sentences[pick].split())

    # Phase 2: Fill remaining budget globally via MMR to prevent redundancy.
    remaining = [idx for idx in range(len(sentences)) if idx not in selected]
    while remaining:
        fitting = [
            idx for idx in remaining
            if word_count + len(sentences[idx].split()) <= max_words
        ]
        if not fitting:
            break
        pick = _mmr_pick(fitting, selected, norm_scores, similarity, mmr_lambda=mmr_lambda)
        if pick is None:
            break
        selected.append(pick)
        word_count += len(sentences[pick].split())
        remaining.remove(pick)

    if not selected:
        best = int(np.argmax(norm_scores))
        selected = [best]

    selected.sort()
    return [sentences[idx] for idx in selected]


def textrank_summary(
    text: str,
    max_words: int = 250,
    damping: float = 0.85,
    section_aware: bool = True,
    mmr_lambda: float = 0.72,
) -> str:
    """Generate an extractive summary using TextRank + MMR + section coverage."""

    if not text or not text.strip():
        return "Not enough text to generate a summary."

    selected_sentences = extract_salient_sentences(
        text,
        max_words=max_words,
        damping=damping,
        section_aware=section_aware,
        mmr_lambda=mmr_lambda,
    )

    if not selected_sentences:
        return "Not enough text to generate a summary."

    return " ".join(selected_sentences)
