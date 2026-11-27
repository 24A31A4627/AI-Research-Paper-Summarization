"""TextRank extractive summarization."""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_sentences(text):
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])",
        text.strip()
    )
    return [s.strip() for s in sentences if len(s.strip()) >= 30]


def textrank_summary(text, max_words=250, damping=0.85):
    sentences = split_sentences(text)

    if not sentences:
        return "Not enough text to generate a summary."

    if len(sentences) == 1:
        return sentences[0]

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        vectors = vectorizer.fit_transform(sentences)

        similarity = cosine_similarity(vectors)
        np.fill_diagonal(similarity, 0)

        scores = np.ones(len(sentences))
        scores /= len(sentences)

        for _ in range(100):
            new_scores = (
                (1 - damping) / len(sentences)
                + damping * similarity.dot(scores)
                / np.maximum(similarity.sum(axis=1), 1e-10)
            )

            if np.allclose(scores, new_scores):
                break

            scores = new_scores

        ranked = sorted(
            range(len(sentences)),
            key=lambda i: scores[i],
            reverse=True
        )

        selected = []
        count = 0

        for i in ranked:
            words = len(sentences[i].split())

            if count + words <= max_words:
                selected.append(i)
                count += words

        if not selected:
            selected = [ranked[0]]

        selected.sort()
        return " ".join(sentences[i] for i in selected)

    except ValueError:
        return " ".join(sentences[:3])