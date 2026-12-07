"""Evaluation metrics for research paper summaries."""

from __future__ import annotations

from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU

_bert_scorer = None
_bert_unavailable = False


def _get_bert_scorer():
    """Lazily initialize and reuse BERTScorer so multi-model evaluation avoids reloading."""

    global _bert_scorer, _bert_unavailable

    if _bert_unavailable:
        return None

    if _bert_scorer is None:
        try:
            from bert_score import BERTScorer

            _bert_scorer = BERTScorer(
                lang="en",
                model_type="distilbert-base-uncased",
                rescale_with_baseline=False,
            )
        except Exception:
            _bert_unavailable = True
            return None

    return _bert_scorer


def evaluate_summary(reference: str, prediction: str) -> dict:
    """Calculate ROUGE-1, ROUGE-2, ROUGE-L, BLEU, and BERTScore metrics."""

    if not reference.strip() or not prediction.strip():
        raise ValueError("Reference and prediction must not be empty.")

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    rouge = scorer.score(reference, prediction)

    bleu_metric = BLEU(effective_order=True)
    bleu = bleu_metric.sentence_score(prediction, [reference])

    results = {
        "ROUGE-1": round(rouge["rouge1"].fmeasure, 4),
        "ROUGE-2": round(rouge["rouge2"].fmeasure, 4),
        "ROUGE-L": round(rouge["rougeL"].fmeasure, 4),
        "BLEU": round(bleu.score, 4),
    }

    bert_scorer = _get_bert_scorer()
    if bert_scorer is not None:
        try:
            precision, recall, f1 = bert_scorer.score([prediction], [reference])
            results["BERTScore Precision"] = round(float(precision[0]), 4)
            results["BERTScore Recall"] = round(float(recall[0]), 4)
            results["BERTScore F1"] = round(float(f1[0]), 4)
        except Exception:
            results["BERTScore Precision"] = None
            results["BERTScore Recall"] = None
            results["BERTScore F1"] = None
    else:
        results["BERTScore Precision"] = None
        results["BERTScore Recall"] = None
        results["BERTScore F1"] = None

    return results
