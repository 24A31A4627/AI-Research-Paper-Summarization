
"""Evaluation metrics for research paper summaries."""

from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU


def evaluate_summary(reference: str, prediction: str) -> dict:
    """Calculate ROUGE, BLEU and BERTScore metrics."""

    if not reference.strip() or not prediction.strip():
        raise ValueError("Reference and prediction must not be empty.")

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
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

    try:
        from bert_score import score

        precision, recall, f1 = score(
            [prediction],
            [reference],
            lang="en",
            model_type="distilbert-base-uncased",
            verbose=False
        )

        results["BERTScore Precision"] = round(float(precision[0]), 4)
        results["BERTScore Recall"] = round(float(recall[0]), 4)
        results["BERTScore F1"] = round(float(f1[0]), 4)

    except ImportError:
        results["BERTScore Precision"] = None
        results["BERTScore Recall"] = None
        results["BERTScore F1"] = None

    return results
