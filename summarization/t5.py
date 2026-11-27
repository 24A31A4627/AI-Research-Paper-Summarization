
"""T5 abstractive summarization with long-document chunking."""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from summarization.chunking import split_into_chunks

MODEL_NAME = "Falconsai/text_summarization"

_tokenizer = None
_model = None


def load_t5():
    """Load T5 model only when required."""

    global _tokenizer, _model

    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        _model.eval()

    return _tokenizer, _model


def summarize_chunk(text, tokenizer, model, max_length):
    """Summarize one text chunk."""

    inputs = tokenizer(
        "summarize: " + text,
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )

    with torch.inference_mode():

        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            min_length=20,
            num_beams=1,
            do_sample=False,
            early_stopping=True
        )

    return tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )


def t5_summary(text: str, max_length: int = 120) -> str:
    """Summarize the complete paper using T5."""

    if not text or not text.strip():
        return "No text available for summarization."

    tokenizer, model = load_t5()

    chunks = split_into_chunks(
        text,
        max_words=150,
        overlap=20
    )

    summaries = []

    for chunk in chunks:

        summary = summarize_chunk(
            chunk,
            tokenizer,
            model,
            max_length
        )

        if summary.strip():
            summaries.append(summary.strip())

    return "\n\n".join(summaries)
