"""T5 abstractive summarization with tokenizer-based chunking and hierarchical synthesis."""

from __future__ import annotations

import re
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from pdf_processor import strip_academic_noise
from summarization.chunking import split_into_token_chunks

MODEL_NAME = "Falconsai/text_summarization"

_tokenizer = None
_model = None


def load_t5():
    """Load T5 model and tokenizer lazily when required."""

    global _tokenizer, _model

    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model.to(device)
        _model.eval()

    return _tokenizer, _model


def clean_generated_summary(text: str) -> str:
    """Clean T5 output, deduplicate sentences, and remove incomplete trailing fragments."""

    if not text or not text.strip():
        return ""

    cleaned = re.sub(r"\s+", " ", text).strip()

    # Remove trailing incomplete sentence if decoding stopped mid-clause.
    if cleaned and cleaned[-1] not in ".!?":
        last_end = max(cleaned.rfind(". "), cleaned.rfind("! "), cleaned.rfind("? "))
        if last_end != -1 and last_end >= int(len(cleaned) * 0.25):
            cleaned = cleaned[: last_end + 1].strip()
        elif cleaned[-1] in ",;:-—–":
            cleaned = cleaned.rstrip(",;:-—– ").strip()

    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    seen_norm: set[str] = set()
    kept: list[str] = []

    for part in parts:
        sent = part.strip()
        if not sent:
            continue
        # Reject stray bibliographic/reference fragments.
        if re.match(r"^(?:\[\d+\]|\d+\.)\s+[A-Z].*\(\d{4}\)", sent):
            continue
        if len(sent.split()) < 3:
            continue
        norm = re.sub(r"[^a-z0-9]+", " ", sent.lower()).strip()
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        kept.append(sent)

    result = " ".join(kept).strip()
    if result and result[-1] not in ".!?":
        last_end = max(result.rfind("."), result.rfind("!"), result.rfind("?"))
        if last_end != -1:
            result = result[: last_end + 1].strip()
    return result


def summarize_chunk(
    text: str,
    tokenizer,
    model,
    max_length: int,
    min_length: int = 35,
    num_beams: int = 4,
    length_penalty: float = 1.3,
) -> str:
    """Summarize one text chunk using beam search and repetition controls."""

    if not text or not text.strip():
        return ""

    prompt = "summarize: " + text.strip()
    inputs = tokenizer(
        prompt,
        max_length=512,
        truncation=True,
        return_tensors="pt",
    )

    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    input_tokens = int(inputs["input_ids"].shape[-1])
    safe_max = max(30, int(max_length))
    safe_min = max(12, min(int(min_length), max(12, input_tokens // 2), safe_max - 15))

    gen_kwargs = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "max_new_tokens": safe_max,
        "min_new_tokens": safe_min,
        "num_beams": num_beams,
        "do_sample": False,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.15,
        "length_penalty": length_penalty,
    }
    if num_beams > 1:
        gen_kwargs["early_stopping"] = True

    with torch.inference_mode():
        summary_ids = model.generate(**gen_kwargs)

    decoded = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return clean_generated_summary(decoded)


def _group_strings_into_batches(
    items: list[str],
    num_batches: int,
) -> list[str]:
    """Group ordered chunk summaries into balanced thematic batches."""

    if len(items) <= num_batches:
        return items
    batches: list[str] = []
    step = len(items) / num_batches
    for b in range(num_batches):
        s_i = int(round(b * step))
        e_i = int(round((b + 1) * step))
        if e_i > s_i:
            batches.append(" ".join(items[s_i:e_i]))
    return batches


def _hierarchical_reduce(
    chunk_summaries: list[str],
    tokenizer,
    model,
    target_max_length: int,
) -> str:
    """
    Hierarchically synthesize chunk summaries into a cohesive multi-part summary
    without over-compressing long research papers into a single short sentence.
    """

    valid = [s.strip() for s in chunk_summaries if s and s.strip()]
    if not valid:
        return ""
    if len(valid) == 1:
        return clean_generated_summary(valid[0])

    # Stage A: If there are many chunks (e.g. > 6), first condense into <= 3 batches.
    working = list(valid)
    while len(working) > 4:
        num_groups = max(3, (len(working) + 1) // 2)
        grouped = _group_strings_into_batches(working, num_groups)
        reduced = []
        for grp in grouped:
            part = summarize_chunk(
                grp,
                tokenizer,
                model,
                max_length=110,
                min_length=45,
                num_beams=4,
                length_penalty=1.3,
            )
            if part:
                reduced.append(part)
        if not reduced or len(reduced) >= len(working):
            break
        working = reduced

    # Stage B: Synthesize into 2-3 balanced narrative paragraphs (Opening, Core, Conclusion)
    num_final_parts = 2 if len(working) <= 2 else 3
    final_batches = _group_strings_into_batches(working, num_final_parts)
    per_part_max = max(85, min(115, int(target_max_length * 0.55)))
    per_part_min = max(40, min(55, per_part_max // 2))

    final_parts: list[str] = []
    for batch in final_batches:
        synthesized = summarize_chunk(
            batch,
            tokenizer,
            model,
            max_length=per_part_max,
            min_length=per_part_min,
            num_beams=4,
            length_penalty=1.35,
        )
        if synthesized:
            final_parts.append(synthesized)

    if not final_parts:
        return clean_generated_summary(" ".join(working))

    # Deduplicate across final synthesized parts while keeping paragraph breaks.
    combined_clean = clean_generated_summary(" ".join(final_parts))
    return combined_clean


def t5_summary(text: str, max_length: int = 180) -> str:
    """Summarize the paper using sentence-aware token chunking and hierarchical T5 synthesis."""

    if not text or not text.strip():
        return "No text available for summarization."

    cleaned = strip_academic_noise(text)
    if not cleaned:
        cleaned = text.strip()

    tokenizer, model = load_t5()

    chunks = split_into_token_chunks(
        cleaned,
        tokenizer,
        max_tokens=360,
        overlap_sentences=1,
    )

    if not chunks:
        return "No text available for summarization."

    if len(chunks) == 1:
        word_len = len(chunks[0].split())
        single_min = min(45, max(15, word_len // 3))
        result = summarize_chunk(
            chunks[0],
            tokenizer,
            model,
            max_length=max(max_length, 130),
            min_length=single_min,
            num_beams=4,
            length_penalty=1.3,
        )
        return result or "Unable to generate a summary."

    chunk_summaries: list[str] = []
    for chunk in chunks:
        summary = summarize_chunk(
            chunk,
            tokenizer,
            model,
            max_length=110,
            min_length=45,
            num_beams=4,
            length_penalty=1.3,
        )
        if summary:
            chunk_summaries.append(summary)

    if not chunk_summaries:
        return "Unable to generate a summary."

    final_summary = _hierarchical_reduce(
        chunk_summaries,
        tokenizer,
        model,
        target_max_length=max_length,
    )
    return final_summary or clean_generated_summary(" ".join(chunk_summaries))
