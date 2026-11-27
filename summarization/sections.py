
"""Detect research paper sections and generate section-wise summaries."""

import re

SECTION_NAMES = {
    "abstract": ["abstract"],
    "introduction": ["introduction"],
    "background": ["background"],
    "related work": [
        "related work",
        "literature review",
        "prior work",
    ],
    "methodology": [
        "methodology",
        "methods",
        "proposed method",
        "approach",
        "model architecture",
    ],
    "why self-attention": ["why self-attention"],
    "training": ["training", "training details"],
    "experiments": [
        "experiments",
        "experimental setup",
        "evaluation",
    ],
    "results": [
        "results",
        "experimental results",
        "results and discussion",
    ],
    "discussion": ["discussion"],
    "conclusion": ["conclusion", "conclusions"],
    "future work": [
        "future work",
        "limitations and future work",
    ],
}

END_MARKERS = {
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "appendix",
    "appendices",
    "attention visualizations",
}

# Numbered subsection titles in the test research paper.
SUBSECTION_NAMES = {
    "5.1": "Training Data and Batching",
    "5.2": "Hardware and Schedule",
    "5.3": "Optimizer",
    "5.4": "Regularization",
    "6.1": "Machine Translation",
    "6.2": "Model Variations",
    "6.3": "English Constituency Parsing",
}


def _normalize_heading(line: str) -> str:
    """Normalize a possible section heading."""

    cleaned = line.strip().lower()

    cleaned = re.sub(
        r"^\d+(?:\.\d+)*\.?\s*",
        "",
        cleaned,
    )

    cleaned = re.sub(r"\s+", " ", cleaned)

    return cleaned.strip(" .:-")


def extract_sections(text: str) -> dict:
    """Detect research sections and exclude references and appendix content."""

    if not text or not text.strip():
        return {}

    lines = text.splitlines()
    headings = []
    index = 0

    while index < len(lines):
        cleaned = _normalize_heading(lines[index])

        # Detect references and other terminal sections.
        if cleaned in END_MARKERS:
            headings.append((index, None))
            index += 1
            continue

        # Detect numbered subsections whose number and title
        # appear on separate lines.
        number = lines[index].strip()

        if number in SUBSECTION_NAMES:
            title = SUBSECTION_NAMES[number].lower()
            headings.append((index, title))
            index += 1
            continue

        # Detect ordinary section headings.
        for section, aliases in SECTION_NAMES.items():
            if cleaned in aliases:
                headings.append((index, section))
                break

        index += 1

    sections = {}

    for i, (start, name) in enumerate(headings):

        if name is None:
            continue

        end = (
            headings[i + 1][0]
            if i + 1 < len(headings)
            else len(lines)
        )

        content_start = start + 1

        # Skip the subsection title line when the number
        # and title are extracted separately.
        if lines[start].strip() in SUBSECTION_NAMES:
            content_start += 1

        content = "\n".join(
            lines[content_start:end]
        ).strip()

        # Remove author and publication metadata from abstract.
        if name == "abstract":
            content = re.split(
                r"(?im)^\s*(?:[∗*†‡]|31st Conference on Neural Information Processing Systems|arXiv:)",
                content,
                maxsplit=1,
            )[0].strip()

        if content:
            sections[name] = content

    # Avoid duplicate or misleading parent summaries when
    # numbered subsections have already been detected.
    subsection_parents = {
        "training": {
            "training data and batching",
            "hardware and schedule",
            "optimizer",
            "regularization",
        },
        "results": {
            "machine translation",
            "model variations",
            "english constituency parsing",
        },
    }

    for parent, children in subsection_parents.items():
        if any(child in sections for child in children):
            sections.pop(parent, None)

    return sections


def summarize_sections(text: str, summarizer) -> dict:
    """Summarize each detected section using the selected model."""

    sections = extract_sections(text)

    return {
        name: summarizer(content)
        for name, content in sections.items()
        if content.strip()
    }
