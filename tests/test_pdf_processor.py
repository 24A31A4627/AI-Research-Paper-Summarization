"""Tests for Step 1: pdf_processor.py and existing module compatibility."""

from __future__ import annotations

import os
import sys
import unittest

try:
    import pymupdf as fitz
except ImportError:
    import fitz

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pdf_processor import (  # noqa: E402
    PDFError,
    chunk_pages,
    clean_text,
    extract_pages,
    full_text,
    page_label,
    split_text,
)


def _make_single_column_pdf() -> bytes:
    doc = fitz.open()
    for i in range(1, 5):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 40), "Journal of AI Research - Preprint")
        if i == 1:
            body = (
                "Abstract\n"
                "This paper studies efficient summarization via algo-\n"
                "rithms designed for academic documents. "
                "We evaluate extractive and abstractive pipelines across benchmarks."
            )
        else:
            body = (
                f"Section {i}\n"
                f"Page {i} discusses experimental evaluation of summarization models "
                "with detailed quantitative and qualitative results across datasets."
            )
        page.insert_textbox(fitz.Rect(72, 80, 520, 750), body, fontsize=11)
        page.insert_text((280, 810), f"Page {i} of 4")
    return doc.tobytes()


def _make_two_column_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    # Full-width title and abstract banner
    page.insert_textbox(
        fitz.Rect(50, 45, 560, 125),
        "A Unified Framework for Two-Column Research Summarization\n"
        "Abstract: This work evaluates layout-aware extraction on academic papers.",
        fontsize=12,
    )

    # Left column blocks (multiple blocks so two-column detector triggers)
    page.insert_textbox(
        fitz.Rect(50, 150, 285, 290),
        "1. Introduction\n"
        "LEFT_COL_START Academic papers commonly use a two-column layout in "
        "conferences such as IEEE and ACM. Reading order matters greatly.",
        fontsize=10,
    )
    page.insert_textbox(
        fitz.Rect(50, 310, 285, 450),
        "LEFT_COL_END Standard stream extraction can interleave columns if blocks "
        "are placed side by side on the page canvas.",
        fontsize=10,
    )

    # Right column blocks vertically overlapping left column
    page.insert_textbox(
        fitz.Rect(325, 150, 560, 290),
        "2. Methodology\n"
        "RIGHT_COL_START Our method separates left and right column blocks "
        "using horizontal midpoint and vertical band segmentation.",
        fontsize=10,
    )
    page.insert_textbox(
        fitz.Rect(325, 310, 560, 450),
        "RIGHT_COL_END This preserves coherent sentences across column transitions "
        "before passing text to downstream summarization models.",
        fontsize=10,
    )

    return doc.tobytes()


def _make_scanned_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=400, height=400)
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 100), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(fitz.Rect(50, 50, 350, 350), pixmap=pix)
    return doc.tobytes()


def _make_encrypted_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential research paper text that is locked.")
    return doc.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner123",
    )


class TestPDFProcessor(unittest.TestCase):
    def test_empty_and_corrupted_pdfs(self):
        with self.assertRaises(PDFError) as ctx_empty:
            extract_pages(b"")
        self.assertIn("empty", str(ctx_empty.exception).lower())

        with self.assertRaises(PDFError) as ctx_bad:
            extract_pages(b"not a valid pdf payload")
        self.assertIn("corrupted", str(ctx_bad.exception).lower())

    def test_password_protected_pdf(self):
        pdf_bytes = _make_encrypted_pdf()
        with self.assertRaises(PDFError) as ctx:
            extract_pages(pdf_bytes)
        self.assertIn("password", str(ctx.exception).lower())

    def test_scanned_pdf_requires_ocr_message(self):
        pdf_bytes = _make_scanned_pdf()
        with self.assertRaises(PDFError) as ctx:
            extract_pages(pdf_bytes)
        msg = str(ctx.exception).lower()
        self.assertIn("ocr", msg)
        self.assertIn("scanned", msg)

    def test_single_column_cleaning_and_page_numbers(self):
        pdf_bytes = _make_single_column_pdf()
        pages = extract_pages(pdf_bytes)
        self.assertEqual([p["page"] for p in pages], [1, 2, 3, 4])

        combined = full_text(pages)
        self.assertIn("efficient", combined)
        self.assertIn("algorithms", combined)
        # Repeated header/footer stripped across 4 pages
        self.assertNotIn("Journal of AI Research - Preprint", combined)
        self.assertNotIn("Page 1 of 4", combined)

        # Compatibility with chunking helpers
        chunks = chunk_pages(pages, chunk_size=200, overlap=30)
        self.assertTrue(len(chunks) >= 2)
        self.assertTrue(page_label(chunks[0]).startswith("Page"))
        self.assertTrue(len(split_text(combined, 200, 30)) >= 2)

    def test_two_column_reading_order(self):
        pdf_bytes = _make_two_column_pdf()
        pages = extract_pages(pdf_bytes)
        self.assertEqual(len(pages), 1)
        text = pages[0]["text"]

        idx_title = text.index("A Unified Framework")
        idx_l1 = text.index("LEFT_COL_START")
        idx_l2 = text.index("LEFT_COL_END")
        idx_r1 = text.index("RIGHT_COL_START")
        idx_r2 = text.index("RIGHT_COL_END")

        self.assertLess(idx_title, idx_l1)
        self.assertLess(idx_l1, idx_l2)
        self.assertLess(idx_l2, idx_r1)
        self.assertLess(idx_r1, idx_r2)

    def test_clean_text_preserves_lines_and_fixes_hyphens(self):
        raw = "Page 12\nThis is a hyphen-\nated word with ef\ufb01cient \ufb02ow.\n\n12"
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "This is a hyphenated word with efficient flow.")

    def test_whitespace_only_pdf_raises_pdf_error(self):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "   .   ")
        with self.assertRaises(PDFError) as ctx:
            extract_pages(doc.tobytes())
        self.assertIn("ocr", str(ctx.exception).lower())

    def test_existing_modules_still_import_and_run(self):
        from summarization.textrank import textrank_summary
        from summarization.sections import extract_sections
        from summarization.chunking import split_into_chunks
        from summarization.metrics import evaluate_summary  # noqa: F401
        from summarization.t5 import t5_summary  # noqa: F401
        from summarization.hybrid import hybrid_summary  # noqa: F401

        sample = (
            "Abstract\n"
            "This study investigates neural summarization for scientific articles. "
            "Results show strong improvements over baseline methods across metrics.\n"
            "1. Introduction\n"
            "Automatic summarization helps researchers digest technical literature faster. "
            "Extractive models select key sentences directly from the source paper. "
            "Abstractive models rewrite content into concise and fluent paragraphs."
        )
        tr = textrank_summary(sample, max_words=50)
        self.assertTrue(len(tr) > 10)
        secs = extract_sections(sample)
        self.assertIn("introduction", secs)
        chunks = split_into_chunks(sample, max_words=20, overlap=5)
        self.assertTrue(len(chunks) >= 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
