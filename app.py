
import re
import time

import pandas as pd
import streamlit as st

from pdf_processor import extract_pages, full_text, PDFError
from summarization.textrank import textrank_summary
from summarization.t5 import t5_summary
from summarization.hybrid import hybrid_summary
from summarization.sections import extract_sections
from summarization.metrics import evaluate_summary


st.set_page_config(
    page_title="AI Research Paper Summarization",
    page_icon="📄",
    layout="wide"
)

st.title("AI Research Paper Summarization")

st.write(
    "Summarize research papers and compare TextRank, T5 "
    "and the proposed Hybrid model."
)


def split_abstract(text):
    """Extract abstract and remove it from the paper body."""

    match = re.search(
        r"\babstract\b[\s:.\-\u2014\u2013]*",
        text,
        re.I
    )

    if not match:
        return None, text

    start = match.end()

    end = re.search(
        r"\b(?:[1I]\.?\s+)?introduction\b"
        r"|\bkeywords?\b|\bindex terms\b",
        text[start:],
        re.I
    )

    if not end:
        return None, text

    abstract = text[start:start + end.start()].strip()

    if not 40 <= len(abstract.split()) <= 450:
        return None, text

    body = (
        text[:match.start()]
        + " "
        + text[start + end.start():]
    )

    return abstract, body


# Initialize session state

if "paper_text" not in st.session_state:
    st.session_state.paper_text = ""

if "summaries" not in st.session_state:
    st.session_state.summaries = {}

if "times" not in st.session_state:
    st.session_state.times = {}

if "metrics" not in st.session_state:
    st.session_state.metrics = None

if "section_results" not in st.session_state:
    st.session_state.section_results = {}


# 1. PDF Upload

st.header("1. Upload Research Paper")

uploaded_file = st.file_uploader(
    "Choose a research paper PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Extract PDF Text"):

        try:
            with st.spinner("Extracting PDF text..."):

                pages = extract_pages(uploaded_file.getvalue())
                paper_text = full_text(pages)

            st.session_state.paper_text = paper_text
            st.session_state.paper_name = uploaded_file.name

            st.session_state.summaries = {}
            st.session_state.times = {}
            st.session_state.metrics = None
            st.session_state.section_results = {}

            st.success("PDF text extracted successfully!")

        except PDFError as error:
            st.error(str(error))

        except Exception as error:
            st.error(f"PDF extraction failed: {error}")


# Continue only after PDF extraction

if st.session_state.paper_text:

    paper_text = st.session_state.paper_text

    st.success(
        f"Paper: {st.session_state.get('paper_name', 'Uploaded PDF')} | "
        f"Characters: {len(paper_text):,}"
    )

    st.subheader("Extracted Paper Text")

    with st.expander("View complete extracted text"):
        st.text(paper_text)

    reference, body = split_abstract(paper_text)


    # 2. Generate Summaries

    st.header("2. Generate Summaries")

    if st.button("Generate All Three Summaries", type="primary"):

        summaries = {}
        execution_times = {}

        progress = st.progress(0)

        try:

            # TextRank

            with st.spinner("Generating TextRank summary..."):

                start = time.perf_counter()

                summaries["TextRank"] = textrank_summary(
                    body,
                    max_words=250
                )

                execution_times["TextRank"] = round(
                    time.perf_counter() - start,
                    2
                )

            progress.progress(33)


            # T5

            with st.spinner("Loading T5 and generating summary..."):

                start = time.perf_counter()

                summaries["T5"] = t5_summary(body)

                execution_times["T5"] = round(
                    time.perf_counter() - start,
                    2
                )

            progress.progress(66)


            # Proposed Hybrid Model

            with st.spinner("Generating Proposed Hybrid summary..."):

                start = time.perf_counter()

                summaries["Hybrid (TextRank + T5)"] = hybrid_summary(
                    body
                )

                execution_times["Hybrid (TextRank + T5)"] = round(
                    time.perf_counter() - start,
                    2
                )

            progress.progress(100)

            st.session_state.summaries = summaries
            st.session_state.times = execution_times
            st.session_state.metrics = None
            st.session_state.section_results = {}

            st.success("All three summaries generated successfully!")

        except Exception as error:
            st.error(f"Summarization failed: {error}")


    # 3. Model Comparison

    if st.session_state.summaries:

        st.header("3. Model Summary Comparison")

        for model_name, summary in st.session_state.summaries.items():

            st.subheader(model_name)

            st.write(summary)

            st.caption(
                f"Execution time: "
                f"{st.session_state.times[model_name]} seconds"
            )

            st.divider()


        # 4. Section-wise Summarization

        st.header("4. Section-wise Summarization")

        sections = extract_sections(body)

        if sections:

            selected_section_model = st.selectbox(
                "Select summarization model",
                [
                    "TextRank",
                    "T5",
                    "Hybrid (TextRank + T5)"
                ]
            )

            if st.button("Generate Section-wise Summaries"):

                section_results = {}

                try:

                    for name, content in sections.items():

                        with st.spinner(f"Summarizing {name}..."):

                            if selected_section_model == "TextRank":

                                result = textrank_summary(content)

                            elif selected_section_model == "T5":

                                result = t5_summary(content)

                            else:

                                result = hybrid_summary(content)

                            section_results[name] = result

                    st.session_state.section_results = section_results

                    st.success("Section summaries generated!")

                except Exception as error:
                    st.error(f"Section summarization failed: {error}")


            if st.session_state.section_results:

                for name, summary in st.session_state.section_results.items():

                    st.subheader(name.title())
                    st.write(summary)

        else:

            st.info(
                "Automatic section headings were not detected in this PDF. "
                "Section-wise summaries are unavailable for this document."
            )


        # 5. Model Evaluation

        st.header("5. Model Evaluation")

        if reference:

            st.info(
                "The paper abstract is used as an approximate reference. "
                "It is not a human-written ground-truth summary."
            )

        reference_text = st.text_area(
            "Reference summary (detected abstract or enter your own)",
            value=reference or "",
            height=150
        )

        if st.button("Evaluate All Models"):

            if not reference_text.strip():

                st.warning("Please provide a reference summary.")

            else:

                evaluation_rows = []

                try:

                    for model_name, summary in st.session_state.summaries.items():

                        with st.spinner(f"Evaluating {model_name}..."):

                            scores = evaluate_summary(
                                reference_text,
                                summary
                            )

                        evaluation_rows.append({
                            "Model": model_name,
                            **scores,
                            "Execution Time (seconds)": (
                                st.session_state.times[model_name]
                            )
                        })

                    st.session_state.metrics = pd.DataFrame(
                        evaluation_rows
                    )

                    st.success("Evaluation completed!")

                except Exception as error:
                    st.error(f"Evaluation failed: {error}")


        # Evaluation Results and Graphs

        if st.session_state.metrics is not None:

            results = st.session_state.metrics

            st.subheader("Evaluation Results")

            st.dataframe(
                results,
                use_container_width=True
            )


            st.subheader("ROUGE and BLEU Comparison")

            chart_data = results.set_index("Model")[
                ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU"]
            ]

            st.bar_chart(chart_data)


            bert_columns = [
                "BERTScore Precision",
                "BERTScore Recall",
                "BERTScore F1"
            ]

            if results[bert_columns].notna().any().any():

                st.subheader("BERTScore Comparison")

                st.bar_chart(
                    results.set_index("Model")[bert_columns]
                )


            st.subheader("Execution Time Comparison")

            st.bar_chart(
                results.set_index("Model")[
                    ["Execution Time (seconds)"]
                ]
            )


            st.download_button(
                "Download Evaluation Results (CSV)",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="evaluation_results.csv",
                mime="text/csv"
            )


        # 6. Download Summaries

        st.header("6. Download Summaries")

        summary_text = ""

        for model_name, summary in st.session_state.summaries.items():

            summary_text += (
                f"\n\n{'=' * 50}\n"
                f"{model_name} Summary\n"
                f"{'=' * 50}\n\n"
                f"{summary}\n"
            )

        st.download_button(
            "Download All Summaries (TXT)",
            data=summary_text,
            file_name="research_paper_summaries.txt",
            mime="text/plain"
        )
