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
    page_title="ResearchLens | AI Paper Summarizer",
    page_icon="📘",
    layout="wide"
)

# -------------------- Premium visual system (presentation only) --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --bg:#090e1b; --surface:#111a2d; --surface2:#17243c; --line:rgba(174,190,226,.14);
  --text:#f1f4ff; --muted:#9baac7; --purple:#a393ff; --blue:#72c4ff;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%,rgba(112,83,220,.22),transparent 31%),
    radial-gradient(ellipse at 92% 15%,rgba(40,130,205,.17),transparent 29%),
    linear-gradient(180deg,#0a1020 0%,#090e1b 60%,#0b1221 100%);
  color:var(--text);
}
[data-testid="stHeader"] {background:rgba(9,14,27,.7);}
.block-container {max-width:1220px;padding-top:1.35rem;padding-bottom:3rem;}
h1,h2,h3 {font-family:'Manrope',sans-serif!important;color:var(--text)!important;letter-spacing:-.5px;}
h1 {font-size:clamp(2.2rem,4vw,3.4rem)!important;font-weight:800!important;line-height:1.08!important;}
h2 {font-size:1.55rem!important;font-weight:750!important;margin-top:.8rem!important;}
h3 {font-size:1.12rem!important;font-weight:700!important;}
p, label, .stMarkdown {color:var(--text);}
small,.muted {color:var(--muted);}
#MainMenu, footer {visibility:hidden;}
.hero {
  position:relative;overflow:hidden;padding:2.2rem 2.3rem 2rem;border-radius:25px;
  border:1px solid rgba(173,158,255,.25);
  background:linear-gradient(115deg,rgba(92,72,184,.42),rgba(31,105,164,.25) 58%,rgba(17,26,45,.94)),
             linear-gradient(135deg,#182444,#111a2d);
  box-shadow:0 18px 55px rgba(0,0,0,.24);margin:.2rem 0 1.35rem;
}
.hero:after {
  content:"";position:absolute;width:310px;height:310px;right:-90px;top:-170px;border-radius:50%;
  border:1px solid rgba(191,181,255,.23);box-shadow:0 0 0 35px rgba(191,181,255,.035),0 0 0 75px rgba(191,181,255,.025);
}
.eyebrow {color:#c5bbff;text-transform:uppercase;letter-spacing:2.3px;font-size:.72rem;font-weight:800;margin-bottom:.8rem;}
.hero-copy {max-width:720px;color:#c4cce0;font-size:1.02rem;line-height:1.7;margin-top:.75rem;}
.hero-pills {display:flex;gap:9px;flex-wrap:wrap;margin-top:1.25rem;}
.pill {border:1px solid rgba(213,220,255,.2);background:rgba(9,14,27,.25);padding:6px 11px;border-radius:30px;color:#e2e7ff;font-size:.78rem;}
.section-kicker {color:#a99aff;font-size:.72rem;font-weight:800;letter-spacing:1.8px;text-transform:uppercase;margin-bottom:.2rem;}
.section-intro {color:var(--muted);font-size:.92rem;margin-top:-.35rem;margin-bottom:.8rem;}
.step-strip {display:flex;gap:8px;flex-wrap:wrap;margin:1rem 0 1.6rem;}
.step-chip {border:1px solid var(--line);background:rgba(20,31,52,.75);border-radius:11px;padding:9px 13px;color:#bdc8df;font-size:.78rem;}
.step-chip b {color:#b7aaff;margin-right:6px;}
.upload-panel {
  background:linear-gradient(145deg,rgba(24,37,63,.94),rgba(15,24,42,.96));
  border:1px solid rgba(143,128,240,.35);border-radius:20px;padding:1.15rem 1.25rem;
  box-shadow:0 12px 35px rgba(0,0,0,.16);
}
div[data-testid="stFileUploader"] {
  background:rgba(9,15,28,.48);border:1px dashed rgba(163,147,255,.58);
  border-radius:14px;padding:.65rem;
}
div[data-testid="stFileUploader"] section {background:transparent;}
.info-card,.model-card,.metric-card {
  background:linear-gradient(145deg,rgba(24,37,62,.96),rgba(16,25,43,.96));
  border:1px solid var(--line);border-radius:17px;padding:1.05rem 1.15rem;
  box-shadow:0 9px 28px rgba(0,0,0,.12);
}
.model-card {min-height:155px;border-top:2px solid rgba(163,147,255,.72);}
.card-label {color:#aebbd5;font-size:.72rem;font-weight:700;letter-spacing:1.1px;text-transform:uppercase;}
.card-value {font-family:'Manrope',sans-serif;color:#f4f5ff;font-size:1.35rem;font-weight:800;margin-top:.35rem;overflow-wrap:anywhere;}
.card-note {color:var(--muted);font-size:.82rem;margin-top:.25rem;}
.metric-card {min-height:105px;}
.metric-value {font-size:1.4rem;font-weight:800;color:#f5f3ff;margin-top:.25rem;}
div.stButton > button, div.stDownloadButton > button {
  min-height:2.75rem;border-radius:11px;border:1px solid rgba(177,163,255,.45);
  background:linear-gradient(105deg,#7967df,#477fbd);color:white;font-weight:700;
  box-shadow:0 7px 20px rgba(85,78,180,.18);transition:all .15s ease;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
  border-color:#d0c8ff;color:white;filter:brightness(1.1);transform:translateY(-1px);
}
.stTextArea textarea,.stSelectbox div[data-baseweb="select"] {
  background:#101a2d;color:var(--text);border-radius:10px;border-color:var(--line);
}
div[data-testid="stExpander"],div[data-testid="stDataFrame"] {
  border:1px solid var(--line);border-radius:13px;background:rgba(17,26,45,.65);
}
.stTabs [data-baseweb="tab-list"] {gap:8px;background:rgba(16,25,43,.8);padding:7px;border-radius:13px;}
.stTabs [data-baseweb="tab"] {border-radius:9px;color:#bdc8df;padding:8px 16px;}
.stTabs [aria-selected="true"] {background:#28345a;color:#fff;}
.stProgress > div > div > div > div {background:linear-gradient(90deg,#8a78ed,#62b9ed);}
section[data-testid="stSidebar"] {background:#0d1628;border-right:1px solid var(--line);}
section[data-testid="stSidebar"] * {color:var(--text);}
hr {border-color:var(--line);}
[data-testid="stAlert"] {border-radius:12px;}
.footer-note {text-align:center;color:#73829f;font-size:.78rem;padding-top:1rem;}
</style>
""", unsafe_allow_html=True)


def split_abstract(text):
    """Extract abstract and remove it from the paper body."""
    match = re.search(r"\babstract\b[\s:.\-\u2014\u2013]*", text, re.I)
    if not match:
        return None, text
    start = match.end()
    end = re.search(
        r"\b(?:[1I]\.?\s+)?introduction\b|\bkeywords?\b|\bindex terms\b",
        text[start:],
        re.I
    )
    if not end:
        return None, text
    abstract = text[start:start + end.start()].strip()
    if not 40 <= len(abstract.split()) <= 450:
        return None, text
    body = text[:match.start()] + " " + text[start + end.start():]
    return abstract, body


# -------------------- Session state --------------------
defaults = {
    "paper_text": "",
    "summaries": {},
    "times": {},
    "metrics": None,
    "section_results": {},
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -------------------- Sidebar identity and progress --------------------
with st.sidebar:
    st.markdown("## ◈ ResearchLens")
    st.caption("AI RESEARCH WORKSPACE")
    st.divider()
    st.markdown("**WORKFLOW**")
    st.markdown("01  ·  Upload paper")
    st.markdown("02  ·  Generate summaries")
    st.markdown("03  ·  Compare models")
    st.markdown("04  ·  Section summaries")
    st.markdown("05  ·  Evaluate models")
    st.markdown("06  ·  Download results")
    st.divider()
    if st.session_state.paper_text:
        st.success("Paper extracted")
        st.caption(st.session_state.get("paper_name", "Uploaded PDF"))
    else:
        st.info("Waiting for a PDF")
    if st.session_state.summaries:
        st.success("3 model summaries ready")
    if st.session_state.metrics is not None:
        st.success("Evaluation completed")
    st.divider()
    st.caption("TextRank  ·  T5  ·  Hybrid")


# -------------------- Hero --------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">◈ AI-powered academic workspace</div>
  <h1>Understand research.<br><span style="color:#b8adff">Faster and smarter.</span></h1>
  <div class="hero-copy">
    Turn complex research papers into clear summaries. Compare three summarization
    approaches and evaluate their performance in one workspace.
  </div>
  <div class="hero-pills">
    <span class="pill">TextRank</span><span class="pill">T5 Abstractive</span>
    <span class="pill">Proposed Hybrid</span><span class="pill">Model Evaluation</span>
  </div>
</div>
<div class="step-strip">
  <div class="step-chip"><b>01</b> Upload</div>
  <div class="step-chip"><b>02</b> Summarize</div>
  <div class="step-chip"><b>03</b> Compare</div>
  <div class="step-chip"><b>04</b> Evaluate</div>
  <div class="step-chip"><b>05</b> Export</div>
</div>
""", unsafe_allow_html=True)


# -------------------- 1. PDF upload --------------------
st.markdown('<div class="section-kicker">STEP 01</div>', unsafe_allow_html=True)
st.markdown("## Upload your research paper")
st.markdown('<div class="section-intro">Start by selecting a research paper in PDF format.</div>',
            unsafe_allow_html=True)
st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Drop your PDF here or browse files",
    type=["pdf"],
    help="Upload a research paper PDF."
)
if uploaded_file is not None:
    st.caption(f"Selected document: {uploaded_file.name}")
    if st.button("Extract PDF Text  →", type="primary", use_container_width=True):
        try:
            with st.spinner("Extracting text from your research paper..."):
                pages = extract_pages(uploaded_file.getvalue())
                paper_text = full_text(pages)
            st.session_state.paper_text = paper_text
            st.session_state.paper_name = uploaded_file.name
            st.session_state.summaries = {}
            st.session_state.times = {}
            st.session_state.metrics = None
            st.session_state.section_results = {}
            st.success("PDF text extracted successfully.")
        except PDFError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"PDF extraction failed: {error}")
st.markdown('</div>', unsafe_allow_html=True)


# -------------------- Continue after extraction --------------------
if st.session_state.paper_text:
    paper_text = st.session_state.paper_text
    paper_name = st.session_state.get("paper_name", "Uploaded PDF")
    st.markdown("")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.markdown(f'<div class="info-card"><div class="card-label">ACTIVE DOCUMENT</div><div class="card-value">📄 {paper_name}</div><div class="card-note">PDF successfully extracted</div></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="info-card"><div class="card-label">TEXT LENGTH</div><div class="card-value">{len(paper_text):,}</div><div class="card-note">Characters extracted</div></div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="info-card"><div class="card-label">PAGE CONTENT</div><div class="card-value">Ready</div><div class="card-note">Available for summarization</div></div>',
                    unsafe_allow_html=True)
    with st.expander("Preview extracted paper text"):
        st.text(paper_text)

    reference, body = split_abstract(paper_text)

    # -------------------- 2. Generate summaries --------------------
    st.markdown('<div class="section-kicker">STEP 02</div>', unsafe_allow_html=True)
    st.markdown("## Generate summaries")
    st.markdown('<div class="section-intro">Run the three models on the extracted paper.</div>',
                unsafe_allow_html=True)

    if st.button("✦  Generate all three summaries", type="primary", use_container_width=True):
        summaries = {}
        execution_times = {}
        progress = st.progress(0)
        try:
            with st.spinner("Generating TextRank summary..."):
                start = time.perf_counter()
                summaries["TextRank"] = textrank_summary(body, max_words=250)
                execution_times["TextRank"] = round(time.perf_counter() - start, 2)
            progress.progress(33)

            with st.spinner("Loading T5 and generating summary..."):
                start = time.perf_counter()
                summaries["T5"] = t5_summary(body)
                execution_times["T5"] = round(time.perf_counter() - start, 2)
            progress.progress(66)

            with st.spinner("Generating Proposed Hybrid summary..."):
                start = time.perf_counter()
                summaries["Hybrid (TextRank + T5)"] = hybrid_summary(body)
                execution_times["Hybrid (TextRank + T5)"] = round(time.perf_counter() - start, 2)
            progress.progress(100)

            st.session_state.summaries = summaries
            st.session_state.times = execution_times
            st.session_state.metrics = None
            st.session_state.section_results = {}
            st.success("All three summaries generated successfully.")
        except Exception as error:
            st.error(f"Summarization failed: {error}")

    # -------------------- 3. Model comparison --------------------
    if st.session_state.summaries:
        st.markdown('<div class="section-kicker">STEP 03</div>', unsafe_allow_html=True)
        st.markdown("## Compare model outputs")
        st.markdown('<div class="section-intro">Review each generated summary and its execution time.</div>',
                    unsafe_allow_html=True)

        model_items = list(st.session_state.summaries.items())
        model_cols = st.columns(3)
        for col, (model_name, summary) in zip(model_cols, model_items):
            with col:
                st.markdown(
                    f'<div class="model-card"><div class="card-label">MODEL OUTPUT</div>'
                    f'<div class="card-value">{model_name}</div>'
                    f'<div class="card-note">Execution time · {st.session_state.times[model_name]} seconds</div></div>',
                    unsafe_allow_html=True
                )
        summary_tabs = st.tabs([item[0] for item in model_items])
        for tab, (model_name, summary) in zip(summary_tabs, model_items):
            with tab:
                st.markdown(f"### {model_name} summary")
                st.write(summary)

        # -------------------- 4. Section-wise summarization --------------------
        st.markdown('<div class="section-kicker">STEP 04</div>', unsafe_allow_html=True)
        st.markdown("## Section-wise summarization")
        st.markdown('<div class="section-intro">Generate a summary for each detected paper section.</div>',
                    unsafe_allow_html=True)
        sections = extract_sections(body)
        if sections:
            selected_section_model = st.selectbox(
                "Choose model for section summaries",
                ["TextRank", "T5", "Hybrid (TextRank + T5)"]
            )
            if st.button("Generate section-wise summaries", use_container_width=True):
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
                    st.success("Section summaries generated.")
                except Exception as error:
                    st.error(f"Section summarization failed: {error}")

            if st.session_state.section_results:
                for name, summary in st.session_state.section_results.items():
                    with st.expander(name.title()):
                        st.write(summary)
        else:
            st.info("Automatic section headings were not detected in this PDF. Section-wise summaries are unavailable for this document.")

        # -------------------- 5. Model evaluation --------------------
        st.markdown('<div class="section-kicker">STEP 05</div>', unsafe_allow_html=True)
        st.markdown("## Evaluate model performance")
        st.markdown('<div class="section-intro">Compare summary quality with ROUGE, BLEU and BERTScore metrics.</div>',
                    unsafe_allow_html=True)
        if reference:
            st.info("The paper abstract is used as an approximate reference. It is not a human-written ground-truth summary.")
        reference_text = st.text_area(
            "Reference summary (detected abstract or enter your own)",
            value=reference or "",
            height=140
        )

        if st.button("Evaluate all models", use_container_width=True):
            if not reference_text.strip():
                st.warning("Please provide a reference summary.")
            else:
                evaluation_rows = []
                try:
                    for model_name, summary in st.session_state.summaries.items():
                        with st.spinner(f"Evaluating {model_name}..."):
                            scores = evaluate_summary(reference_text, summary)
                        evaluation_rows.append({
                            "Model": model_name,
                            **scores,
                            "Execution Time (seconds)": st.session_state.times[model_name]
                        })
                    st.session_state.metrics = pd.DataFrame(evaluation_rows)
                    st.success("Evaluation completed.")
                except Exception as error:
                    st.error(f"Evaluation failed: {error}")

        if st.session_state.metrics is not None:
            results = st.session_state.metrics
            st.markdown("### Evaluation results")
            st.dataframe(results, use_container_width=True, hide_index=True)

            st.markdown("### ROUGE and BLEU comparison")
            chart_data = results.set_index("Model")[["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU"]]
            st.bar_chart(chart_data)

            bert_columns = ["BERTScore Precision", "BERTScore Recall", "BERTScore F1"]
            if results[bert_columns].notna().any().any():
                st.markdown("### BERTScore comparison")
                st.bar_chart(results.set_index("Model")[bert_columns])

            st.markdown("### Execution time comparison")
            st.bar_chart(results.set_index("Model")[["Execution Time (seconds)"]])

        # -------------------- 6. Downloads --------------------
        st.markdown('<div class="section-kicker">STEP 06</div>', unsafe_allow_html=True)
        st.markdown("## Export your results")
        st.markdown('<div class="section-intro">Download the generated summaries and evaluation table.</div>',
                    unsafe_allow_html=True)
        summary_text = ""
        for model_name, summary in st.session_state.summaries.items():
            summary_text += f"\n\n{'=' * 50}\n{model_name} Summary\n{'=' * 50}\n\n{summary}\n"

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "↓  Download summaries (TXT)",
                data=summary_text,
                file_name="research_paper_summaries.txt",
                mime="text/plain",
                use_container_width=True
            )
        with d2:
            if st.session_state.metrics is not None:
                results = st.session_state.metrics
                st.download_button(
                    "↓  Download evaluation (CSV)",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="evaluation_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            else:
                st.button("Evaluation CSV available after evaluation", disabled=True, use_container_width=True)

st.markdown("---")
st.markdown('<div class="footer-note">RESEARCHLENS · AI RESEARCH PAPER SUMMARIZATION · TEXTRANK / T5 / HYBRID</div>',
            unsafe_allow_html=True)
