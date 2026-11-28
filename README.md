# AI Research Paper Summarization and Model Comparison

## Live Demo

**Live Application:** [AI Research Paper Summarization](https://ai-research-paper-summarization-dcydjyxjzdbez4bqqtr8sz.streamlit.app/)


Click the link above to access the deployed application and upload a research paper PDF to generate and compare summaries using TextRank, T5, and the proposed Hybrid model.
An AI-based research paper summarization system that extracts content from PDF research papers, generates summaries using TextRank, T5, and a proposed Hybrid approach, and compares their performance using evaluation metrics.

The application provides a user-friendly Streamlit dashboard for uploading research papers, generating summaries, comparing models, and visualizing evaluation results.

## Features

- Upload research papers in PDF format.
- Extract text from uploaded PDF documents.
- Generate full-document summaries.
- Generate section-wise summaries.
- Compare three summarization approaches:
  - **TextRank:** Extractive summarization.
  - **T5:** Abstractive summarization.
  - **Hybrid:** Combines TextRank and T5.
- Evaluate summaries using:
  - ROUGE-1
  - ROUGE-2
  - ROUGE-L
  - BLEU
  - BERTScore Precision, Recall, and F1
- Measure execution time for each model.
- Visualize model performance through graphs.
- Download generated summaries and evaluation results.

## Application Screenshots

The application provides an interactive dashboard for research paper summarization and model comparison.

![Research Paper Summarization Dashboard](screenshots/dashboard.png)

## Demo Video

Watch the project demonstration:

[View Project Demo](YOUR_VIDEO_LINK)

## Models and Methodology

### 1. TextRank

An extractive summarization approach that identifies important sentences from the research paper using sentence similarity and ranking.

### 2. T5

An abstractive summarization approach using a pretrained Transformer model to generate concise summaries.

### 3. Proposed Hybrid Model

Combines TextRank and T5. TextRank first identifies important sentences, and T5 generates the final summary from the selected content.

## Technologies Used

- Python
- Streamlit
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- NumPy
- PyMuPDF
- ROUGE
- SacreBLEU
- BERTScore
- Pandas

## Project Structure

```text
AI-Research-Paper-Summarization/
│
├── app.py
├── pdf_processor.py
├── requirements.txt
├── README.md
├── LICENSE
│
├── summarization/
│   ├── chunking.py
│   ├── textrank.py
│   ├── t5.py
│   ├── hybrid.py
│   ├── sections.py
│   └── metrics.py
│
├── results/
│   └── .gitkeep
│
├── screenshots/
│   └── dashboard.png
│
└── sample_papers/
    └── README.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/24A31A4627/AI-Research-Paper-Summarization.git
cd AI-Research-Paper-Summarization
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Evaluation

The three summarization approaches are compared using ROUGE, BLEU, BERTScore, and execution time.

Evaluation metrics measure the similarity between a generated summary and a reference summary. The reference may be the paper's abstract or a separately supplied reference summary.

**Note:** When the paper abstract is used as the reference, the evaluation is an approximation and should not be interpreted as human-ground-truth evaluation.

## Project Objective

The objective is to develop and evaluate a research paper summarization system and investigate whether the proposed Hybrid approach provides improvements over the individual TextRank and T5 approaches.

Performance improvements are determined by experimental results rather than assumed in advance.

## License

This project is licensed under the MIT License.
