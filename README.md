# AI Document Summarizer & Question Answering Tool

> **Live App (Streamlit Community Cloud):** [https://vectonix-internshipaidocumentation-and-answers-s4nvqetf6wweub7.streamlit.app/](https://vectonix-internshipaidocumentation-and-answers-s4nvqetf6wweub7.streamlit.app/)  
> **GitHub Repository:** [https://github.com/lohit-gif/Vectonix-internship_ai_Documentation-and-answers](https://github.com/lohit-gif/Vectonix-internship_ai_Documentation-and-answers)

An end-to-end Retrieval-Augmented Generation (RAG) web application and Python pipeline for uploading **PDF** and **TXT** documents, tracking exact page numbers and line ranges, generating multi-tier **Executive Summaries** and **Key Takeaways**, and answering questions with **verifiable citations** and **refusal safety**.

---

## Problem Statement

Researchers, students, and analysts regularly work with lengthy technical PDFs and plain-text documentation, where manual reading is slow and standard LLM chat interfaces often hallucinate facts, lose track of page numbers, or fabricate citations.

## Project Objectives

1. Extract text reliably from **PDF** (page-by-page with scanned-PDF OCR detection) and **TXT** (line-range tracking) files.
2. Chunk documents intelligently while preserving `document_id`, `document_name`, `page_number` / `lines X-Y`, `chunk_id`, `extracted_text`, and `upload_date`.
3. Generate dense vector embeddings and manage persistent semantic search in **ChromaDB** (with **FAISS** and **NumPy** alternatives), preventing duplicate indexing and cross-document mixing.
4. Provide an extractive-first **Multi-Tier Summarizer** (TextRank, TF-IDF, and Hierarchical Map-Reduce for long documents) alongside an optional configurable LLM path.
5. Answer user questions strictly from retrieved context, refuse unsupported/unrelated/ambiguous queries, and display highlighted source passages in a dedicated **Citation Viewer**.

---

## Key Features

- **Validated Document Ingestion:** `.pdf` & `.txt` support, size limits, 0-byte/empty checks, `%PDF-` header validation, binary-TXT rejection, and image-only **Scanned PDF OCR-required detection**.
- **Exact Source Tracking:** 1-based physical `page_number` for PDFs (surviving skipped blank pages) and 1-based `lines X-Y` references for TXT files.
- **Three Chunking Strategies:** `RecursiveChunker` (recommended default), `FixedSizeChunker`, and `SentenceChunker`, plus live quantitative benchmarking.
- **Embeddings & Vector Store Management:** Mini-batch `SentenceTransformers` (`all-MiniLM-L6-v2`) with offline `LocalHashEmbedder` fallback; `VectorDBManager` wrapping ChromaDB/FAISS/NumPy with duplicate prevention, isolation, and deletion.
- **Multi-Tier Summarization:** 6-section grounded **Executive Summary** + deduplicated **Key Takeaways**, automatically scaling to **Hierarchical Map-Reduce** on long documents.
- **Grounded Q&A, Follow-ups & Refusal Safety:** Multi-turn follow-up resolution (`QuestionProcessor`), bounded `ContextBuilder`, configurable env-based LLM integration with transparent extractive fallback, and strict refusal on insufficient evidence.
- **8-Section Streamlit UI:** Home Dashboard, Document Upload, Document Summary, Key Takeaways, Ask AI, Citation Viewer (with `<mark>` keyword highlighting), Document History, and About Project.

---

## Technology Stack

- **Language:** Python 3.11+ (verified on Python 3.12.7)
- **PDF & Text Parsing:** `pypdf` / `PyPDF2`
- **NLP, Embeddings & Summarization:** `sentence-transformers` (`all-MiniLM-L6-v2`), `numpy`, TextRank, TF-IDF, ROUGE-1/2/L
- **Vector Databases:** `chromadb` (persistent), `faiss-cpu` (alternative), `NumpyVectorStore` (fallback)
- **Metadata & Audit Storage:** SQLite (`sqlite3`)
- **Frontend UI:** Streamlit + custom CSS (`assets/styles.css`)
- **Deployment:** Docker, Render (`render.yaml`), Railway (`railway.json`, `Procfile`)

---

## System Architecture & Workflow

```mermaid
flowchart LR
    A[User Upload] --> B[Document Parser]
    B --> C[Text Extraction]
    C --> D[Text Cleaning]
    D --> E[Text Chunking]
    E --> F[Embedding Generation]
    F --> G[Vector Database]
    G --> H[Semantic Retrieval]
    H --> I[Question Answering]
    I --> J[Citation Generation]
```

**QA Flow:**
`User Question → Question Processing (Follow-up & Ambiguity Check) → Query Embedding → Semantic Search → Relevant Chunk Retrieval → Context Construction → Grounded Answer / Refusal → Citation Generation → Highlighted Citation Viewer`

---

## Project Folder Structure

```text
.
├── app.py                              # 8-section Streamlit web application
├── main.py                             # CLI runner for ingestion, benchmarking, summary & QA
├── Dockerfile                          # Production container with persistent /data mount
├── render.yaml                         # Render web service + 1GB persistent disk config
├── railway.json                        # Railway deployment config
├── Procfile                            # Process start command
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template
├── .gitignore                          # Excludes .env, data/, caches
├── .streamlit/config.toml              # Streamlit server & theme settings
├── assets/
│   ├── styles.css                      # Custom UI cards, badges & citation highlighting
│   └── architecture_banner.svg         # Project header banner
├── benchmarks/
│   ├── download_papers.py              # Downloads the 5 public arXiv benchmark PDFs
│   ├── five_paper_benchmark.json       # 5-paper, 20-question ground-truth benchmark
│   ├── run_evaluation.py               # Automated ROUGE, Retrieval & QA evaluation script
│   ├── evaluation_results.json         # Measured benchmark output JSON
│   └── papers/                         # 5 public arXiv PDFs (89 total pages)
├── docs/
│   ├── ARCHITECTURE.md                 # Detailed RAG architecture blueprint
│   ├── CHUNKING_COMPARISON.md          # Chunking strategy evaluation & benchmark
│   ├── DEPLOYMENT_GUIDE.md             # Step-by-step Render & Railway deployment guide
│   ├── DEMO_SCRIPT.md                  # 10-step demonstration video checklist & script
│   ├── MILESTONE_1_REPORT.md           # Milestone 1 deliverable report
│   ├── MILESTONE_2_REPORT.md           # Milestone 2 deliverable report
│   ├── MILESTONE_3_REPORT.md           # Milestone 3 deliverable report
│   └── MILESTONE_4_REPORT.md           # Milestone 4 5-paper evaluation report
├── src/
│   ├── config.py                       # Environment-driven AppConfig
│   ├── exceptions.py                   # Typed upload, PDF, OCR, embedding & RAG exceptions
│   ├── models.py                       # Shared dataclasses (ParsedDocument, TextChunk, Citation, etc.)
│   ├── pdf_processing/                 # Upload validation & page-by-page PDF reader + OCR check
│   ├── text_extraction/                # Text cleaner, TXT line-range reader & unified extractor
│   ├── chunking/                       # Recursive, Fixed-Size, Sentence chunkers & benchmark
│   ├── embeddings/                     # Batched SentenceTransformers + LocalHash fallback
│   ├── vector_store/                   # ChromaDB, FAISS, NumPy stores + VectorDBManager
│   ├── summarization/                  # Multi-tier TextRank, TF-IDF & Map-Reduce summarizer
│   ├── citations/                      # CitationGenerator & <mark> passage highlighter
│   ├── rag/                            # QuestionProcessor, ContextBuilder, Retriever, QAEngine & Pipeline
│   ├── database/                       # SQLite DatabaseManager (docs, chunks, QA history, stats)
│   └── evaluation/                     # ROUGE-1/2/L, Precision@K, Recall@K, MRR & Groundedness
└── tests/
    ├── conftest.py                     # Real PDF, scanned PDF & TXT test fixtures
    ├── test_document_ingestion.py      # Milestone 1 ingestion & error tests
    ├── test_chunking_and_metadata.py   # Milestone 1 chunking & metadata tests
    ├── test_rag_pipeline.py            # End-to-end pipeline, DB & CLI tests
    ├── test_milestone2.py              # Milestone 2 embedding, VectorDB & summary tests
    ├── test_milestone3.py              # Milestone 3 QA, follow-up, citation & refusal tests
    └── test_milestone4.py              # Milestone 4 ROUGE, Precision@K & benchmark tests
```

---

## Installation & Local Execution

### 1. Setup Virtual Environment & Install Requirements

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Environment Variable Configuration

Copy `.env.example` to `.env` (never commit `.env` or hardcode API keys):

```env
LLM_PROVIDER=auto              # Set to 'none' to force offline extractive fallback
LLM_API_BASE=https://api.openai.com/v1
OPENAI_API_KEY=                # Optional; leave blank for offline extractive QA & summaries
OPENAI_MODEL=gpt-4o-mini
VECTOR_STORE_BACKEND=auto      # auto | chromadb | faiss | numpy
CHROMA_PERSIST_DIR=data/chroma_db
SQLITE_DB_PATH=data/metadata.db
MAX_FILE_SIZE_MB=50
```

### 3. Run the Streamlit Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 4. Run via CLI or Re-Run the 5-Paper Evaluation

```bash
# CLI single-document run
python main.py path/to/document.pdf --summarize --benchmark-chunking --question "What is the main objective?"

# Five-paper Milestone 4 evaluation
python -m benchmarks.download_papers
python -m benchmarks.run_evaluation

# Run full test suite
python -m unittest discover -s tests -v
```

---

## Application Usage Guide

1. **Home Dashboard:** Review uploaded document counts, chunk totals, active backends, and recent activity.
2. **Document Upload:** Upload `.pdf` or `.txt` files, view progress, inspect extracted pages/line ranges, and compare chunking strategies.
3. **Document Summary & Key Takeaways:** Choose **TextRank**, **TF-IDF**, or optional **Generative LLM** to produce a 6-part Executive Summary and deduplicated Key Takeaways.
4. **Ask AI:** Ask questions or follow-ups scoped to one document or all documents; unsupported questions trigger a safe refusal.
5. **Citation Viewer:** Inspect exact source documents, page numbers (or TXT line ranges), and keyword-highlighted passages.
6. **Document History:** Audit Q&A groundedness or delete documents from SQLite and the vector index.

---

## Evaluation Methodology & Actual Benchmark Results

Evaluated across **5 publicly available arXiv papers** (`Attention Is All You Need`, `BERT`, `DPR`, `LoRA`, `RAG` — **89 PDF pages, 504 chunks, 20 questions** including 15 answerable and 5 unsupported refusal prompts) using `local_hash` embeddings, `NumpyVectorStore`, `top_k=4`, and offline extractive mode:

| Metric Group | Metric | Measured Result |
| :--- | :--- | :---: |
| **Retrieval (`k=4`)** | Precision@4 | **0.3167** |
| **Retrieval (`k=4`)** | Recall@4 | **0.8000** |
| **Retrieval (`k=4`)** | Mean Reciprocal Rank (MRR) | **0.9667** |
| **Retrieval (`k=4`)** | Retrieval Relevance | **0.4585** |
| **QA** | Groundedness | **1.0000** |
| **QA** | Citation Accuracy | **0.6000** |
| **QA** | Answer Token F1 | **0.3124** |
| **QA** | Unsupported-Answer Refusal Accuracy | **0.8000** (4 / 5) |
| **Summarization** | ROUGE-1 / ROUGE-2 / ROUGE-L (F1) | **0.3509 / 0.1850 / 0.2242** |
| **Summarization** | Content Coverage / Factual Consistency | **0.4897 / 0.9926** |

Full per-paper breakdowns, retrieved passages, and human evaluation observations are in [docs/MILESTONE_4_REPORT.md](docs/MILESTONE_4_REPORT.md).

---

## Cloud Deployment (Render & Railway)

Full step-by-step instructions (GitHub push, Render Web Service + Persistent Disk `/data`, environment variables, Railway alternative, and public URL health checks) are documented in [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md).

---

## Future Enhancements

- Built-in OCR pipeline (e.g., Tesseract / PaddleOCR) for automatic ingestion of scanned image-only PDFs.
- Hybrid BM25 + dense vector reciprocal rank fusion (RRF) for exact table/keyword queries alongside semantic paraphrase matching.
- Multi-user authentication and per-user document namespaces.
- Automated batch evaluation UI tab allowing users to upload custom QA benchmark JSONs.
