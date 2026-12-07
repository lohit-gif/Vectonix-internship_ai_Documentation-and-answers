# System Architecture Blueprint

## 1. End-to-End RAG Workflow Diagram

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

### Text Flow Overview

```text
User Upload (PDF / TXT)
  -> Document Parser (Validator: type, size, header, empty/corrupt checks)
  -> Text Extraction (PDFProcessor page-by-page + OCR detection | TXTExtractor line ranges)
  -> Text Cleaning (line endings, hyphenation repair, whitespace normalization)
  -> Text Chunking (Recursive / Fixed-Size / Sentence with overlap & metadata)
  -> Embedding Generation (SentenceTransformers all-MiniLM-L6-v2 / LocalHash fallback)
  -> Vector Database (ChromaDB / FAISS / NumPy) + SQLite Metadata Store
  -> Semantic Retrieval (Top-K cosine similarity search, optional document_id filter)
  -> Question Answering (Grounded extractive synthesis or optional LLM synthesis)
  -> Citation Generation (Formatted [n] citations with page numbers or TXT line ranges)
```

---

## 2. Component-by-Component Explanation

### 2.1 User Upload & Validation (`src/pdf_processing/validator.py`)
- Accepts `.pdf` and `.txt` files via Streamlit `UploadedFile`, filesystem paths, or raw `bytes`.
- Validates file extensions, enforces `MAX_FILE_SIZE_MB` (default 50 MB), rejects 0-byte files, verifies `%PDF-` magic headers for PDFs, and blocks binary files masquerading as `.txt`.
- Assigns a deterministic SHA-256-derived `document_id` (e.g., `doc_a1b2c3d4e5f6`).

### 2.2 Document Parser & Text Extraction (`src/pdf_processing/pdf_reader.py`, `src/text_extraction/`)
- **PDF Extraction (`PDFProcessor`)**: Uses `pypdf` / `PyPDF2` to iterate every page (`1..total_pages`). Preserves original physical `page_number` even when intermediate blank pages are skipped. Inspects `/Resources -> /XObject -> /Subtype == /Image` to distinguish **scanned image-only PDFs** (raising `ScannedPDFError` with an OCR-required message) from blank PDFs (`EmptyPDFError`).
- **TXT Extraction (`TXTExtractor`)**: Decodes UTF-8/UTF-16/CP1252/Latin-1 text and tracks 1-based line ranges (`lines 1-N`) instead of inventing fake PDF page numbers.
- **Unified Orchestrator (`DocumentExtractor`)**: Dispatches `.pdf` and `.txt` files, attaches ISO-8601 `upload_date`, and emits `ProcessingStatus` updates for UI progress bars.

### 2.3 Text Cleaning (`src/text_extraction/cleaner.py`)
- Normalizes `\r\n` and `\r` to `\n`, strips non-printable control bytes, rejoins hyphenated line breaks (`word-\nwrap` -> `wordwrap` for PDFs), and collapses excessive blank lines.

### 2.4 Text Chunking (`src/chunking/`)
- Splits each `ExtractedUnit` into overlapping `TextChunk` records using configurable `chunk_size` and `chunk_overlap`.
- Preserves `document_id`, `document_name`, `page_number` (PDF) or `line_start`/`line_end` (`lines X-Y` for TXT), `chunk_id`, `extracted_text`, and `upload_date`.

### 2.5 Embedding Generation (`src/embeddings/embedder.py`)
- Generates 384-dimensional L2-normalized dense embeddings via `SentenceTransformer("all-MiniLM-L6-v2")` when installed, with a deterministic `LocalHashEmbedder` NumPy fallback for offline environments.

### 2.6 Vector Database & Metadata Persistence (`src/vector_store/`, `src/database/`)
- **Vector Store (`ChromaVectorStore`, `FAISSVectorStore`, `NumpyVectorStore`)**: Stores embeddings alongside primitive chunk metadata and supports cosine similarity search filtered by `document_id`.
- **SQLite Database (`DatabaseManager`)**: Persists `documents`, `chunks`, and `qa_history` tables in `data/metadata.db`.

### 2.7 Semantic Retrieval, Question Answering & Summarization (`src/rag/`, `src/summarization/`)
- **Retrieval**: Embeds the user's question and fetches Top-K most relevant chunks.
- **Question Answering**: Ranks candidate sentences by query term overlap + retrieval similarity (or calls an optional LLM via `OPENAI_API_KEY`) to produce grounded answers with inline `[1]`, `[2]` citations.
- **Summarization (`DocumentSummarizer`)**: Generates an overview and key bullet points via TF-IDF + positional sentence scoring (or optional LLM overview), preserving source page/line references.

### 2.8 Citation Generation & Evaluation (`src/citations/`, `src/evaluation/`)
- **Citations (`CitationGenerator`)**: Deduplicates retrieved chunks, creates numbered `Citation` records with snippets and similarity scores, and renders readable source references (`page 4` or `lines 12-28`).
- **Evaluation (`RAGEvaluator`)**: Computes Recall@K, MRR, groundedness score, and citation counts.
