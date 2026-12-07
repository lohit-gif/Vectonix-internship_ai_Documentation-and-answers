# Milestone 1 Report: Core Ingestion, Page Tracking & Chunking

**Project:** AI Document Summarizer & Question Answering Tool  
**Milestone:** Milestone 1 — Document Upload, PDF/TXT Extraction, Page/Line Tracking, Metadata Management & Chunking

---

## 1. Objectives Achieved

1. **Modular Project Structure**: Built a clean, GitHub- and Render/Railway-ready Python codebase separating upload validation, PDF processing, TXT extraction, text cleaning, chunking, embeddings, vector databases, summarization, RAG Q&A, citations, SQLite persistence, evaluation, tests, and Streamlit UI.
2. **Architecture Blueprint**: Documented the full 10-stage RAG pipeline in [ARCHITECTURE.md](ARCHITECTURE.md).
3. **Upload & Validation (`src/pdf_processing/validator.py`)**:
   - Supports `.pdf` and `.txt` uploads.
   - Enforces file extension, max size (`50 MB` default), 0-byte empty file rejection, `%PDF-` magic header checks, and binary `.txt` rejection.
4. **PDF Extraction & Scanned-PDF Detection (`src/pdf_processing/pdf_reader.py`)**:
   - Extracts text page by page using `pypdf` / `PyPDF2`.
   - Preserves original 1-based physical `page_number` and `document_name`.
   - Skips empty/whitespace-only pages while logging `skipped_empty_pages` so page numbers on subsequent pages never shift.
   - Inspects page `/Resources -> /XObject -> /Image` entries when no text is extracted and raises `ScannedPDFError` with an explicit **OCR-required** message.
5. **TXT Extraction (`src/text_extraction/txt_reader.py`)**:
   - Supports UTF-8/UTF-16/CP1252/Latin-1 encodings.
   - Preserves `page_number = None` and tracks 1-based line ranges (`lines 1-N`) instead of inventing fake PDF page numbers.
6. **Intelligent Chunking (`src/chunking/`)**:
   - Implemented `RecursiveChunker`, `FixedSizeChunker`, and `SentenceChunker` with configurable `chunk_size` and `chunk_overlap`.
   - Every chunk preserves `document_id`, `document_name`, `page_number` (PDF) or `lines X-Y` (`line_start`/`line_end` for TXT), `chunk_id`, `extracted_text`, and `upload_date`.
   - Evaluated strategies in [CHUNKING_COMPARISON.md](CHUNKING_COMPARISON.md) and via `evaluate_chunking_strategies()`.
7. **Verification (`tests/`)**:
   - Executed automated tests covering single-page PDF, multi-page PDF, TXT file, empty PDF, corrupted PDF, PDF with empty pages, scanned PDF, large PDF (60 pages), page number preservation, chunk metadata preservation, and end-to-end RAG/DB/evaluation checks.

---

## 2. Metadata Contract

Every extracted unit and generated chunk conforms to the schema below:

| Field | PDF Value Example | TXT Value Example |
| :--- | :--- | :--- |
| `document_id` | `"doc_9f8a7b6c5d4e"` | `"doc_1a2b3c4d5e6f"` |
| `document_name` | `"annual_report.pdf"` | `"meeting_notes.txt"` |
| `page_number` | `4` (1-based integer) | `null` |
| `source_reference` | `"page 4"` | `"lines 12-27"` |
| `chunk_id` | `"doc_9f8a7b6c5d4e_p4_c6"` | `"doc_1a2b3c4d5e6f_l12_27_c1"` |
| `extracted_text` | `"Cleaned chunk text..."` | `"Cleaned chunk text..."` |
| `upload_date` | `"2026-12-07T04:46:45+00:00"` | `"2026-12-07T04:46:45+00:00"` |
