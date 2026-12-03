# Milestone 1: PDF Parser with Page Tracking

A clean, modular Python PDF parser that extracts text page by page, skips empty pages, and preserves 1-based physical page metadata for downstream Retrieval-Augmented Generation (RAG) pipelines.

## Folder Structure

```text
.
├── main.py                     # CLI entry point to parse a PDF and inspect or export JSON
├── requirements.txt            # Python package dependencies
├── README.md                   # Documentation, structure overview, and usage guide
├── src/
│   ├── __init__.py             # Marks src as a Python package
│   └── pdf_parser/
│       ├── __init__.py         # Public API exports for the pdf_parser package
│       ├── exceptions.py       # Domain-specific exceptions for missing/invalid/locked PDFs
│       ├── models.py           # RAG-ready dataclasses (PageMetadata, ExtractedPage, ParsedDocument)
│       ├── text_utils.py       # Text cleaning and empty-page detection helpers
│       └── parser.py           # Core PDFParser class with page tracking and metadata extraction
└── tests/
    ├── __init__.py             # Marks tests as a Python package
    └── test_pdf_parser.py      # Unit and integration tests for page tracking & empty-page filtering
```

## File Responsibilities

- **`main.py`**: Command-line runner that parses a target PDF, supports exporting full `ParsedDocument` JSON or flat `--rag-records`, and reports clear errors on invalid input.
- **`requirements.txt`**: Lists runtime dependencies (`PyPDF2>=3.0.0`).
- **`src/pdf_parser/__init__.py`**: Exposes the clean public interface (`PDFParser`, data models, exceptions, and text helpers).
- **`src/pdf_parser/exceptions.py`**: Defines `PDFParserError`, `PDFNotFoundError`, `InvalidPDFError`, and `PDFReadError` for predictable error handling.
- **`src/pdf_parser/models.py`**: Defines structured dataclasses:
  - `PageMetadata`: Stores `source`, `file_name`, `page_number` (1-based), `total_pages`, `char_count`, and `extra` document metadata.
  - `ExtractedPage`: Pairs extracted `text` with its `PageMetadata`.
  - `ParsedDocument`: Aggregates all non-empty pages, `skipped_empty_pages`, and exposes `to_rag_records()` / `to_dict()`.
- **`src/pdf_parser/text_utils.py`**: Implements `clean_text()` (line-ending normalization and whitespace cleanup) and `is_page_empty()`.
- **`src/pdf_parser/parser.py`**: Implements `PDFParser.parse()` and `PDFParser.parse_to_rag_records()`, validating files, reading every page, skipping empty/whitespace-only pages, and preserving accurate physical page numbers.
- **`tests/test_pdf_parser.py`**: Automated test suite covering multi-page extraction, skipping blank/whitespace pages while keeping true page numbers, RAG record serialization, and error cases.

## Usage

### Python API

```python
from src.pdf_parser import PDFParser

parser = PDFParser()
document = parser.parse("path/to/document.pdf")

for page in document.pages:
    print(page.page_number, page.metadata.file_name, len(page.text))

# Flat records ready for chunking, embeddings, and vector DB ingestion:
rag_records = document.to_rag_records()
```

### CLI

```bash
python main.py path/to/document.pdf
python main.py path/to/document.pdf --rag-records -o output/parsed.json
```

### RAG Output Schema (`to_rag_records()`)

```json
[
  {
    "text": "Extracted text from page 1...",
    "metadata": {
      "source": "D:/docs/sample.pdf",
      "file_name": "sample.pdf",
      "page_number": 1,
      "total_pages": 4,
      "char_count": 31,
      "extra": {
        "title": "Sample Document"
      }
    }
  }
]
```

Notice that if page 2 is empty, page 3 still retains `"page_number": 3` so citations and source links in the RAG system remain exact.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
