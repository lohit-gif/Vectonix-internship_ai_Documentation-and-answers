"""Custom exceptions for document upload, parsing, chunking, and RAG."""


class DocumentToolError(Exception):
    """Base exception for the AI Document Summarizer & QA Tool."""


class DocumentUploadError(DocumentToolError):
    """Base error raised when an uploaded file fails validation."""


class UnsupportedFileTypeError(DocumentUploadError):
    """Raised when the uploaded file extension or content type is unsupported."""


class FileSizeLimitError(DocumentUploadError):
    """Raised when an uploaded file exceeds the configured size limit."""


class EmptyFileError(DocumentUploadError):
    """Raised when an uploaded file has 0 bytes or contains no readable content."""


class CorruptedFileError(DocumentUploadError):
    """Raised when a PDF or TXT file cannot be decoded or is malformed."""


class PDFExtractionError(DocumentToolError):
    """Base error raised during PDF page extraction."""


class EmptyPDFError(EmptyFileError, PDFExtractionError):
    """Raised when a PDF has zero pages or all pages contain no text."""


class ScannedPDFError(PDFExtractionError):
    """Raised when a PDF contains images but no extractable text (OCR needed)."""

    DEFAULT_MESSAGE = (
        "OCR required: This PDF appears to be a scanned or image-only document "
        "with no extractable text. Please run OCR (e.g., Tesseract) before uploading."
    )

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.DEFAULT_MESSAGE)


class ChunkingError(DocumentToolError):
    """Raised when chunking configuration or execution fails."""


class EmbeddingError(DocumentToolError):
    """Raised when embedding model loading or vector generation fails."""


class VectorStoreError(DocumentToolError):
    """Raised when vector storage or retrieval fails."""


class SummarizationError(DocumentToolError):
    """Raised when document summarization fails or has invalid input."""
