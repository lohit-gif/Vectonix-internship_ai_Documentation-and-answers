"""Validation utilities for uploaded PDF and TXT documents."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import AppConfig
from src.exceptions import (
    CorruptedFileError,
    EmptyFileError,
    FileSizeLimitError,
    UnsupportedFileTypeError,
)


@dataclass(slots=True)
class UploadedPayload:
    """Normalized in-memory representation of a validated uploaded document."""

    document_id: str
    document_name: str
    file_type: str
    raw_bytes: bytes
    file_size_bytes: int


class DocumentUploadValidator:
    """Validates file type, file size, empty content, and file integrity."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()

    def validate_from_path(self, file_path: str | Path) -> UploadedPayload:
        """Read and validate a document from a local filesystem path."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")

        raw_bytes = path.read_bytes()
        return self.validate_bytes(filename=path.name, raw_bytes=raw_bytes)

    def validate_uploaded_file(self, uploaded_file: Any) -> UploadedPayload:
        """Read and validate a Streamlit UploadedFile or file-like object."""
        filename = getattr(uploaded_file, "name", "uploaded_document")
        if hasattr(uploaded_file, "getvalue"):
            raw_bytes = uploaded_file.getvalue()
        elif hasattr(uploaded_file, "read"):
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            raw_bytes = uploaded_file.read()
        else:
            raise UnsupportedFileTypeError("Unsupported file object supplied.")

        return self.validate_bytes(filename=filename, raw_bytes=raw_bytes)

    def validate_bytes(self, filename: str, raw_bytes: bytes) -> UploadedPayload:
        """Validate filename extension, size bounds, non-emptiness, and header."""
        clean_name = Path(filename).name
        extension = Path(clean_name).suffix.lower()

        if extension not in self.config.allowed_extensions:
            allowed = ", ".join(self.config.allowed_extensions)
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{extension or 'unknown'}' for '{clean_name}'. "
                f"Supported formats: {allowed}."
            )

        size_bytes = len(raw_bytes)
        if size_bytes == 0:
            raise EmptyFileError(
                f"The uploaded file '{clean_name}' is empty (0 bytes)."
            )

        if size_bytes > self.config.max_file_size_bytes:
            size_mb = size_bytes / (1024 * 1024)
            raise FileSizeLimitError(
                f"File '{clean_name}' ({size_mb:.2f} MB) exceeds the maximum allowed "
                f"size of {self.config.max_file_size_mb} MB."
            )

        if extension == ".pdf":
            self._validate_pdf_header(clean_name, raw_bytes)
            file_type = "pdf"
        else:
            self._validate_txt_bytes(clean_name, raw_bytes)
            file_type = "txt"

        # Deterministic content-based short document ID combined with filename.
        digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
        document_id = f"doc_{digest}"

        return UploadedPayload(
            document_id=document_id,
            document_name=clean_name,
            file_type=file_type,
            raw_bytes=raw_bytes,
            file_size_bytes=size_bytes,
        )

    @staticmethod
    def _validate_pdf_header(filename: str, raw_bytes: bytes) -> None:
        # Allow minor leading whitespace before %PDF- as seen in some generators.
        header_window = raw_bytes[:1024]
        if b"%PDF-" not in header_window:
            raise CorruptedFileError(
                f"Corrupted or invalid PDF file '{filename}': missing '%PDF-' header."
            )

    @staticmethod
    def _validate_txt_bytes(filename: str, raw_bytes: bytes) -> None:
        # Reject binary blobs disguised with a .txt extension.
        if b"\x00" in raw_bytes and not (
            raw_bytes.startswith(b"\xff\xfe") or raw_bytes.startswith(b"\xfe\xff")
        ):
            raise CorruptedFileError(
                f"File '{filename}' contains binary data and is not a valid plain text file."
            )
