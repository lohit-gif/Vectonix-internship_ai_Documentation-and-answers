"""Unified document extraction orchestrator for PDF and TXT uploads."""

from pathlib import Path
from typing import Any, Callable

from src.config import AppConfig
from src.models import ParsedDocument, ProcessingStatus, utc_now_iso
from src.pdf_processing.pdf_reader import PDFProcessor
from src.pdf_processing.validator import DocumentUploadValidator, UploadedPayload
from src.text_extraction.txt_reader import TXTExtractor


class DocumentExtractor:
    """Validates and extracts text from uploaded PDF or TXT documents."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.validator = DocumentUploadValidator(self.config)
        self.pdf_processor = PDFProcessor()
        self.txt_extractor = TXTExtractor()

    def extract_from_path(
        self,
        file_path: str | Path,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
    ) -> ParsedDocument:
        """Validate and extract text from a file path on disk."""
        if status_callback:
            status_callback(
                ProcessingStatus(
                    stage="validating",
                    message=f"Validating '{Path(file_path).name}'...",
                    progress=0.1,
                )
            )
        payload = self.validator.validate_from_path(file_path)
        return self._extract_payload(payload, status_callback=status_callback)

    def extract_from_uploaded_file(
        self,
        uploaded_file: Any,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
    ) -> ParsedDocument:
        """Validate and extract text from a Streamlit UploadedFile or stream."""
        name = getattr(uploaded_file, "name", "uploaded_document")
        if status_callback:
            status_callback(
                ProcessingStatus(
                    stage="validating",
                    message=f"Validating '{name}'...",
                    progress=0.1,
                )
            )
        payload = self.validator.validate_uploaded_file(uploaded_file)
        return self._extract_payload(payload, status_callback=status_callback)

    def extract_from_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
    ) -> ParsedDocument:
        """Validate and extract text from raw file bytes."""
        payload = self.validator.validate_bytes(filename=filename, raw_bytes=raw_bytes)
        return self._extract_payload(payload, status_callback=status_callback)

    def _extract_payload(
        self,
        payload: UploadedPayload,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
    ) -> ParsedDocument:
        upload_date = utc_now_iso()
        if payload.file_type == "pdf":
            return self.pdf_processor.extract(
                raw_bytes=payload.raw_bytes,
                document_id=payload.document_id,
                document_name=payload.document_name,
                upload_date=upload_date,
                status_callback=status_callback,
            )
        return self.txt_extractor.extract(
            raw_bytes=payload.raw_bytes,
            document_id=payload.document_id,
            document_name=payload.document_name,
            upload_date=upload_date,
            status_callback=status_callback,
        )
