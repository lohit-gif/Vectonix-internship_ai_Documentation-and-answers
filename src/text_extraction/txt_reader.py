"""Plain text (.txt) extraction with line-range source tracking."""

from typing import Callable

from src.exceptions import CorruptedFileError, EmptyFileError
from src.models import ExtractedUnit, ParsedDocument, ProcessingStatus, utc_now_iso
from src.text_extraction.cleaner import clean_text, is_text_empty


class TXTExtractor:
    """Extracts text from .txt documents while tracking 1-based line ranges."""

    SUPPORTED_ENCODINGS = ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1")

    def extract(
        self,
        raw_bytes: bytes,
        document_id: str,
        document_name: str,
        upload_date: str | None = None,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
    ) -> ParsedDocument:
        """Decode and clean a TXT file, preserving exact line-range metadata.

        TXT documents do not have physical PDF pages, so `page_number` stays
        `None` and `source_reference` is set to `"lines 1-N"`.
        """
        timestamp = upload_date or utc_now_iso()
        if status_callback:
            status_callback(
                ProcessingStatus(
                    stage="extracting",
                    message=f"Decoding text document '{document_name}'...",
                    progress=0.5,
                )
            )

        decoded = self._decode_bytes(raw_bytes, document_name)
        normalized = decoded.replace("\r\n", "\n").replace("\r", "\n")

        if is_text_empty(normalized):
            raise EmptyFileError(
                f"Text file '{document_name}' contains only whitespace or no readable text."
            )

        # Preserve original line count for accurate line-range references.
        lines = normalized.split("\n")
        total_lines = len(lines)
        cleaned = clean_text(normalized, fix_hyphenation=False)

        unit = ExtractedUnit(
            document_id=document_id,
            document_name=document_name,
            file_type="txt",
            page_number=None,
            line_start=1,
            line_end=total_lines,
            source_reference=f"lines 1-{total_lines}",
            extracted_text=cleaned,
            upload_date=timestamp,
            char_count=len(cleaned),
            extra={"total_lines": total_lines},
        )

        if status_callback:
            status_callback(
                ProcessingStatus(
                    stage="extracting",
                    message=f"Extracted {total_lines} lines from '{document_name}'.",
                    progress=1.0,
                )
            )

        return ParsedDocument(
            document_id=document_id,
            document_name=document_name,
            file_type="txt",
            file_size_bytes=len(raw_bytes),
            upload_date=timestamp,
            total_pages=0,
            non_empty_pages=0,
            skipped_empty_pages=[],
            units=[unit],
            document_metadata={"total_lines": total_lines},
        )

    def _decode_bytes(self, raw_bytes: bytes, document_name: str) -> str:
        for encoding in self.SUPPORTED_ENCODINGS:
            try:
                return raw_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise CorruptedFileError(
            f"Unable to decode '{document_name}' as text using standard encodings."
        )
