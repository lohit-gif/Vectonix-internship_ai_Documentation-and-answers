"""PDF text extraction module with page tracking and scanned-PDF detection."""

import io
from typing import Any, Callable

try:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError
except ImportError:  # Fallback to PyPDF2 when pypdf is not installed
    from PyPDF2 import PdfReader
    from PyPDF2.errors import PdfReadError

from src.exceptions import CorruptedFileError, EmptyPDFError, ScannedPDFError
from src.models import ExtractedUnit, ParsedDocument, ProcessingStatus, utc_now_iso
from src.text_extraction.cleaner import clean_text, is_text_empty


class PDFProcessor:
    """Extracts text page by page from PDFs while preserving page metadata."""

    def extract(
        self,
        raw_bytes: bytes,
        document_id: str,
        document_name: str,
        upload_date: str | None = None,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
    ) -> ParsedDocument:
        """Extract text from every page of a PDF and track original page numbers.

        Raises:
            CorruptedFileError: If the PDF stream cannot be parsed or is locked.
            ScannedPDFError: If the PDF contains embedded images with no text.
            EmptyPDFError: If the PDF has 0 pages or only blank pages.
        """
        timestamp = upload_date or utc_now_iso()
        reader = self._open_pdf(raw_bytes, document_name)
        total_pages = len(reader.pages)

        if total_pages == 0:
            raise EmptyPDFError(f"PDF '{document_name}' contains 0 pages.")

        doc_metadata = self._extract_document_metadata(reader)
        extracted_units: list[ExtractedUnit] = []
        skipped_empty_pages: list[int] = []
        pages_with_images = 0

        for page_number, page in enumerate(reader.pages, start=1):
            if status_callback:
                status_callback(
                    ProcessingStatus(
                        stage="extracting",
                        message=f"Extracting text from page {page_number} of {total_pages}...",
                        progress=page_number / total_pages,
                    )
                )

            if self._page_has_images(page):
                pages_with_images += 1

            raw_text = self._safe_extract_page_text(page, page_number, document_name)
            cleaned = clean_text(raw_text)

            if is_text_empty(cleaned):
                skipped_empty_pages.append(page_number)
                continue

            extracted_units.append(
                ExtractedUnit(
                    document_id=document_id,
                    document_name=document_name,
                    file_type="pdf",
                    page_number=page_number,
                    source_reference=f"page {page_number}",
                    extracted_text=cleaned,
                    upload_date=timestamp,
                    char_count=len(cleaned),
                    extra=dict(doc_metadata),
                )
            )

        # Distinguish scanned image-only PDFs from genuinely blank PDFs.
        if not extracted_units:
            if pages_with_images > 0:
                raise ScannedPDFError(
                    f"OCR required: '{document_name}' appears to be a scanned PDF "
                    f"({pages_with_images}/{total_pages} page(s) contain images with no "
                    "extractable text). Please run OCR before uploading."
                )
            raise EmptyPDFError(
                f"PDF '{document_name}' has {total_pages} page(s), but no extractable text was found."
            )

        warnings: list[str] = []
        if skipped_empty_pages:
            warnings.append(
                f"Skipped {len(skipped_empty_pages)} empty page(s): {skipped_empty_pages}"
            )

        return ParsedDocument(
            document_id=document_id,
            document_name=document_name,
            file_type="pdf",
            file_size_bytes=len(raw_bytes),
            upload_date=timestamp,
            total_pages=total_pages,
            non_empty_pages=len(extracted_units),
            skipped_empty_pages=skipped_empty_pages,
            units=extracted_units,
            is_scanned=False,
            ocr_required=False,
            warnings=warnings,
            document_metadata=doc_metadata,
        )

    @staticmethod
    def _open_pdf(raw_bytes: bytes, document_name: str) -> PdfReader:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
        except PdfReadError as exc:
            raise CorruptedFileError(
                f"Corrupted or unreadable PDF '{document_name}': {exc}"
            ) from exc
        except Exception as exc:
            raise CorruptedFileError(
                f"Failed to open PDF '{document_name}': {exc}"
            ) from exc

        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:
                raise CorruptedFileError(
                    f"Failed to decrypt PDF '{document_name}': {exc}"
                ) from exc
            if decrypted == 0:
                raise CorruptedFileError(
                    f"PDF '{document_name}' is password-protected and cannot be read."
                )
        return reader

    @staticmethod
    def _safe_extract_page_text(page: Any, page_number: int, document_name: str) -> str:
        try:
            return page.extract_text() or ""
        except Exception as exc:
            raise CorruptedFileError(
                f"Error reading page {page_number} of '{document_name}': {exc}"
            ) from exc

    @staticmethod
    def _page_has_images(page: Any) -> bool:
        """Inspect PDF page resources for embedded image XObjects."""
        try:
            resources = page.get("/Resources")
            if not resources:
                return False
            if hasattr(resources, "get_object"):
                resources = resources.get_object()
            xobjects = resources.get("/XObject") if hasattr(resources, "get") else None
            if not xobjects:
                return False
            if hasattr(xobjects, "get_object"):
                xobjects = xobjects.get_object()
            for obj in xobjects.values():
                resolved = obj.get_object() if hasattr(obj, "get_object") else obj
                if hasattr(resolved, "get") and resolved.get("/Subtype") == "/Image":
                    return True
        except Exception:
            return False
        return False

    @staticmethod
    def _extract_document_metadata(reader: PdfReader) -> dict[str, Any]:
        raw_meta = getattr(reader, "metadata", None)
        if not raw_meta:
            return {}
        cleaned: dict[str, Any] = {}
        for key, value in raw_meta.items():
            if value is None:
                continue
            norm_key = str(key).lstrip("/").lower()
            val_str = str(value).strip()
            if val_str:
                cleaned[norm_key] = val_str
        return cleaned
