"""Tests for document upload validation, PDF extraction, TXT extraction, and OCR checks."""

import io
import tempfile
import unittest
from pathlib import Path

from src.config import AppConfig
from src.exceptions import (
    CorruptedFileError,
    EmptyFileError,
    EmptyPDFError,
    FileSizeLimitError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)
from src.models import ProcessingStatus
from src.text_extraction import DocumentExtractor
from tests.conftest import create_pdf_file


class _MockUploadedFile(io.BytesIO):
    """Minimal Streamlit UploadedFile stand-in for testing."""

    def __init__(self, name: str, data: bytes) -> None:
        super().__init__(data)
        self.name = name


class TestDocumentIngestion(unittest.TestCase):
    """Covers single-page, multi-page, TXT, empty, corrupted, scanned, and large PDFs."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.extractor = DocumentExtractor()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_single_page_pdf(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "single.pdf",
            page_specs=[["Single page executive summary for Milestone 1."]],
        )
        statuses: list[ProcessingStatus] = []
        parsed = self.extractor.extract_from_path(pdf_path, status_callback=statuses.append)

        self.assertEqual(parsed.document_name, "single.pdf")
        self.assertEqual(parsed.file_type, "pdf")
        self.assertEqual(parsed.total_pages, 1)
        self.assertEqual(parsed.non_empty_pages, 1)
        self.assertEqual(parsed.units[0].page_number, 1)
        self.assertEqual(parsed.units[0].source_reference, "page 1")
        self.assertTrue(parsed.units[0].document_id.startswith("doc_"))
        self.assertTrue(parsed.units[0].upload_date)
        self.assertGreater(len(statuses), 0)

    def test_multipage_pdf_and_page_number_preservation(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "multi.pdf",
            page_specs=[
                ["Page 1: Introduction to RAG architecture."],
                ["Page 2: Embedding generation details."],
                ["Page 3: Vector database retrieval and citations."],
            ],
        )
        parsed = self.extractor.extract_from_path(pdf_path)

        self.assertEqual(parsed.total_pages, 3)
        self.assertEqual(parsed.non_empty_pages, 3)
        self.assertEqual([u.page_number for u in parsed.units], [1, 2, 3])
        self.assertEqual(
            [u.source_reference for u in parsed.units],
            ["page 1", "page 2", "page 3"],
        )

    def test_pdf_with_empty_pages_preserves_original_page_numbers(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "sparse.pdf",
            page_specs=[
                ["Page one has valid content."],
                None,  # Empty page 2
                ["   ", "\t"],  # Whitespace-only page 3
                ["Page four retains page number 4."],
            ],
        )
        parsed = self.extractor.extract_from_path(pdf_path)

        self.assertEqual(parsed.total_pages, 4)
        self.assertEqual(parsed.non_empty_pages, 2)
        self.assertEqual(parsed.skipped_empty_pages, [2, 3])
        self.assertEqual([u.page_number for u in parsed.units], [1, 4])
        self.assertEqual([u.source_reference for u in parsed.units], ["page 1", "page 4"])

    def test_txt_file_uses_line_ranges_not_fake_pages(self) -> None:
        txt_path = self.tmp_path / "notes.txt"
        txt_path.write_text(
            "Line one: overview.\nLine two: chunking.\nLine three: citations.",
            encoding="utf-8",
        )
        parsed = self.extractor.extract_from_path(txt_path)

        self.assertEqual(parsed.file_type, "txt")
        self.assertEqual(len(parsed.units), 1)
        unit = parsed.units[0]
        self.assertIsNone(unit.page_number)
        self.assertEqual(unit.line_start, 1)
        self.assertEqual(unit.line_end, 3)
        self.assertEqual(unit.source_reference, "lines 1-3")
        self.assertEqual(unit.document_name, "notes.txt")

    def test_empty_zero_byte_pdf_and_blank_pdf(self) -> None:
        zero_pdf = self.tmp_path / "zero.pdf"
        zero_pdf.write_bytes(b"")
        with self.assertRaises(EmptyFileError):
            self.extractor.extract_from_path(zero_pdf)

        blank_pdf = create_pdf_file(
            self.tmp_path / "blank_pages.pdf",
            page_specs=[None, ["   "]],
        )
        with self.assertRaises(EmptyPDFError):
            self.extractor.extract_from_path(blank_pdf)

    def test_corrupted_pdf_raises_error(self) -> None:
        bad_pdf = self.tmp_path / "corrupted.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4\n%%corrupted-garbage-stream-without-xref")
        with self.assertRaises(CorruptedFileError):
            self.extractor.extract_from_path(bad_pdf)

    def test_scanned_pdf_triggers_ocr_required_error(self) -> None:
        scanned_pdf = create_pdf_file(
            self.tmp_path / "scanned.pdf",
            page_specs=[],
            scanned_pages=2,
        )
        with self.assertRaises(ScannedPDFError) as ctx:
            self.extractor.extract_from_path(scanned_pdf)
        self.assertIn("OCR required", str(ctx.exception))

    def test_large_pdf_extraction(self) -> None:
        pages = [
            [
                f"Large PDF page {i}: Detailed technical specification section {i}.",
                f"Additional paragraph content for page {i} supporting RAG retrieval.",
            ]
            for i in range(1, 61)
        ]
        large_pdf = create_pdf_file(self.tmp_path / "large_60p.pdf", page_specs=pages)
        parsed = self.extractor.extract_from_path(large_pdf)

        self.assertEqual(parsed.total_pages, 60)
        self.assertEqual(parsed.non_empty_pages, 60)
        self.assertEqual(parsed.units[0].page_number, 1)
        self.assertEqual(parsed.units[-1].page_number, 60)

    def test_upload_validation_rules_and_uploaded_file_object(self) -> None:
        # Unsupported file type
        bad_ext = self.tmp_path / "image.png"
        bad_ext.write_bytes(b"\x89PNG\r\n")
        with self.assertRaises(UnsupportedFileTypeError):
            self.extractor.extract_from_path(bad_ext)

        # Size limit enforcement
        tiny_config = AppConfig(max_file_size_mb=0)
        strict_extractor = DocumentExtractor(config=tiny_config)
        txt = self.tmp_path / "small.txt"
        txt.write_text("Hello", encoding="utf-8")
        with self.assertRaises(FileSizeLimitError):
            strict_extractor.extract_from_path(txt)

        # Mock Streamlit UploadedFile
        mock_upload = _MockUploadedFile("stream_doc.txt", b"Alpha\nBeta\nGamma")
        parsed = self.extractor.extract_from_uploaded_file(mock_upload)
        self.assertEqual(parsed.document_name, "stream_doc.txt")
        self.assertEqual(parsed.units[0].source_reference, "lines 1-3")


if __name__ == "__main__":
    unittest.main()
