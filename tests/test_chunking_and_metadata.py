"""Tests for chunking strategies, overlap, metadata preservation, and benchmarks."""

import tempfile
import unittest
from pathlib import Path

from src.chunking import (
    FixedSizeChunker,
    RecursiveChunker,
    SentenceChunker,
    create_chunker,
    evaluate_chunking_strategies,
)
from src.exceptions import ChunkingError
from src.text_extraction import DocumentExtractor
from tests.conftest import create_pdf_file


class TestChunkingAndMetadata(unittest.TestCase):
    """Validates chunking strategies and mandatory metadata propagation."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.extractor = DocumentExtractor()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_pdf_chunk_metadata_and_page_preservation(self) -> None:
        long_p1 = " ".join(
            [f"Page one sentence {i} explains document parsing." for i in range(1, 20)]
        )
        long_p3 = " ".join(
            [f"Page three sentence {i} covers vector search." for i in range(1, 20)]
        )
        pdf_path = create_pdf_file(
            self.tmp_path / "chunk_test.pdf",
            page_specs=[[long_p1], None, [long_p3]],
        )
        parsed = self.extractor.extract_from_path(pdf_path)

        chunker = RecursiveChunker(chunk_size=260, chunk_overlap=40)
        chunks = chunker.chunk_document(parsed)

        self.assertGreater(len(chunks), 2)
        p1_chunks = [c for c in chunks if c.page_number == 1]
        p3_chunks = [c for c in chunks if c.page_number == 3]
        self.assertGreater(len(p1_chunks), 1)
        self.assertGreater(len(p3_chunks), 1)
        self.assertEqual([c for c in chunks if c.page_number == 2], [])

        for chunk in chunks:
            self.assertEqual(chunk.document_id, parsed.document_id)
            self.assertEqual(chunk.document_name, "chunk_test.pdf")
            self.assertTrue(chunk.chunk_id)
            self.assertTrue(chunk.extracted_text)
            self.assertEqual(chunk.upload_date, parsed.upload_date)
            self.assertLessEqual(chunk.char_count, 260)

    def test_txt_chunk_preserves_line_ranges(self) -> None:
        lines = [
            f"Line {i}: This line discusses RAG chunking strategy evaluation."
            for i in range(1, 31)
        ]
        txt_path = self.tmp_path / "long_notes.txt"
        txt_path.write_text("\n".join(lines), encoding="utf-8")
        parsed = self.extractor.extract_from_path(txt_path)

        chunker = RecursiveChunker(chunk_size=300, chunk_overlap=50)
        chunks = chunker.chunk_document(parsed)

        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertIsNone(chunk.page_number)
            self.assertIsNotNone(chunk.line_start)
            self.assertIsNotNone(chunk.line_end)
            self.assertGreaterEqual(chunk.line_end, chunk.line_start)
            self.assertEqual(
                chunk.source_reference, f"lines {chunk.line_start}-{chunk.line_end}"
            )
            self.assertEqual(chunk.document_id, parsed.document_id)
            self.assertEqual(chunk.document_name, "long_notes.txt")
            self.assertEqual(chunk.upload_date, parsed.upload_date)

    def test_fixed_and_sentence_chunkers_and_overlap(self) -> None:
        text = (
            "First sentence introduces the system. "
            "Second sentence describes chunk overlap. "
            "Third sentence explains vector embeddings. "
            "Fourth sentence covers citation tracking."
        )
        fixed = FixedSizeChunker(chunk_size=80, chunk_overlap=20).split_text(text)
        sentence = SentenceChunker(chunk_size=90, chunk_overlap=35).split_text(text)

        self.assertGreater(len(fixed), 1)
        self.assertGreater(len(sentence), 1)
        # Verify fixed-size overlap carries trailing characters into next chunk.
        self.assertTrue(any(word in fixed[1] for word in fixed[0].split()[-2:]))

    def test_invalid_chunk_config_raises_error(self) -> None:
        with self.assertRaises(ChunkingError):
            create_chunker("recursive", chunk_size=100, chunk_overlap=100)
        with self.assertRaises(ChunkingError):
            create_chunker("unknown_strategy", chunk_size=200, chunk_overlap=20)

    def test_chunking_strategy_benchmark_on_large_pdf(self) -> None:
        pages = [
            [
                f"Section {i} discusses neural retrieval and semantic chunking. "
                f"Overlap prevents context loss across page {i} boundaries."
            ]
            for i in range(1, 21)
        ]
        pdf_path = create_pdf_file(self.tmp_path / "bench.pdf", page_specs=pages)
        parsed = self.extractor.extract_from_path(pdf_path)

        results = evaluate_chunking_strategies(parsed, chunk_size=140, chunk_overlap=25)
        self.assertEqual(len(results), 3)
        strategies = {r.strategy for r in results}
        self.assertEqual(strategies, {"recursive", "fixed_size", "sentence"})
        for res in results:
            self.assertGreater(res.chunk_count, 0)
            self.assertGreaterEqual(res.elapsed_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
