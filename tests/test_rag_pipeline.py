"""End-to-end tests for embeddings, vector store, SQLite DB, RAG QA, citations, and CLI."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from main import main as cli_main
from src.config import AppConfig
from src.database import DatabaseManager
from src.evaluation import RAGEvaluator
from src.rag import RAGPipeline
from src.vector_store import NumpyVectorStore
from tests.conftest import create_pdf_file


class TestRAGPipelineEndToEnd(unittest.TestCase):
    """Verifies ingestion, retrieval, summarization, citations, SQLite DB, and CLI."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.config = AppConfig(
            sqlite_db_path=self.tmp_path / "test_meta.db",
            vector_store_backend="numpy",
            default_chunk_size=350,
            default_chunk_overlap=50,
        )
        self.db = DatabaseManager(self.config.sqlite_db_path)
        self.pipeline = RAGPipeline(
            config=self.config,
            vector_store=NumpyVectorStore(),
            db_manager=self.db,
        )

    def tearDown(self) -> None:
        self.db.close()
        self.temp_dir.cleanup()

    def test_rag_qa_summarization_citations_and_evaluation(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "capstone.pdf",
            page_specs=[
                [
                    "Page 1: Vectonix AI Document Summarizer uses Python and Streamlit.",
                    "It extracts PDF text page by page while preserving page numbers.",
                ],
                None,
                [
                    "Page 3: Recursive chunking preserves paragraph boundaries and overlap.",
                    "ChromaDB and FAISS store dense embeddings for fast semantic search.",
                ],
            ],
        )

        parsed, chunks = self.pipeline.ingest_file(pdf_path)
        self.assertEqual(parsed.non_empty_pages, 2)
        self.assertGreaterEqual(len(chunks), 2)

        # Verify SQLite persistence
        stored_docs = self.db.list_documents()
        self.assertEqual(len(stored_docs), 1)
        self.assertEqual(stored_docs[0]["document_name"], "capstone.pdf")

        # Summarization preserves page citations
        summary = self.pipeline.summarize_document(parsed.document_id, max_sentences=4)
        self.assertTrue(summary.overview)
        self.assertGreater(len(summary.key_points), 0)
        self.assertTrue(
            any("page" in kp["source_reference"] for kp in summary.key_points)
        )

        # Question Answering retrieves relevant page 3 and generates citations
        qa_response = self.pipeline.answer_question(
            "Which vector databases store dense embeddings?",
            document_id=parsed.document_id,
            top_k=2,
        )
        self.assertTrue(qa_response.answer)
        self.assertGreater(len(qa_response.citations), 0)
        cited_pages = {c.page_number for c in qa_response.citations}
        self.assertIn(3, cited_pages)

        # Evaluation metrics
        evaluator = RAGEvaluator()
        metrics = evaluator.evaluate_response(
            qa_response, expected_pages=[3], expected_keywords=["ChromaDB", "FAISS"]
        )
        self.assertEqual(metrics.recall_at_k, 1.0)
        self.assertGreater(metrics.mrr, 0.0)
        self.assertGreater(metrics.groundedness, 0.4)

    def test_txt_qa_preserves_line_range_citations(self) -> None:
        txt_path = self.tmp_path / "guide.txt"
        txt_path.write_text(
            "Line 1: Welcome to the project guide.\n"
            "Line 2: Scanned PDFs trigger an OCR required error message.\n"
            "Line 3: Plain text files use line ranges for citations.\n",
            encoding="utf-8",
        )
        parsed, _ = self.pipeline.ingest_file(txt_path)
        qa = self.pipeline.answer_question(
            "How are scanned PDFs handled?", document_id=parsed.document_id
        )
        self.assertGreater(len(qa.citations), 0)
        self.assertIsNone(qa.citations[0].page_number)
        self.assertTrue(qa.citations[0].source_reference.startswith("lines "))

    def test_cli_end_to_end_export(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "cli_doc.pdf",
            page_specs=[["CLI verification content about semantic retrieval."]],
        )
        out_json = self.tmp_path / "cli_out.json"
        cli_db = self.tmp_path / "cli_meta.db"
        with patch.dict(
            os.environ,
            {"SQLITE_DB_PATH": str(cli_db), "VECTOR_STORE_BACKEND": "numpy"},
        ):
            exit_code = cli_main(
                [
                    str(pdf_path),
                    "--summarize",
                    "--benchmark-chunking",
                    "--question",
                    "What is this document about?",
                    "-o",
                    str(out_json),
                ]
            )
        self.assertEqual(exit_code, 0)
        data = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertIn("document", data)
        self.assertIn("chunks", data)
        self.assertIn("summary", data)
        self.assertIn("qa", data)
        self.assertIn("chunking_benchmark", data)


if __name__ == "__main__":
    unittest.main()
