"""Milestone 3 tests: complete RAG pipeline, follow-ups, citations, refusal, and dashboard."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.config import AppConfig
from src.database import DatabaseManager
from src.models import ConversationTurn
from src.rag import ContextBuilder, INSUFFICIENT_INFO_MESSAGE, QuestionProcessor, RAGPipeline
from src.vector_store import NumpyVectorStore
from tests.conftest import create_pdf_file


class TestMilestone3RAGAndRefusal(unittest.TestCase):
    """Tests question processing, context building, follow-ups, citations, and refusal."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.config = AppConfig(
            sqlite_db_path=self.tmp_path / "m3_meta.db",
            vector_store_backend="numpy",
            default_chunk_size=400,
            default_chunk_overlap=60,
            openai_api_key=None,
        )
        self.db = DatabaseManager(self.config.sqlite_db_path)
        self.pipeline = RAGPipeline(
            config=self.config,
            vector_store=NumpyVectorStore(),
            db_manager=self.db,
        )

        self.research_pdf = create_pdf_file(
            self.tmp_path / "Research_Paper.pdf",
            page_specs=[
                [
                    "Page 1: Document understanding pipelines combine OCR, chunking, and semantic search.",
                    "Embeddings map text chunks into a 384-dimensional vector space.",
                ],
                None,
                None,
                None,
                [
                    "Page 5: The main objective of this research is to improve document understanding using machine learning.",
                    "ChromaDB stores persistent embeddings and prevents duplicate indexing by document ID.",
                ],
            ],
        )
        self.finance_pdf = create_pdf_file(
            self.tmp_path / "Quarterly_Budget.pdf",
            page_specs=[
                [
                    "Page 1: Cloud infrastructure spending totaled 12000 dollars in Q3.",
                    "GPU compute accounted for 65 percent of total infrastructure costs.",
                ]
            ],
        )
        self.notes_txt = self.tmp_path / "architecture_notes.txt"
        self.notes_txt.write_text(
            "Line 1: Streamlit powers the interactive user dashboard.\n"
            "Line 2: Grounded QA refuses unsupported questions without inventing facts.\n"
            "Line 3: Citation Viewer highlights matching keywords in retrieved passages.\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.db.close()
        self.temp_dir.cleanup()

    def test_question_processing_and_context_construction(self) -> None:
        processor = QuestionProcessor()
        ambiguous = processor.process("What about it?", history=[])
        self.assertTrue(ambiguous.is_ambiguous)

        history = [
            ConversationTurn(
                question="What is ChromaDB used for?",
                answer="ChromaDB stores persistent embeddings.",
            )
        ]
        followup = processor.process("How does it prevent duplicates?", history=history)
        self.assertTrue(followup.is_follow_up)
        self.assertFalse(followup.is_ambiguous)
        self.assertIn("ChromaDB", followup.resolved_question)

        parsed, _ = self.pipeline.ingest_file(self.research_pdf)
        results = self.pipeline.retrieve("machine learning document understanding", top_k=2)
        builder = ContextBuilder(max_context_chars=260)
        ctx = builder.build(results)
        self.assertTrue(ctx.context_text)
        self.assertLessEqual(len(ctx.context_text), 260)
        self.assertGreaterEqual(len(ctx.used_results), 1)
        self.assertIn(parsed.document_name, ctx.context_text)

    def test_directly_answered_and_citation_viewer_highlighting(self) -> None:
        parsed, _ = self.pipeline.ingest_file(self.research_pdf)
        resp = self.pipeline.answer_question(
            "What is the main objective of this research?",
            document_id=parsed.document_id,
        )

        self.assertFalse(resp.refused)
        self.assertFalse(resp.used_llm)
        self.assertEqual(resp.answer_mode, "extractive_fallback")
        self.assertEqual(resp.answer_status, "answered")
        self.assertIn("machine learning", resp.answer.lower())
        self.assertGreater(len(resp.citations), 0)

        top_cit = resp.citations[0]
        self.assertEqual(top_cit.document_name, "Research_Paper.pdf")
        self.assertEqual(top_cit.page_number, 5)
        self.assertEqual(top_cit.source_reference, "page 5")
        self.assertTrue(top_cit.chunk_id)
        self.assertIn("improve document understanding", top_cit.passage)

        highlighted = self.pipeline.citation_generator.highlight_passage_html(
            top_cit.passage, query=resp.question, answer=resp.answer
        )
        self.assertIn("<mark>", highlighted)

    def test_followup_question_maintains_conversation_context(self) -> None:
        parsed, _ = self.pipeline.ingest_file(self.research_pdf)

        first = self.pipeline.answer_question(
            "What does ChromaDB store?",
            document_id=parsed.document_id,
        )
        self.assertFalse(first.refused)
        self.assertIn("embeddings", first.answer.lower())

        followup = self.pipeline.answer_question(
            "How does it prevent duplicate indexing?",
            document_id=parsed.document_id,
        )
        self.assertFalse(followup.refused)
        self.assertIsNotNone(followup.rewritten_question)
        self.assertIn("document id", followup.answer.lower())

    def test_multiple_document_retrieval_and_scoping(self) -> None:
        parsed_res, _ = self.pipeline.ingest_file(self.research_pdf)
        parsed_fin, _ = self.pipeline.ingest_file(self.finance_pdf)

        # Search across all uploaded documents
        all_resp = self.pipeline.answer_question(
            "How much was cloud infrastructure spending in Q3?",
            document_id=None,
        )
        self.assertFalse(all_resp.refused)
        self.assertEqual(all_resp.citations[0].document_name, "Quarterly_Budget.pdf")
        self.assertIn("12000", all_resp.answer)

        # Scoped strictly to Research_Paper.pdf -> must refuse finance question
        scoped_resp = self.pipeline.answer_question(
            "How much was cloud infrastructure spending in Q3?",
            document_id=parsed_res.document_id,
            remember_turn=False,
        )
        self.assertTrue(scoped_resp.refused)
        self.assertEqual(scoped_resp.answer, INSUFFICIENT_INFO_MESSAGE)
        self.assertEqual(scoped_resp.citations, [])
        self.assertNotEqual(parsed_res.document_id, parsed_fin.document_id)

    def test_partial_not_answered_unrelated_and_ambiguous_refusal(self) -> None:
        parsed, _ = self.pipeline.ingest_file(self.research_pdf)

        # Partially answered: machine learning objective is present, blockchain budget is not
        partial = self.pipeline.answer_question(
            "What is the research objective and blockchain budget?",
            document_id=parsed.document_id,
            remember_turn=False,
        )
        self.assertFalse(partial.refused)
        self.assertEqual(partial.answer_status, "partial")
        self.assertIn("machine learning", partial.answer.lower())
        self.assertIn("blockchain", partial.answer.lower())

        # Not answered in document
        not_answered = self.pipeline.answer_question(
            "What is the author's telephone number and home address?",
            document_id=parsed.document_id,
            remember_turn=False,
        )
        self.assertTrue(not_answered.refused)
        self.assertEqual(not_answered.answer, INSUFFICIENT_INFO_MESSAGE)
        self.assertEqual(not_answered.citations, [])

        # Unrelated to document
        unrelated = self.pipeline.answer_question(
            "What is the recipe for baking chocolate brownies?",
            document_id=parsed.document_id,
            remember_turn=False,
        )
        self.assertTrue(unrelated.refused)
        self.assertEqual(unrelated.answer, INSUFFICIENT_INFO_MESSAGE)
        self.assertEqual(unrelated.citations, [])

        # Ambiguous standalone query with empty conversation history
        self.pipeline.clear_conversation()
        ambiguous = self.pipeline.answer_question(
            "What about it?",
            document_id=parsed.document_id,
            remember_turn=False,
        )
        self.assertTrue(ambiguous.refused)
        self.assertEqual(ambiguous.refusal_reason, "ambiguous_question")
        self.assertEqual(ambiguous.answer, INSUFFICIENT_INFO_MESSAGE)

    def test_txt_source_references_and_dashboard_stats(self) -> None:
        parsed_txt, _ = self.pipeline.ingest_file(self.notes_txt)
        resp = self.pipeline.answer_question(
            "How does Citation Viewer work?",
            document_id=parsed_txt.document_id,
        )
        self.assertFalse(resp.refused)
        self.assertIsNone(resp.citations[0].page_number)
        self.assertEqual(resp.citations[0].source_reference, "lines 1-3")
        self.assertEqual(resp.citations[0].document_name, "architecture_notes.txt")

        stats = self.db.get_dashboard_stats()
        self.assertEqual(stats["total_documents"], 1)
        self.assertEqual(stats["processed_documents"], 1)
        self.assertEqual(stats["questions_asked"], 1)
        self.assertGreater(len(stats["recent_activity"]), 0)

    def test_configurable_llm_integration_via_env_config(self) -> None:
        llm_cfg = AppConfig(
            sqlite_db_path=self.tmp_path / "llm_meta.db",
            vector_store_backend="numpy",
            llm_provider="openai",
            openai_api_key="test-key-from-env",
            openai_model="gpt-4o-mini",
        )
        llm_db = DatabaseManager(llm_cfg.sqlite_db_path)
        llm_pipeline = RAGPipeline(
            config=llm_cfg,
            vector_store=NumpyVectorStore(),
            db_manager=llm_db,
        )
        try:
            parsed, _ = llm_pipeline.ingest_file(self.research_pdf)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "The research aims to improve document understanding "
                                "using machine learning [1]."
                            )
                        }
                    }
                ]
            }
            with patch("src.rag.qa_engine.requests.post", return_value=mock_resp) as post_mock:
                qa = llm_pipeline.answer_question(
                    "What is the main objective of this research?",
                    document_id=parsed.document_id,
                )
            self.assertTrue(post_mock.called)
            self.assertTrue(qa.used_llm)
            self.assertEqual(qa.answer_mode, "llm_generative")
            self.assertFalse(qa.refused)
            self.assertEqual(qa.citations[0].page_number, 5)
        finally:
            llm_db.close()


if __name__ == "__main__":
    unittest.main()
