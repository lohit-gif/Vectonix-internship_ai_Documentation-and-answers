"""Milestone 2 tests: embeddings, VectorDBManager, ChromaDB, semantic search, and summarization."""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

from src.chunking import RecursiveChunker
from src.config import AppConfig
from src.database import DatabaseManager
from src.embeddings import EmbeddingGenerator
from src.exceptions import EmbeddingError, SummarizationError
from src.models import ProcessingStatus
from src.rag import RAGPipeline, SemanticRetriever
from src.summarization import DocumentSummarizer
from src.text_extraction import DocumentExtractor
from src.vector_store import (
    ChromaVectorStore,
    FAISSVectorStore,
    NumpyVectorStore,
    VectorDBManager,
)
from tests.conftest import create_pdf_file

_HAS_CHROMADB = importlib.util.find_spec("chromadb") is not None
_HAS_SENTENCE_TRANSFORMERS = importlib.util.find_spec("sentence_transformers") is not None
try:
    import faiss as _faiss_probe  # noqa: F401

    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False


class TestMilestone2EmbeddingsAndVectorDB(unittest.TestCase):
    """Tests embedding batching, error handling, duplicate prevention, isolation, and deletion."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_path = Path(self.temp_dir.name)
        self.extractor = DocumentExtractor()
        self.chunker = RecursiveChunker(chunk_size=350, chunk_overlap=50)
        self.embedder = EmbeddingGenerator(backend="local_hash", default_batch_size=8)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_batched_embedding_generation_and_normalization(self) -> None:
        pages = [
            [
                f"Page {i}: Neural information retrieval uses dense vector embeddings "
                f"and cosine similarity for multi-document indexing."
            ]
            for i in range(1, 21)
        ]
        pdf_path = create_pdf_file(self.tmp_path / "embed_batch.pdf", page_specs=pages)
        parsed = self.extractor.extract_from_path(pdf_path)
        chunks = self.chunker.chunk_document(parsed)

        statuses: list[ProcessingStatus] = []
        vectors = self.embedder.embed_chunks(
            chunks, batch_size=5, progress_callback=statuses.append
        )

        self.assertEqual(len(vectors), len(chunks))
        self.assertEqual(len(vectors[0]), 384)
        self.assertGreaterEqual(len(statuses), 4)
        for vec in vectors:
            norm = math.sqrt(sum(v * v for v in vec))
            self.assertAlmostEqual(norm, 1.0, places=4)

    def test_embedding_error_handling(self) -> None:
        with self.assertRaises(EmbeddingError):
            EmbeddingGenerator(backend="invalid_backend")
        with self.assertRaises(EmbeddingError):
            self.embedder.embed_query("   ")
        with self.assertRaises(EmbeddingError):
            self.embedder.embed_texts(["valid text", 12345])  # type: ignore[list-item]
        with self.assertRaises(EmbeddingError):
            self.embedder.embed_texts(["valid"], batch_size=0)
        if not _HAS_SENTENCE_TRANSFORMERS:
            with self.assertRaises(EmbeddingError):
                EmbeddingGenerator(backend="sentence_transformers")

    def test_duplicate_prevention_isolation_and_deletion(self) -> None:
        pdf_a = create_pdf_file(
            self.tmp_path / "quantum_computing.pdf",
            page_specs=[
                ["Quantum qubits use superposition and entanglement for quantum algorithms."],
                ["Shor factoring algorithm runs efficiently on fault tolerant quantum hardware."],
            ],
        )
        pdf_b = create_pdf_file(
            self.tmp_path / "marine_biology.pdf",
            page_specs=[
                ["Coral reefs depend on symbiotic algae and stable ocean temperatures."],
                ["Deep sea hydrothermal vents support chemosynthetic marine ecosystems."],
            ],
        )

        parsed_a = self.extractor.extract_from_path(pdf_a)
        parsed_b = self.extractor.extract_from_path(pdf_b)
        chunks_a = self.chunker.chunk_document(parsed_a)
        chunks_b = self.chunker.chunk_document(parsed_b)

        db_manager = VectorDBManager(NumpyVectorStore())
        retriever = SemanticRetriever(self.embedder, db_manager)

        # Index both documents
        res_a = db_manager.index_document(
            parsed_a.document_id,
            parsed_a.document_name,
            chunks_a,
            self.embedder.embed_chunks(chunks_a),
        )
        res_b = db_manager.index_document(
            parsed_b.document_id,
            parsed_b.document_name,
            chunks_b,
            self.embedder.embed_chunks(chunks_b),
        )
        self.assertFalse(res_a.skipped_duplicate)
        self.assertFalse(res_b.skipped_duplicate)
        count_after_both = db_manager.total_chunks()

        # Duplicate indexing prevention
        dup_res = db_manager.index_document(
            parsed_a.document_id,
            parsed_a.document_name,
            chunks_a,
            self.embedder.embed_chunks(chunks_a),
            overwrite=False,
        )
        self.assertTrue(dup_res.skipped_duplicate)
        self.assertEqual(dup_res.indexed_count, 0)
        self.assertEqual(db_manager.total_chunks(), count_after_both)

        # Semantic search returns document_name, page_number, and passage ranked by score
        passages = retriever.search_passages(
            "What do coral reefs depend on?", top_k=2
        )
        self.assertGreater(len(passages), 0)
        self.assertEqual(passages[0]["document_name"], "marine_biology.pdf")
        self.assertEqual(passages[0]["page_number"], 1)
        self.assertIn("Coral reefs", passages[0]["passage"])

        # Isolation check: filtering to quantum document never returns marine biology
        isolated = retriever.search(
            "coral reefs and marine ecosystems",
            top_k=4,
            document_id=parsed_a.document_id,
        )
        self.assertTrue(
            all(hit.chunk.document_id == parsed_a.document_id for hit in isolated)
        )

        # Document deletion check
        deleted_count = db_manager.delete_document(parsed_a.document_id)
        self.assertEqual(deleted_count, len(chunks_a))
        self.assertFalse(db_manager.document_exists(parsed_a.document_id))
        self.assertTrue(db_manager.document_exists(parsed_b.document_id))
        self.assertEqual(db_manager.total_chunks(), len(chunks_b))

    @unittest.skipUnless(_HAS_CHROMADB, "chromadb package not installed locally")
    def test_chromadb_persistent_lifecycle(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "chroma_doc.pdf",
            page_specs=[["ChromaDB stores persistent vector embeddings and page numbers."]],
        )
        parsed = self.extractor.extract_from_path(pdf_path)
        chunks = self.chunker.chunk_document(parsed)
        embs = self.embedder.embed_chunks(chunks)

        persist_dir = self.tmp_path / "chroma_persist"
        store1 = ChromaVectorStore(collection_name="test_m2", persist_dir=persist_dir)
        mgr1 = VectorDBManager(store1)
        mgr1.index_document(parsed.document_id, parsed.document_name, chunks, embs)
        self.assertEqual(mgr1.total_chunks(), len(chunks))
        store1.close()

        # Re-open persistent store
        store2 = ChromaVectorStore(collection_name="test_m2", persist_dir=persist_dir)
        mgr2 = VectorDBManager(store2)
        self.assertTrue(mgr2.document_exists(parsed.document_id))
        hits = mgr2.search_similar(self.embedder.embed_query("persistent embeddings"), top_k=2)
        self.assertEqual(hits[0].chunk.page_number, 1)
        mgr2.delete_document(parsed.document_id)
        self.assertFalse(mgr2.document_exists(parsed.document_id))
        store2.close()

    @unittest.skipUnless(_HAS_FAISS, "faiss-cpu package not installed locally")
    def test_faiss_vector_store_lifecycle(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "faiss_doc.pdf",
            page_specs=[["FAISS performs fast inner product similarity search."]],
        )
        parsed = self.extractor.extract_from_path(pdf_path)
        chunks = self.chunker.chunk_document(parsed)
        embs = self.embedder.embed_chunks(chunks)

        mgr = VectorDBManager(FAISSVectorStore(dimension=384))
        res = mgr.index_document(parsed.document_id, parsed.document_name, chunks, embs)
        self.assertEqual(res.indexed_count, len(chunks))
        hits = mgr.search_similar(self.embedder.embed_query("inner product similarity"), top_k=1)
        self.assertEqual(hits[0].chunk.page_number, 1)
        self.assertEqual(mgr.delete_document(parsed.document_id), len(chunks))
        self.assertEqual(mgr.total_chunks(), 0)


class TestMilestone2MultiTierSummarization(unittest.TestCase):
    """Tests Executive Summary, Key Takeaways, TextRank, TF-IDF, and long-doc Map-Reduce."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.extractor = DocumentExtractor()
        self.chunker = RecursiveChunker(chunk_size=450, chunk_overlap=60)
        self.summarizer = DocumentSummarizer()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_executive_summary_and_key_takeaways_from_research_pdf(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "research_paper.pdf",
            page_specs=[
                [
                    "RAG Systems for Enterprise PDF Search focus on grounded question answering.",
                    "The primary research objective is to reduce hallucinations in LLM outputs using page-tracked citations.",
                    "Key concepts include SentenceTransformers, ChromaDB, TextRank, and FAISS vector indexing.",
                ],
                [
                    "Our methodology applies RecursiveChunker segmentation followed by cosine similarity retrieval.",
                    "Experimental results achieved 92.4% Recall@4 and a 34% improvement in citation precision.",
                    "In conclusion, page-aware RAG pipelines provide reliable and verifiable summaries.",
                ],
            ],
        )
        parsed = self.extractor.extract_from_path(pdf_path)
        chunks = self.chunker.chunk_document(parsed)

        summary = self.summarizer.summarize(parsed, chunks, max_sentences=5, method="textrank")

        self.assertTrue(summary.is_extractive)
        self.assertFalse(summary.used_llm)
        self.assertEqual(summary.summarization_method, "extractive_textrank")
        self.assertIsNotNone(summary.executive_summary)

        exec_dict = summary.executive_summary.to_dict()
        self.assertEqual(len(exec_dict), 6)
        self.assertIn("RAG", exec_dict["Main Topic"] + exec_dict["Important Concepts"])
        self.assertIn("objective", exec_dict["Research Objective"].lower())
        self.assertIn("methodology", exec_dict["Research Methodology"].lower())
        self.assertIn("92.4%", exec_dict["Major Findings"])
        self.assertIn("conclusion", exec_dict["Conclusion"].lower())

        # Key takeaways should preserve source references and avoid duplicates
        self.assertGreater(len(summary.key_points), 0)
        texts = [kp["text"] for kp in summary.key_points]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertTrue(
            all(kp["source_reference"].startswith("page ") for kp in summary.key_points)
        )

    def test_missing_sections_are_not_fabricated(self) -> None:
        txt_path = self.tmp_path / "simple_memo.txt"
        txt_path.write_text(
            "Office maintenance will occur on Saturday morning between 8 AM and 10 AM.\n"
            "Employees should save all files before Friday evening.\n",
            encoding="utf-8",
        )
        parsed = self.extractor.extract_from_path(txt_path)
        chunks = self.chunker.chunk_document(parsed)

        summary = self.summarizer.summarize(parsed, chunks, max_sentences=3, method="tfidf")
        self.assertEqual(summary.summarization_method, "extractive_tfidf")
        exec_sum = summary.executive_summary
        self.assertIsNotNone(exec_sum)
        self.assertEqual(
            exec_sum.research_methodology,
            "Not explicitly stated in the provided document.",
        )
        self.assertEqual(
            exec_sum.major_findings,
            "Not explicitly stated in the provided document.",
        )

    def test_long_document_triggers_hierarchical_map_reduce(self) -> None:
        topics = [
            "PDF validation rejects corrupted streams and zero-byte uploads.",
            "Page-by-page extraction preserves physical page numbers across skipped blanks.",
            "Scanned PDF detection inspects embedded XObject images for OCR warnings.",
            "Plain text ingestion tracks exact 1-based line ranges instead of fake pages.",
            "Recursive chunking preserves paragraph structure and sentence continuity.",
            "Fixed-size windowing splits uniformly with configurable character overlap.",
            "SentenceTransformers convert document passages into dense 384-d embeddings.",
            "Mini-batch encoding processes large collections efficiently with progress hooks.",
            "ChromaDB persists vectors, document IDs, and metadata across restarts.",
            "VectorDBManager blocks duplicate indexing when identical hashes appear.",
            "Document deletion purges stale embeddings from both vector store and SQLite.",
            "SemanticRetriever ranks candidate passages by cosine similarity scores.",
            "TextRank constructs a sentence similarity graph using PageRank iteration.",
            "TF-IDF scoring highlights domain terms across multi-page technical reports.",
            "Map-Reduce summarization compresses long chapters before global ranking.",
            "Executive summaries separate objectives, methodology, findings, and conclusions.",
            "Key takeaways deduplicate overlapping sentences via Jaccard filtering.",
            "CitationManager attaches numbered inline references to retrieved snippets.",
            "RAGEvaluator measures Recall@K, MRR, and answer groundedness ratios.",
            "Streamlit deployment uses Render and Railway configurations for cloud hosting.",
        ]
        pages = [
            [
                topic,
                f"Section {idx} demonstrates reliable production engineering for topic {idx}.",
            ]
            for idx, topic in enumerate(topics, start=1)
        ]
        long_pdf = create_pdf_file(self.tmp_path / "long_20p.pdf", page_specs=pages)
        parsed = self.extractor.extract_from_path(long_pdf)
        chunks = self.chunker.chunk_document(parsed)

        self.assertGreater(len(chunks), 10)
        summary = self.summarizer.summarize(parsed, chunks, max_sentences=6, method="textrank")

        self.assertTrue(summary.hierarchical_used)
        self.assertEqual(
            summary.summarization_method, "extractive_textrank_hierarchical_map_reduce"
        )
        self.assertEqual(len(summary.key_points), 6)
        self.assertIsNotNone(summary.executive_summary)

    def test_generative_fallback_distinguishes_extractive_vs_generative(self) -> None:
        pdf_path = create_pdf_file(
            self.tmp_path / "fallback.pdf",
            page_specs=[["SentenceTransformers encode text chunks into dense vectors."]],
        )
        parsed = self.extractor.extract_from_path(pdf_path)
        chunks = self.chunker.chunk_document(parsed)

        # No API key -> cleanly falls back and marks is_extractive=True with warning
        summary = self.summarizer.summarize(parsed, chunks, method="generative")
        self.assertTrue(summary.is_extractive)
        self.assertFalse(summary.used_llm)
        self.assertIsNotNone(summary.warning)

        with self.assertRaises(SummarizationError):
            self.summarizer.summarize(parsed, chunks, method="invalid_algo")

    def test_pipeline_duplicate_upload_and_delete(self) -> None:
        cfg = AppConfig(
            sqlite_db_path=self.tmp_path / "pipe.db",
            vector_store_backend="numpy",
        )
        db = DatabaseManager(cfg.sqlite_db_path)
        pipeline = RAGPipeline(config=cfg, vector_store=NumpyVectorStore(), db_manager=db)
        try:
            pdf_path = create_pdf_file(
                self.tmp_path / "dup.pdf",
                page_specs=[["Pipeline duplicate prevention test document."]],
            )
            parsed1, chunks1 = pipeline.ingest_file(pdf_path)
            self.assertFalse(pipeline.last_indexing_result.skipped_duplicate)

            # Re-uploading identical file prevents duplicate indexing
            _, chunks2 = pipeline.ingest_file(pdf_path, overwrite=False)
            self.assertTrue(pipeline.last_indexing_result.skipped_duplicate)
            self.assertEqual(len(chunks1), len(chunks2))
            self.assertEqual(pipeline.vector_db_manager.total_chunks(), len(chunks1))

            # Deleting removes from both vector store and SQLite DB
            removed = pipeline.delete_document(parsed1.document_id)
            self.assertEqual(removed, len(chunks1))
            self.assertEqual(pipeline.vector_db_manager.total_chunks(), 0)
            self.assertIsNone(db.get_document(parsed1.document_id))
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
