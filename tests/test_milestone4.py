"""Milestone 4 tests: ROUGE metrics, Precision@K, 5-paper benchmark & deliverables."""

import json
import unittest
from pathlib import Path

from src.evaluation import (
    RAGEvaluator,
    compute_rouge_l,
    compute_rouge_n,
)
from src.models import (
    Citation,
    ExecutiveSummary,
    QAResponse,
    SearchResult,
    SummaryResult,
    TextChunk,
)


class TestMilestone4EvaluationAndDeliverables(unittest.TestCase):
    """Verifies ROUGE, retrieval/citation metrics, benchmark schema, and deliverables."""

    def test_rouge_1_2_and_l_calculations(self) -> None:
        ref = "Transformers use self attention mechanisms for sequence modeling."
        hyp = "Transformers use self attention for sequence modeling."

        r1 = compute_rouge_n(hyp, ref, n=1)
        r2 = compute_rouge_n(hyp, ref, n=2)
        rl = compute_rouge_l(hyp, ref)

        self.assertGreater(r1.f1, 0.85)
        self.assertGreater(r2.f1, 0.65)
        self.assertGreater(rl.f1, 0.85)

        empty_r1 = compute_rouge_n("", ref, n=1)
        self.assertEqual(empty_r1.f1, 0.0)

    def test_precision_at_k_citation_accuracy_and_summary_eval(self) -> None:
        evaluator = RAGEvaluator()
        c1 = TextChunk(
            chunk_id="d_p1_c0",
            document_id="d1",
            document_name="paper.pdf",
            file_type="pdf",
            page_number=1,
            extracted_text="RAG combines parametric seq2seq memory and dense retrieval.",
            upload_date="2026-12-07T00:00:00Z",
            chunk_index=0,
            strategy="recursive",
        )
        c2 = TextChunk(
            chunk_id="d_p4_c1",
            document_id="d1",
            document_name="paper.pdf",
            file_type="pdf",
            page_number=4,
            extracted_text="Appendix table listing hyperparameters.",
            upload_date="2026-12-07T00:00:00Z",
            chunk_index=1,
            strategy="recursive",
        )
        results = [SearchResult(chunk=c1, score=0.8), SearchResult(chunk=c2, score=0.3)]
        cit1 = Citation(
            citation_number=1,
            document_id="d1",
            document_name="paper.pdf",
            source_reference="page 1",
            chunk_id="d_p1_c0",
            snippet=c1.extracted_text,
            score=0.8,
            page_number=1,
            passage=c1.extracted_text,
        )
        qa = QAResponse(
            question="What does RAG combine?",
            answer="RAG combines parametric seq2seq memory and dense retrieval [1].",
            citations=[cit1],
            retrieved_results=results,
            confidence=0.8,
        )

        metrics = evaluator.evaluate_response(
            qa,
            expected_pages=[1],
            expected_keywords=["parametric", "retrieval"],
            expected_answer="RAG combines parametric memory and dense retrieval.",
        )
        self.assertEqual(metrics.precision_at_k, 0.5)
        self.assertEqual(metrics.recall_at_k, 1.0)
        self.assertEqual(metrics.mrr, 1.0)
        self.assertEqual(metrics.citation_accuracy, 1.0)
        self.assertGreater(metrics.groundedness, 0.95)
        self.assertGreater(metrics.answer_f1, 0.6)

        summary = SummaryResult(
            document_id="d1",
            document_name="paper.pdf",
            overview=c1.extracted_text,
            key_points=[{"text": c1.extracted_text, "source_reference": "page 1", "chunk_id": "d_p1_c0"}],
            total_source_units=1,
            total_chunks=2,
            executive_summary=ExecutiveSummary(
                main_topic=c1.extracted_text,
                research_objective="Not explicitly stated in the provided document.",
                important_concepts="Key terms: RAG, seq2seq.",
                research_methodology="Not explicitly stated in the provided document.",
                major_findings="Not explicitly stated in the provided document.",
                conclusion="Not explicitly stated in the provided document.",
            ),
        )
        sum_metrics = evaluator.evaluate_summary(
            summary,
            reference_text=c1.extracted_text,
            source_text=c1.extracted_text + " " + c2.extracted_text,
        )
        self.assertGreater(sum_metrics.rouge_1.f1, 0.5)
        self.assertGreater(sum_metrics.content_coverage, 0.9)
        self.assertGreater(sum_metrics.factual_consistency, 0.85)

    def test_five_paper_benchmark_and_results_exist(self) -> None:
        bench_path = Path("benchmarks/five_paper_benchmark.json")
        results_path = Path("benchmarks/evaluation_results.json")
        self.assertTrue(bench_path.exists())
        self.assertTrue(results_path.exists())

        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        self.assertEqual(len(bench["papers"]), 5)
        total_qs = sum(len(p["questions"]) for p in bench["papers"])
        self.assertEqual(total_qs, 20)

        results = json.loads(results_path.read_text(encoding="utf-8"))
        self.assertEqual(results["aggregate"]["total_papers"], 5)
        self.assertEqual(results["aggregate"]["total_questions"], 20)
        self.assertGreater(results["aggregate"]["retrieval"]["avg_mrr"], 0.8)

    def test_capstone_deliverables_and_deploy_files_present(self) -> None:
        required_files = [
            "app.py",
            "main.py",
            "Dockerfile",
            "render.yaml",
            "railway.json",
            "Procfile",
            "requirements.txt",
            ".gitignore",
            ".env.example",
            ".streamlit/config.toml",
            "README.md",
            "docs/ARCHITECTURE.md",
            "docs/CHUNKING_COMPARISON.md",
            "docs/DEPLOYMENT_GUIDE.md",
            "docs/DEMO_SCRIPT.md",
            "docs/MILESTONE_1_REPORT.md",
            "docs/MILESTONE_2_REPORT.md",
            "docs/MILESTONE_3_REPORT.md",
            "docs/MILESTONE_4_REPORT.md",
        ]
        for rel in required_files:
            self.assertTrue(Path(rel).exists(), f"Missing deliverable: {rel}")

        render_cfg = Path("render.yaml").read_text(encoding="utf-8")
        self.assertIn("/data", render_cfg)
        self.assertIn("CHROMA_PERSIST_DIR", render_cfg)
        self.assertIn("SQLITE_DB_PATH", render_cfg)
        self.assertNotIn("sk-", render_cfg)


if __name__ == "__main__":
    unittest.main()
