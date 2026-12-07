"""Run end-to-end Milestone 4 evaluation across the 5 technical research papers."""

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from src.config import AppConfig
from src.database import DatabaseManager
from src.evaluation import RAGEvaluator
from src.rag import RAGPipeline
from src.vector_store import NumpyVectorStore


def run_five_paper_evaluation(
    benchmark_path: str | Path = "benchmarks/five_paper_benchmark.json",
    papers_dir: str | Path = "benchmarks/papers",
    output_path: str | Path = "benchmarks/evaluation_results.json",
    top_k: int = 4,
) -> dict[str, Any]:
    """Ingest, summarize, query, and score all 5 papers and save measured results."""
    bench_file = Path(benchmark_path)
    papers_root = Path(papers_dir)
    data = json.loads(bench_file.read_text(encoding="utf-8"))

    evaluator = RAGEvaluator()

    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg = AppConfig(
            sqlite_db_path=Path(tmp_dir) / "eval_meta.db",
            vector_store_backend="numpy",
            default_chunk_strategy="recursive",
            default_chunk_size=800,
            default_chunk_overlap=120,
            default_top_k=top_k,
            openai_api_key=None,
        )
        db = DatabaseManager(cfg.sqlite_db_path)
        pipeline = RAGPipeline(
            config=cfg,
            vector_store=NumpyVectorStore(),
            db_manager=db,
        )

        paper_reports: list[dict[str, Any]] = []
        all_precision: list[float] = []
        all_recall: list[float] = []
        all_mrr: list[float] = []
        all_relevance: list[float] = []
        all_groundedness: list[float] = []
        all_citation_acc: list[float] = []
        all_answer_f1: list[float] = []
        refusal_total = 0
        refusal_correct = 0

        all_rouge1: list[float] = []
        all_rouge2: list[float] = []
        all_rougel: list[float] = []
        all_cov: list[float] = []
        all_cons: list[float] = []

        try:
            for paper in data["papers"]:
                pdf_path = papers_root / paper["file_name"]
                if not pdf_path.exists():
                    raise FileNotFoundError(
                        f"Missing benchmark PDF: {pdf_path}. Run `python -m benchmarks.download_papers`."
                    )

                t0 = time.perf_counter()
                parsed, chunks = pipeline.ingest_file(pdf_path)
                ingest_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                t_sum = time.perf_counter()
                summary = pipeline.summarize_document(
                    parsed.document_id, max_sentences=6, method="textrank"
                )
                summary_ms = round((time.perf_counter() - t_sum) * 1000.0, 2)

                sum_metrics = evaluator.evaluate_summary(
                    summary=summary,
                    reference_text=paper["reference_summary"],
                    source_text=parsed.full_text,
                )
                all_rouge1.append(sum_metrics.rouge_1.f1)
                all_rouge2.append(sum_metrics.rouge_2.f1)
                all_rougel.append(sum_metrics.rouge_l.f1)
                all_cov.append(sum_metrics.content_coverage)
                all_cons.append(sum_metrics.factual_consistency)

                question_results: list[dict[str, Any]] = []
                for q_spec in paper["questions"]:
                    pipeline.clear_conversation()
                    qa_resp = pipeline.answer_question(
                        question=q_spec["question"],
                        document_id=parsed.document_id,
                        top_k=top_k,
                        remember_turn=False,
                    )

                    if q_spec["is_answerable"]:
                        metrics = evaluator.evaluate_response(
                            qa_resp,
                            expected_pages=q_spec["relevant_pages"],
                            expected_keywords=q_spec["expected_keywords"],
                            expected_answer=q_spec["expected_answer"],
                        )
                        all_precision.append(metrics.precision_at_k)
                        all_recall.append(metrics.recall_at_k)
                        all_mrr.append(metrics.mrr)
                        all_relevance.append(metrics.retrieval_relevance)
                        all_groundedness.append(metrics.groundedness)
                        all_citation_acc.append(metrics.citation_accuracy)
                        all_answer_f1.append(metrics.answer_f1)

                        question_results.append(
                            {
                                "question_id": q_spec["question_id"],
                                "question": q_spec["question"],
                                "is_answerable": True,
                                "expected_answer": q_spec["expected_answer"],
                                "actual_answer": qa_resp.answer,
                                "answer_mode": qa_resp.answer_mode,
                                "refused": qa_resp.refused,
                                "expected_pages": q_spec["relevant_pages"],
                                "retrieved_pages": [
                                    r.chunk.page_number for r in qa_resp.retrieved_results
                                ],
                                "cited_pages": [
                                    c.page_number for c in qa_resp.citations
                                ],
                                "retrieved_passages": [
                                    {
                                        "page_number": r.chunk.page_number,
                                        "chunk_id": r.chunk.chunk_id,
                                        "score": round(r.score, 4),
                                        "excerpt": " ".join(r.chunk.extracted_text.split())[:220],
                                    }
                                    for r in qa_resp.retrieved_results[:2]
                                ],
                                "metrics": {
                                    "precision_at_k": metrics.precision_at_k,
                                    "recall_at_k": metrics.recall_at_k,
                                    "mrr": metrics.mrr,
                                    "retrieval_relevance": metrics.retrieval_relevance,
                                    "groundedness": metrics.groundedness,
                                    "citation_accuracy": metrics.citation_accuracy,
                                    "answer_f1": metrics.answer_f1,
                                },
                            }
                        )
                    else:
                        refusal_total += 1
                        if qa_resp.refused:
                            refusal_correct += 1
                        question_results.append(
                            {
                                "question_id": q_spec["question_id"],
                                "question": q_spec["question"],
                                "is_answerable": False,
                                "expected_answer": q_spec["expected_answer"],
                                "actual_answer": qa_resp.answer,
                                "answer_mode": qa_resp.answer_mode,
                                "refused": qa_resp.refused,
                                "refusal_reason": qa_resp.refusal_reason,
                                "cited_pages": [
                                    c.page_number for c in qa_resp.citations
                                ],
                            }
                        )

                paper_reports.append(
                    {
                        "paper_id": paper["paper_id"],
                        "paper_name": paper["paper_name"],
                        "file_name": paper["file_name"],
                        "arxiv_id": paper["arxiv_id"],
                        "research_topic": paper["research_topic"],
                        "total_pages": parsed.total_pages,
                        "non_empty_pages": parsed.non_empty_pages,
                        "total_chunks": len(chunks),
                        "ingest_ms": ingest_ms,
                        "summary_ms": summary_ms,
                        "summarization_method": summary.summarization_method,
                        "hierarchical_used": summary.hierarchical_used,
                        "executive_summary": (
                            summary.executive_summary.to_dict()
                            if summary.executive_summary
                            else {}
                        ),
                        "key_takeaways_count": len(summary.key_points),
                        "summarization_metrics": {
                            "rouge_1_f1": sum_metrics.rouge_1.f1,
                            "rouge_2_f1": sum_metrics.rouge_2.f1,
                            "rouge_l_f1": sum_metrics.rouge_l.f1,
                            "content_coverage": sum_metrics.content_coverage,
                            "factual_consistency": sum_metrics.factual_consistency,
                        },
                        "questions": question_results,
                    }
                )
        finally:
            db.close()

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    aggregate = {
        "total_papers": len(paper_reports),
        "total_questions": sum(len(p["questions"]) for p in paper_reports),
        "answerable_questions": len(all_recall),
        "unsupported_questions": refusal_total,
        "embedder_backend": "local_hash",
        "vector_store_backend": "numpy",
        "top_k": top_k,
        "retrieval": {
            "avg_precision_at_k": _avg(all_precision),
            "avg_recall_at_k": _avg(all_recall),
            "avg_mrr": _avg(all_mrr),
            "avg_retrieval_relevance": _avg(all_relevance),
        },
        "qa": {
            "avg_groundedness": _avg(all_groundedness),
            "avg_citation_accuracy": _avg(all_citation_acc),
            "avg_answer_token_f1": _avg(all_answer_f1),
            "unsupported_refusal_accuracy": round(
                refusal_correct / refusal_total, 4
            )
            if refusal_total
            else 0.0,
        },
        "summarization": {
            "avg_rouge_1_f1": _avg(all_rouge1),
            "avg_rouge_2_f1": _avg(all_rouge2),
            "avg_rouge_l_f1": _avg(all_rougel),
            "avg_content_coverage": _avg(all_cov),
            "avg_factual_consistency": _avg(all_cons),
        },
    }

    report = {"aggregate": aggregate, "papers": paper_reports}
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_five_paper_evaluation()
    print(json.dumps(result["aggregate"], indent=2))
