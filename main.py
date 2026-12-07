"""CLI runner for inspecting PDF/TXT extraction, chunking, and RAG queries."""

import argparse
import json
import sys
from pathlib import Path

from src.chunking import evaluate_chunking_strategies
from src.exceptions import DocumentToolError
from src.rag import RAGPipeline


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="AI Document Summarizer & Question Answering Tool CLI"
    )
    parser.add_argument("file_path", help="Path to a .pdf or .txt file.")
    parser.add_argument(
        "--strategy",
        default="recursive",
        choices=["recursive", "fixed_size", "sentence"],
        help="Chunking strategy to use.",
    )
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument("--question", default=None, help="Optional question to ask.")
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Generate a multi-tier Executive Summary & Key Takeaways.",
    )
    parser.add_argument(
        "--summary-method",
        default="textrank",
        choices=["textrank", "tfidf", "generative"],
        help="Summarization algorithm (default: textrank).",
    )
    parser.add_argument(
        "--search",
        default=None,
        help="Run semantic similarity search and return ranked passages.",
    )
    parser.add_argument(
        "--benchmark-chunking",
        action="store_true",
        help="Compare recursive, fixed_size, and sentence chunking on the document.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional JSON file path to export parsed metadata and chunks.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute CLI workflow."""
    args = build_arg_parser().parse_args(argv)
    pipeline = RAGPipeline(
        chunk_strategy=args.strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    try:
        parsed, chunks = pipeline.ingest_file(args.file_path)
    except (DocumentToolError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        pipeline.db.close()
        return 1

    output_data: dict[str, object] = {
        "document": parsed.to_dict(),
        "chunks": [c.to_dict() for c in chunks],
    }

    if args.benchmark_chunking:
        bench = evaluate_chunking_strategies(
            parsed, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
        )
        output_data["chunking_benchmark"] = [
            {
                "strategy": b.strategy,
                "chunk_count": b.chunk_count,
                "avg_chars": b.avg_chars,
                "mid_sentence_breaks": b.mid_sentence_breaks,
                "complete_sentence_rate": b.complete_sentence_rate,
                "elapsed_ms": b.elapsed_ms,
            }
            for b in bench
        ]

    if args.summarize:
        summary = pipeline.summarize_document(
            parsed.document_id, method=args.summary_method
        )
        output_data["summary"] = {
            "summarization_method": summary.summarization_method,
            "is_extractive": summary.is_extractive,
            "hierarchical_used": summary.hierarchical_used,
            "overview": summary.overview,
            "executive_summary": (
                summary.executive_summary.to_dict()
                if summary.executive_summary
                else {}
            ),
            "key_points": summary.key_points,
        }

    if args.search:
        output_data["semantic_search"] = pipeline.retriever.search_passages(
            args.search, document_id=parsed.document_id
        )

    if args.question:
        qa = pipeline.answer_question(args.question, document_id=parsed.document_id)
        output_data["qa"] = {
            "question": qa.question,
            "answer": qa.answer,
            "answer_mode": qa.answer_mode,
            "answer_status": qa.answer_status,
            "refused": qa.refused,
            "refusal_reason": qa.refusal_reason,
            "used_llm": qa.used_llm,
            "confidence": qa.confidence,
            "citations": [
                {
                    "citation_number": c.citation_number,
                    "document_name": c.document_name,
                    "page_number": c.page_number,
                    "source_reference": c.source_reference,
                    "chunk_id": c.chunk_id,
                    "passage": c.passage,
                    "score": c.score,
                }
                for c in qa.citations
            ],
        }

    serialized = json.dumps(output_data, indent=2, ensure_ascii=False)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(serialized, encoding="utf-8")
        print(f"Saved output for '{parsed.document_name}' ({len(chunks)} chunks) -> {out}")
    else:
        print(serialized)

    pipeline.db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
