"""CLI entry point for Milestone 1: PDF Parser with Page Tracking."""

import argparse
import json
import sys
from pathlib import Path

from src.pdf_parser import PDFParser, PDFParserError


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    arg_parser = argparse.ArgumentParser(
        description="Parse a PDF file and extract page-tracked text with RAG metadata."
    )
    arg_parser.add_argument("pdf_path", help="Path to the input PDF file.")
    arg_parser.add_argument(
        "-o",
        "--output",
        help="Optional path to save the parsed JSON output.",
        default=None,
    )
    arg_parser.add_argument(
        "--rag-records",
        action="store_true",
        help="Output only the flat list of {text, metadata} RAG records.",
    )
    arg_parser.add_argument(
        "--raw-whitespace",
        action="store_true",
        help="Disable whitespace normalization on extracted page text.",
    )
    return arg_parser


def main(argv: list[str] | None = None) -> int:
    """Run the PDF parser CLI and print or save JSON output."""
    args = build_arg_parser().parse_args(argv)
    parser = PDFParser(normalize_whitespace=not args.raw_whitespace)

    try:
        parsed = parser.parse(args.pdf_path)
    except PDFParserError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = parsed.to_rag_records() if args.rag_records else parsed.to_dict()
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized, encoding="utf-8")
        print(
            f"Parsed {parsed.non_empty_pages}/{parsed.total_pages} non-empty pages "
            f"(skipped empty: {parsed.skipped_empty_pages}) -> {output_path}"
        )
    else:
        print(serialized)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
