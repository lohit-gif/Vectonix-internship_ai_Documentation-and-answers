"""Factory and benchmark utilities for comparing chunking strategies."""

import time
from dataclasses import dataclass

from src.chunking.base import BaseChunker
from src.chunking.fixed_chunker import FixedSizeChunker
from src.chunking.recursive_chunker import RecursiveChunker
from src.chunking.sentence_chunker import SentenceChunker
from src.exceptions import ChunkingError
from src.models import ParsedDocument, TextChunk


def create_chunker(
    strategy: str = "recursive",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> BaseChunker:
    """Instantiate a chunker by strategy name."""
    key = strategy.strip().lower()
    mapping: dict[str, type[BaseChunker]] = {
        "recursive": RecursiveChunker,
        "fixed": FixedSizeChunker,
        "fixed_size": FixedSizeChunker,
        "sentence": SentenceChunker,
    }
    cls = mapping.get(key)
    if cls is None:
        raise ChunkingError(
            f"Unknown chunking strategy '{strategy}'. "
            f"Valid options: recursive, fixed_size, sentence."
        )
    return cls(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


@dataclass(slots=True)
class ChunkingBenchmarkResult:
    """Quantitative comparison metrics for a single chunking strategy."""

    strategy: str
    chunk_count: int
    avg_chars: float
    min_chars: int
    max_chars: int
    mid_sentence_breaks: int
    complete_sentence_rate: float
    elapsed_ms: float


def _count_sentence_breaks(chunks: list[TextChunk]) -> tuple[int, float]:
    """Count chunks that end mid-sentence and compute complete-sentence ratio."""
    if not chunks:
        return 0, 1.0
    mid_sentence = 0
    for chunk in chunks:
        text = chunk.extracted_text.rstrip()
        if not text:
            continue
        if text[-1] not in ".!?\"')":
            mid_sentence += 1
    complete_rate = round((len(chunks) - mid_sentence) / len(chunks), 3)
    return mid_sentence, complete_rate


def evaluate_chunking_strategies(
    document: ParsedDocument,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    strategies: tuple[str, ...] = ("recursive", "fixed_size", "sentence"),
) -> list[ChunkingBenchmarkResult]:
    """Run multiple chunking strategies on a document and compare metrics."""
    results: list[ChunkingBenchmarkResult] = []
    for strategy in strategies:
        chunker = create_chunker(
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        start_time = time.perf_counter()
        chunks = chunker.chunk_document(document)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        lengths = [c.char_count for c in chunks]
        mid_sentence, complete_rate = _count_sentence_breaks(chunks)
        results.append(
            ChunkingBenchmarkResult(
                strategy=chunker.strategy_name,
                chunk_count=len(chunks),
                avg_chars=round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
                min_chars=min(lengths) if lengths else 0,
                max_chars=max(lengths) if lengths else 0,
                mid_sentence_breaks=mid_sentence,
                complete_sentence_rate=complete_rate,
                elapsed_ms=round(elapsed_ms, 3),
            )
        )
    return results
