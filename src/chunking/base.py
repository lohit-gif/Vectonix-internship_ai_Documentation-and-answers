"""Base chunker interface with page/line-range metadata preservation."""

from abc import ABC, abstractmethod
from bisect import bisect_right

from src.exceptions import ChunkingError
from src.models import ExtractedUnit, ParsedDocument, TextChunk


class BaseChunker(ABC):
    """Abstract base class for text chunkers that preserve RAG metadata."""

    strategy_name: str = "base"

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ChunkingError("chunk_size must be a positive integer.")
        if chunk_overlap < 0:
            raise ChunkingError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ChunkingError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split a block of text into ordered chunk strings."""

    def chunk_document(self, document: ParsedDocument) -> list[TextChunk]:
        """Chunk all extracted units of a ParsedDocument while keeping metadata."""
        all_chunks: list[TextChunk] = []
        global_index = 0

        for unit in document.units:
            unit_chunks = self.chunk_unit(unit, start_index=global_index)
            all_chunks.extend(unit_chunks)
            global_index += len(unit_chunks)

        return all_chunks

    def chunk_unit(self, unit: ExtractedUnit, start_index: int = 0) -> list[TextChunk]:
        """Split a single ExtractedUnit into TextChunk objects with full metadata."""
        text = unit.extracted_text
        if not text.strip():
            return []

        raw_pieces = [piece.strip() for piece in self.split_text(text) if piece.strip()]
        if not raw_pieces:
            return []

        line_offsets = self._build_line_offsets(text) if unit.file_type == "txt" else []
        search_cursor = 0
        chunks: list[TextChunk] = []

        for offset_idx, piece in enumerate(raw_pieces):
            chunk_index = start_index + offset_idx

            if unit.file_type == "pdf":
                page_number = unit.page_number
                line_start = None
                line_end = None
                source_reference = f"page {page_number}"
                chunk_id = f"{unit.document_id}_p{page_number}_c{chunk_index}"
            else:
                page_number = None
                line_start, line_end, search_cursor = self._locate_line_range(
                    full_text=text,
                    piece=piece,
                    line_offsets=line_offsets,
                    base_line=unit.line_start or 1,
                    cursor=search_cursor,
                )
                source_reference = f"lines {line_start}-{line_end}"
                chunk_id = (
                    f"{unit.document_id}_l{line_start}_{line_end}_c{chunk_index}"
                )

            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=unit.document_id,
                    document_name=unit.document_name,
                    file_type=unit.file_type,
                    page_number=page_number,
                    line_start=line_start,
                    line_end=line_end,
                    source_reference=source_reference,
                    chunk_index=chunk_index,
                    extracted_text=piece,
                    upload_date=unit.upload_date,
                    char_count=len(piece),
                    strategy=self.strategy_name,
                )
            )

        return chunks

    @staticmethod
    def _build_line_offsets(text: str) -> list[int]:
        """Return the starting character index of every line in `text`."""
        offsets = [0]
        for idx, ch in enumerate(text):
            if ch == "\n":
                offsets.append(idx + 1)
        return offsets

    @staticmethod
    def _locate_line_range(
        full_text: str,
        piece: str,
        line_offsets: list[int],
        base_line: int,
        cursor: int,
    ) -> tuple[int, int, int]:
        """Map a chunk string back to 1-based start and end line numbers."""
        probe = piece[: min(80, len(piece))]
        pos = full_text.find(probe, max(0, cursor - 250))
        if pos == -1:
            pos = full_text.find(probe)
        if pos == -1:
            pos = cursor

        end_pos = min(len(full_text) - 1, pos + max(0, len(piece) - 1))
        start_line_idx = bisect_right(line_offsets, pos) - 1
        end_line_idx = bisect_right(line_offsets, end_pos) - 1

        line_start = base_line + max(0, start_line_idx)
        line_end = base_line + max(start_line_idx, end_line_idx)
        next_cursor = max(cursor, pos + max(1, len(piece) // 2))
        return line_start, line_end, next_cursor
