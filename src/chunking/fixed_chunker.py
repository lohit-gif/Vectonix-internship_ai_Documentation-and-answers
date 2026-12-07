"""Fixed-size sliding-window text chunking strategy."""

from src.chunking.base import BaseChunker


class FixedSizeChunker(BaseChunker):
    """Splits text into fixed character windows with configurable overlap."""

    strategy_name = "fixed_size"

    def split_text(self, text: str) -> list[str]:
        """Split text every `chunk_size` characters stepping by `chunk_size - overlap`."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        step = self.chunk_size - self.chunk_overlap
        chunks: list[str] = []
        start = 0

        while start < len(cleaned):
            end = min(len(cleaned), start + self.chunk_size)
            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(cleaned):
                break
            start += step

        return chunks
