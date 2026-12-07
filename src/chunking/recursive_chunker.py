"""Recursive hierarchical text chunking strategy (recommended for PDFs)."""

from src.chunking.base import BaseChunker


class RecursiveChunker(BaseChunker):
    """Splits text recursively using paragraph, line, sentence, and word boundaries."""

    strategy_name = "recursive"
    DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", " ", "")

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        separators: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.separators = separators or self.DEFAULT_SEPARATORS

    def split_text(self, text: str) -> list[str]:
        """Split text respecting natural boundaries and preserving overlap."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        raw_segments = self._recursive_split(cleaned, self.separators)
        return self._merge_with_overlap(raw_segments)

    def _recursive_split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return self._hard_split(text)

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return self._hard_split(text)

        if sep not in text:
            return self._recursive_split(text, remaining_seps)

        parts = text.split(sep)
        pieces: list[str] = []
        for idx, part in enumerate(parts):
            # Re-attach sentence/word delimiter so grammar stays intact.
            piece = part if idx == len(parts) - 1 else f"{part}{sep}"
            if not piece.strip():
                continue
            if len(piece) <= self.chunk_size:
                pieces.append(piece)
            else:
                pieces.extend(self._recursive_split(piece, remaining_seps))

        return pieces

    def _hard_split(self, text: str) -> list[str]:
        return [
            text[i : i + self.chunk_size]
            for i in range(0, len(text), self.chunk_size)
            if text[i : i + self.chunk_size].strip()
        ]

    def _merge_with_overlap(self, segments: list[str]) -> list[str]:
        """Combine small atomic pieces up to `chunk_size` and carry overlap forward."""
        chunks: list[str] = []
        current = ""

        for segment in segments:
            seg = segment.strip()
            if not seg:
                continue

            candidate = f"{current} {seg}".strip() if current else seg
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                    overlap_tail = self._tail_for_overlap(current)
                    combined = f"{overlap_tail} {seg}".strip() if overlap_tail else seg
                    if len(combined) <= self.chunk_size:
                        current = combined
                    else:
                        current = seg[: self.chunk_size]
                else:
                    current = seg[: self.chunk_size]

        if current.strip():
            chunks.append(current.strip())

        return chunks

    def _tail_for_overlap(self, text: str) -> str:
        if self.chunk_overlap <= 0:
            return ""
        tail = text[-self.chunk_overlap :].lstrip()
        # Snap forward to a word boundary when possible so we don't start mid-word.
        space_idx = tail.find(" ")
        if 0 < space_idx < len(tail) - 1:
            return tail[space_idx + 1 :].strip()
        return tail.strip()
