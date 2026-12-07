"""Sentence-based chunking strategy."""

import re

from src.chunking.base import BaseChunker

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


class SentenceChunker(BaseChunker):
    """Groups complete sentences into chunks up to `chunk_size` with overlap."""

    strategy_name = "sentence"

    def split_text(self, text: str) -> list[str]:
        """Split text on sentence boundaries and pack sentences up to `chunk_size`."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        sentences = [
            s.strip()
            for s in _SENTENCE_BOUNDARY_RE.split(cleaned.replace("\n", " "))
            if s.strip()
        ]
        if not sentences:
            return []

        chunks: list[str] = []
        current_sentences: list[str] = []
        current_len = 0

        for sentence in sentences:
            # Handle a single sentence that exceeds chunk_size.
            if len(sentence) > self.chunk_size:
                if current_sentences:
                    chunks.append(" ".join(current_sentences))
                    current_sentences = []
                    current_len = 0
                step = self.chunk_size - self.chunk_overlap
                for i in range(0, len(sentence), step):
                    part = sentence[i : i + self.chunk_size].strip()
                    if part:
                        chunks.append(part)
                continue

            added_len = len(sentence) + (1 if current_sentences else 0)
            if current_len + added_len <= self.chunk_size:
                current_sentences.append(sentence)
                current_len += added_len
            else:
                chunks.append(" ".join(current_sentences))
                # Carry trailing sentences up to chunk_overlap for context continuity.
                overlap_sentences: list[str] = []
                overlap_len = 0
                for prev in reversed(current_sentences):
                    if overlap_len + len(prev) + 1 <= self.chunk_overlap:
                        overlap_sentences.insert(0, prev)
                        overlap_len += len(prev) + 1
                    else:
                        break
                current_sentences = overlap_sentences + [sentence]
                current_len = len(" ".join(current_sentences))

        if current_sentences:
            chunks.append(" ".join(current_sentences))

        return chunks
