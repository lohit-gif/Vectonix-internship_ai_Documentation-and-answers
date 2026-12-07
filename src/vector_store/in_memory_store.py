"""Lightweight NumPy cosine-similarity vector store (always available)."""

from typing import Any

import numpy as np

from src.exceptions import VectorStoreError
from src.models import SearchResult, TextChunk
from src.vector_store.base import BaseVectorStore


class NumpyVectorStore(BaseVectorStore):
    """In-memory vector store using normalized cosine similarity via NumPy."""

    backend_name = "numpy"

    def __init__(self) -> None:
        self._chunks: list[TextChunk] = []
        self._vectors: list[np.ndarray] = []

    def add_chunks(
        self, chunks: list[TextChunk], embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunks count and embeddings count must match.")
        if not chunks:
            return

        existing_ids = {c.chunk_id: idx for idx, c in enumerate(self._chunks)}
        for chunk, emb in zip(chunks, embeddings):
            vec = np.asarray(emb, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = vec / norm

            if chunk.chunk_id in existing_ids:
                idx = existing_ids[chunk.chunk_id]
                self._chunks[idx] = chunk
                self._vectors[idx] = vec
            else:
                existing_ids[chunk.chunk_id] = len(self._chunks)
                self._chunks.append(chunk)
                self._vectors.append(vec)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        document_id: str | None = None,
    ) -> list[SearchResult]:
        if not self._chunks or not query_embedding or top_k <= 0:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            q_vec = q_vec / q_norm

        candidates = [
            (chunk, vec)
            for chunk, vec in zip(self._chunks, self._vectors)
            if document_id is None or chunk.document_id == document_id
        ]
        if not candidates:
            return []

        matrix = np.vstack([vec for _, vec in candidates])
        scores = matrix @ q_vec
        ranked_indices = np.argsort(-scores)[:top_k]

        return [
            SearchResult(chunk=candidates[int(idx)][0], score=float(scores[int(idx)]))
            for idx in ranked_indices
        ]

    def delete_document(self, document_id: str) -> int:
        before = len(self._chunks)
        kept = [
            (chunk, vec)
            for chunk, vec in zip(self._chunks, self._vectors)
            if chunk.document_id != document_id
        ]
        self._chunks = [c for c, _ in kept]
        self._vectors = [v for _, v in kept]
        return before - len(self._chunks)

    def has_document(self, document_id: str) -> bool:
        return any(c.document_id == document_id for c in self._chunks)

    def list_documents(self) -> list[dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for chunk in self._chunks:
            entry = summary.get(chunk.document_id)
            if entry is None:
                summary[chunk.document_id] = {
                    "document_id": chunk.document_id,
                    "document_name": chunk.document_name,
                    "file_type": chunk.file_type,
                    "chunk_count": 1,
                    "upload_date": chunk.upload_date,
                }
            else:
                entry["chunk_count"] += 1
        return list(summary.values())

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()
