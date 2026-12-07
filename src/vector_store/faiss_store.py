"""FAISS vector store adapter for fast dense similarity retrieval."""

from typing import Any

import numpy as np

from src.exceptions import VectorStoreError
from src.models import SearchResult, TextChunk
from src.vector_store.base import BaseVectorStore


class FAISSVectorStore(BaseVectorStore):
    """Stores normalized embeddings in a FAISS IndexFlatIP index."""

    backend_name = "faiss"

    def __init__(self, dimension: int = 384) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise VectorStoreError(
                "faiss-cpu is not installed. Install it via `pip install faiss-cpu`."
            ) from exc

        self._faiss = faiss
        self.dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[TextChunk] = []
        self._vectors: list[np.ndarray] = []

    def add_chunks(
        self, chunks: list[TextChunk], embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunks count and embeddings count must match.")
        if not chunks:
            return

        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.shape[1] != self.dimension:
            self.dimension = arr.shape[1]
            self._rebuild_index([], [])

        self._faiss.normalize_L2(arr)

        # Deduplicate by chunk_id before adding to FAISS index.
        incoming_ids = {c.chunk_id for c in chunks}
        if any(c.chunk_id in incoming_ids for c in self._chunks):
            kept = [
                (c, v)
                for c, v in zip(self._chunks, self._vectors)
                if c.chunk_id not in incoming_ids
            ]
            self._rebuild_index([c for c, _ in kept], [v for _, v in kept])

        self._index.add(arr)
        self._chunks.extend(chunks)
        self._vectors.extend(arr)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        document_id: str | None = None,
    ) -> list[SearchResult]:
        if not self._chunks or not query_embedding or top_k <= 0:
            return []

        q = np.asarray([query_embedding], dtype=np.float32)
        self._faiss.normalize_L2(q)
        fetch_k = len(self._chunks) if document_id else min(top_k, len(self._chunks))
        scores, indices = self._index.search(q, fetch_k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[int(idx)]
            if document_id and chunk.document_id != document_id:
                continue
            results.append(SearchResult(chunk=chunk, score=float(score)))
            if len(results) >= top_k:
                break
        return results

    def delete_document(self, document_id: str) -> int:
        before = len(self._chunks)
        kept = [
            (chunk, vec)
            for chunk, vec in zip(self._chunks, self._vectors)
            if chunk.document_id != document_id
        ]
        self._rebuild_index([c for c, _ in kept], [v for _, v in kept])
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

    def _rebuild_index(
        self, chunks: list[TextChunk], vectors: list[np.ndarray]
    ) -> None:
        self._index = self._faiss.IndexFlatIP(self.dimension)
        self._chunks = chunks
        self._vectors = vectors
        if vectors:
            mat = np.vstack(vectors).astype(np.float32)
            self._index.add(mat)

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._rebuild_index([], [])
