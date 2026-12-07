"""Dedicated vector database management functions (deduplication, deletion, isolation)."""

from typing import Any

from src.exceptions import VectorStoreError
from src.models import IndexingResult, SearchResult, TextChunk
from src.vector_store.base import BaseVectorStore


class VectorDBManager:
    """High-level manager enforcing duplicate prevention, isolation, and CRUD."""

    def __init__(self, store: BaseVectorStore) -> None:
        self.store = store

    def document_exists(self, document_id: str) -> bool:
        """Check whether a document ID is already indexed in the vector database."""
        return self.store.has_document(document_id)

    def index_document(
        self,
        document_id: str,
        document_name: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        overwrite: bool = False,
    ) -> IndexingResult:
        """Index a document's chunks while preventing accidental duplicate indexing."""
        if not chunks:
            return IndexingResult(
                document_id=document_id,
                document_name=document_name,
                indexed_count=0,
                skipped_duplicate=False,
                backend=self.store.backend_name,
                message="No chunks provided for indexing.",
            )

        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        if self.document_exists(document_id):
            if not overwrite:
                return IndexingResult(
                    document_id=document_id,
                    document_name=document_name,
                    indexed_count=0,
                    skipped_duplicate=True,
                    backend=self.store.backend_name,
                    message=(
                        f"Document '{document_name}' ({document_id}) is already indexed. "
                        "Skipped duplicate indexing."
                    ),
                )
            self.store.delete_document(document_id)

        self.store.add_chunks(chunks, embeddings)
        return IndexingResult(
            document_id=document_id,
            document_name=document_name,
            indexed_count=len(chunks),
            skipped_duplicate=False,
            backend=self.store.backend_name,
            message=f"Indexed {len(chunks)} chunk(s) for '{document_name}'.",
        )

    def search_similar(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        document_id: str | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Search vector store and return ranked results filtered by document_id & min_score."""
        if not query_embedding:
            return []
        results = self.store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            document_id=document_id,
        )
        filtered = [r for r in results if r.score >= min_score]
        filtered.sort(key=lambda r: r.score, reverse=True)
        return filtered

    def delete_document(self, document_id: str) -> int:
        """Delete all vectors and metadata associated with `document_id`."""
        return self.store.delete_document(document_id)

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        """List every document currently stored in the vector index."""
        return self.store.list_documents()

    def total_chunks(self) -> int:
        """Return total indexed chunk count across all documents."""
        return self.store.count()

    def clear_all(self) -> None:
        """Clear all indexed documents from the vector store."""
        self.store.clear()
