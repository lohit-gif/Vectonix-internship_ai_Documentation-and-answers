"""Dedicated semantic search module converting queries to embeddings and ranking chunks."""

from typing import Any

from src.embeddings import EmbeddingGenerator
from src.models import SearchResult
from src.vector_store import VectorDBManager


class SemanticRetriever:
    """Performs semantic similarity search across indexed document chunks."""

    def __init__(
        self,
        embedder: EmbeddingGenerator,
        db_manager: VectorDBManager,
    ) -> None:
        self.embedder = embedder
        self.db_manager = db_manager

    def search(
        self,
        query: str,
        top_k: int = 4,
        document_id: str | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Embed `query`, search vector DB, and return ranked SearchResult items."""
        clean_query = query.strip()
        if not clean_query or top_k <= 0:
            return []

        query_embedding = self.embedder.embed_query(clean_query)
        results = self.db_manager.search_similar(
            query_embedding=query_embedding,
            top_k=top_k,
            document_id=document_id,
            min_score=min_score,
        )
        return sorted(results, key=lambda r: r.score, reverse=True)

    def search_passages(
        self,
        query: str,
        top_k: int = 4,
        document_id: str | None = None,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Return ranked passages with document names, page numbers, and scores."""
        hits = self.search(
            query=query,
            top_k=top_k,
            document_id=document_id,
            min_score=min_score,
        )
        return [hit.to_dict() for hit in hits]
