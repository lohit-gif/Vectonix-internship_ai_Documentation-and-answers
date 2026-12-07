"""Abstract base interface for vector database implementations."""

from abc import ABC, abstractmethod
from typing import Any

from src.models import SearchResult, TextChunk


class BaseVectorStore(ABC):
    """Contract implemented by ChromaDB, FAISS, and NumPy vector stores."""

    backend_name: str = "base"

    @abstractmethod
    def add_chunks(
        self, chunks: list[TextChunk], embeddings: list[list[float]]
    ) -> None:
        """Insert chunk vectors and metadata into the store."""

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        document_id: str | None = None,
    ) -> list[SearchResult]:
        """Return top-k most similar chunks, optionally filtered by document_id."""

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Remove all stored chunks belonging to `document_id` and return removed count."""

    @abstractmethod
    def has_document(self, document_id: str) -> bool:
        """Return True if at least one chunk for `document_id` is indexed."""

    @abstractmethod
    def list_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for every indexed document."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of indexed chunks."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all indexed vectors and metadata from the store."""
