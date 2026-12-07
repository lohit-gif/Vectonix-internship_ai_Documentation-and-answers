"""Factory for creating the configured vector database backend."""

from pathlib import Path

from src.exceptions import VectorStoreError
from src.vector_store.base import BaseVectorStore
from src.vector_store.chroma_store import ChromaVectorStore
from src.vector_store.faiss_store import FAISSVectorStore
from src.vector_store.in_memory_store import NumpyVectorStore


def create_vector_store(
    backend: str = "auto",
    persist_dir: str | Path | None = None,
) -> BaseVectorStore:
    """Create a vector store instance (`auto`, `chromadb`, `faiss`, or `numpy`)."""
    choice = backend.strip().lower()

    if choice == "numpy":
        return NumpyVectorStore()

    if choice == "chromadb":
        return ChromaVectorStore(persist_dir=persist_dir)

    if choice == "faiss":
        return FAISSVectorStore()

    if choice == "auto":
        for candidate in (
            lambda: ChromaVectorStore(persist_dir=persist_dir),
            lambda: FAISSVectorStore(),
            lambda: NumpyVectorStore(),
        ):
            try:
                return candidate()
            except VectorStoreError:
                continue

    raise VectorStoreError(
        f"Unsupported vector store backend '{backend}'. "
        "Choose from: auto, chromadb, faiss, numpy."
    )
