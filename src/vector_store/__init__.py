"""Vector database adapters and management functions (ChromaDB, FAISS, NumPy)."""

from .base import BaseVectorStore
from .chroma_store import ChromaVectorStore
from .factory import create_vector_store
from .faiss_store import FAISSVectorStore
from .in_memory_store import NumpyVectorStore
from .manager import VectorDBManager

__all__ = [
    "BaseVectorStore",
    "ChromaVectorStore",
    "FAISSVectorStore",
    "NumpyVectorStore",
    "VectorDBManager",
    "create_vector_store",
]
