"""Embedding generation module with SentenceTransformers, batching, and error handling."""

import hashlib
import re
from typing import Callable, Sequence

import numpy as np

from src.exceptions import EmbeddingError
from src.models import ProcessingStatus, TextChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class LocalHashEmbedder:
    """Lightweight deterministic NumPy embedder using word and trigram hashing.

    Provides zero-dependency L2-normalized dense vectors (dimension=384) when
    `sentence-transformers` is unavailable in offline or constrained setups.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of strings into an L2-normalized float32 matrix."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            if not isinstance(text, str):
                raise EmbeddingError(
                    f"Expected string input at index {row_idx}, got {type(text).__name__}."
                )
            tokens = _TOKEN_RE.findall(text.lower())
            if not tokens:
                continue

            features: list[tuple[str, float]] = []
            for tok in tokens:
                features.append((f"w:{tok}", 1.5))
                if len(tok) >= 3:
                    for i in range(len(tok) - 2):
                        features.append((f"c:{tok[i : i + 3]}", 0.5))
            for i in range(len(tokens) - 1):
                features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.0))

            for feat, weight in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                raw_int = int.from_bytes(digest, "little")
                bucket = raw_int % self.dimension
                sign = 1.0 if ((raw_int >> 1) & 1) == 0 else -1.0
                matrix[row_idx, bucket] += sign * weight

            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm

        return matrix


class EmbeddingGenerator:
    """Unified embedding pipeline using SentenceTransformers with batched encoding."""

    VALID_BACKENDS = ("auto", "sentence_transformers", "local_hash")

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        backend: str = "auto",
        default_batch_size: int = 32,
    ) -> None:
        if backend not in self.VALID_BACKENDS:
            raise EmbeddingError(
                f"Unknown embedding backend '{backend}'. "
                f"Valid options: {', '.join(self.VALID_BACKENDS)}."
            )
        if default_batch_size <= 0:
            raise EmbeddingError("default_batch_size must be a positive integer.")

        self.model_name = model_name
        self.requested_backend = backend
        self.default_batch_size = default_batch_size
        self.active_backend = "local_hash"
        self.dimension = 384
        self._st_model = None
        self._fallback = LocalHashEmbedder(dimension=384)
        self.load_warning: str | None = None

        if backend in ("auto", "sentence_transformers"):
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(model_name)
                self.active_backend = "sentence_transformers"
                if hasattr(self._st_model, "get_embedding_dimension"):
                    dim = self._st_model.get_embedding_dimension()
                else:
                    dim = self._st_model.get_sentence_embedding_dimension()
                if dim:
                    self.dimension = int(dim)
            except Exception as exc:
                if backend == "sentence_transformers":
                    raise EmbeddingError(
                        f"Failed to load SentenceTransformer model '{model_name}': {exc}"
                    ) from exc
                self.load_warning = (
                    f"SentenceTransformers unavailable ({exc}); "
                    "using deterministic local hash embeddings."
                )
                self.active_backend = "local_hash"

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
        progress_callback: Callable[[ProcessingStatus], None] | None = None,
    ) -> list[list[float]]:
        """Generate normalized embedding vectors in mini-batches for large collections."""
        if not texts:
            return []

        eff_batch = self.default_batch_size if batch_size is None else batch_size
        if eff_batch <= 0:
            raise EmbeddingError("batch_size must be a positive integer.")

        for idx, item in enumerate(texts):
            if not isinstance(item, str):
                raise EmbeddingError(
                    f"All inputs must be strings; item at index {idx} is {type(item).__name__}."
                )

        total = len(texts)
        all_vectors: list[list[float]] = []

        for start in range(0, total, eff_batch):
            batch = list(texts[start : start + eff_batch])
            try:
                if self._st_model is not None:
                    arr = np.asarray(
                        self._st_model.encode(
                            batch,
                            batch_size=eff_batch,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                        ),
                        dtype=np.float32,
                    )
                else:
                    arr = self._fallback.encode(batch)
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    f"Embedding generation failed for batch starting at {start}: {exc}"
                ) from exc

            if not np.all(np.isfinite(arr)):
                raise EmbeddingError("Generated embeddings contain NaN or Inf values.")

            all_vectors.extend(arr.tolist())

            if progress_callback:
                processed = min(total, start + len(batch))
                progress_callback(
                    ProcessingStatus(
                        stage="embedding",
                        message=f"Embedded {processed}/{total} chunks...",
                        progress=processed / total,
                    )
                )

        return all_vectors

    def embed_chunks(
        self,
        chunks: Sequence[TextChunk],
        batch_size: int | None = None,
        progress_callback: Callable[[ProcessingStatus], None] | None = None,
    ) -> list[list[float]]:
        """Convert a collection of TextChunk objects (single or multi-doc) to embeddings."""
        if not chunks:
            return []
        return self.embed_texts(
            [chunk.extracted_text for chunk in chunks],
            batch_size=batch_size,
            progress_callback=progress_callback,
        )

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding vector for a user search query."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingError("Query text must be a non-empty string.")
        vectors = self.embed_texts([query.strip()])
        return vectors[0]
