"""ChromaDB vector store adapter preserving full RAG metadata and isolation."""

from pathlib import Path
from typing import Any

from src.exceptions import VectorStoreError
from src.models import SearchResult, TextChunk
from src.vector_store.base import BaseVectorStore


class ChromaVectorStore(BaseVectorStore):
    """Stores chunk embeddings and metadata in a persistent or ephemeral ChromaDB."""

    backend_name = "chromadb"

    def __init__(
        self,
        collection_name: str = "document_chunks",
        persist_dir: str | Path | None = None,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb is not installed. Install it via `pip install chromadb`."
            ) from exc

        self._collection_name = collection_name
        if persist_dir is not None:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self, chunks: list[TextChunk], embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunks count and embeddings count must match.")
        if not chunks:
            return

        # Upsert in batches to handle large document collections safely.
        batch_size = 500
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embs = embeddings[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_embs,
                documents=[c.extracted_text for c in batch_chunks],
                metadatas=[c.to_metadata_dict() for c in batch_chunks],
            )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        document_id: str | None = None,
    ) -> list[SearchResult]:
        if not query_embedding or top_k <= 0 or self.count() == 0:
            return []

        where_filter = {"document_id": document_id} if document_id else None
        if where_filter is not None:
            matching = self._collection.get(where=where_filter, include=[])
            available = len(matching.get("ids", []))
            if available == 0:
                return []
            n_results = min(top_k, available)
        else:
            n_results = min(top_k, self.count())

        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[SearchResult] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            chunk = TextChunk(
                chunk_id=str(meta.get("chunk_id", chunk_id)),
                document_id=str(meta.get("document_id", "")),
                document_name=str(meta.get("document_name", "")),
                file_type=str(meta.get("file_type", "pdf")),
                page_number=meta.get("page_number"),
                line_start=meta.get("line_start"),
                line_end=meta.get("line_end"),
                source_reference=str(meta.get("source_reference", "")),
                chunk_index=int(meta.get("chunk_index", 0)),
                extracted_text=text,
                upload_date=str(meta.get("upload_date", "")),
                char_count=int(meta.get("char_count", len(text))),
                strategy=str(meta.get("strategy", "recursive")),
            )
            similarity = max(0.0, 1.0 - float(dist))
            results.append(SearchResult(chunk=chunk, score=similarity))
        return results

    def delete_document(self, document_id: str) -> int:
        existing = self._collection.get(where={"document_id": document_id}, include=[])
        ids = existing.get("ids", [])
        if not ids:
            return 0
        self._collection.delete(where={"document_id": document_id})
        return len(ids)

    def has_document(self, document_id: str) -> bool:
        existing = self._collection.get(
            where={"document_id": document_id}, limit=1, include=[]
        )
        return len(existing.get("ids", [])) > 0

    def list_documents(self) -> list[dict[str, Any]]:
        if self.count() == 0:
            return []
        raw = self._collection.get(include=["metadatas"])
        summary: dict[str, dict[str, Any]] = {}
        for meta in raw.get("metadatas", []) or []:
            doc_id = str(meta.get("document_id", ""))
            if not doc_id:
                continue
            entry = summary.get(doc_id)
            if entry is None:
                summary[doc_id] = {
                    "document_id": doc_id,
                    "document_name": str(meta.get("document_name", "")),
                    "file_type": str(meta.get("file_type", "")),
                    "chunk_count": 1,
                    "upload_date": str(meta.get("upload_date", "")),
                }
            else:
                entry["chunk_count"] += 1
        return list(summary.values())

    def count(self) -> int:
        return int(self._collection.count())

    def clear(self) -> None:
        self._client.delete_collection(name=self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def close(self) -> None:
        """Stop ChromaDB system threads and clear cached client handles."""
        system = getattr(self._client, "_system", None)
        if system is not None and hasattr(system, "stop"):
            try:
                system.stop()
            except Exception:
                pass
        try:
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            pass
