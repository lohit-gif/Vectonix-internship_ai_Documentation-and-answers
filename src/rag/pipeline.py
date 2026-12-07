"""End-to-end RAG pipeline: ingestion, retrieval, grounded QA, and citations."""

from pathlib import Path
from typing import Any, Callable

from src.chunking import create_chunker
from src.citations import CitationGenerator
from src.config import AppConfig
from src.database import DatabaseManager
from src.embeddings import EmbeddingGenerator
from src.models import (
    ConversationTurn,
    IndexingResult,
    ParsedDocument,
    ProcessingStatus,
    QAResponse,
    SearchResult,
    SummaryResult,
    TextChunk,
)
from src.rag.qa_engine import GroundedQAEngine, INSUFFICIENT_INFO_MESSAGE
from src.rag.query_processor import QuestionProcessor
from src.rag.retriever import SemanticRetriever
from src.summarization import DocumentSummarizer
from src.text_extraction import DocumentExtractor
from src.vector_store import BaseVectorStore, VectorDBManager, create_vector_store


class RAGPipeline:
    """Coordinates ingestion, vector indexing, retrieval, grounded QA, and citations."""

    def __init__(
        self,
        config: AppConfig | None = None,
        chunk_strategy: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        vector_store: BaseVectorStore | None = None,
        db_manager: DatabaseManager | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.chunk_strategy = chunk_strategy or self.config.default_chunk_strategy
        self.chunk_size = chunk_size or self.config.default_chunk_size
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else self.config.default_chunk_overlap
        )

        self.extractor = DocumentExtractor(self.config)
        self.chunker = create_chunker(
            strategy=self.chunk_strategy,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.embedder = EmbeddingGenerator(model_name=self.config.embedding_model_name)
        self.vector_store = vector_store or create_vector_store(
            backend=self.config.vector_store_backend,
            persist_dir=self.config.chroma_persist_dir,
        )
        self.vector_db_manager = VectorDBManager(self.vector_store)
        self.retriever = SemanticRetriever(self.embedder, self.vector_db_manager)
        self.db = db_manager or DatabaseManager(self.config.sqlite_db_path)
        self.summarizer = DocumentSummarizer(
            api_key=self.config.openai_api_key,
            model=self.config.openai_model,
        )
        self.citation_generator = CitationGenerator()
        self.question_processor = QuestionProcessor()
        self.qa_engine = GroundedQAEngine(
            config=self.config,
            citation_generator=self.citation_generator,
        )
        self._documents_cache: dict[str, ParsedDocument] = {}
        self.conversation_history: list[ConversationTurn] = []
        self.last_indexing_result: IndexingResult | None = None

    def reconfigure_chunking(
        self, strategy: str, chunk_size: int, chunk_overlap: int
    ) -> None:
        """Update chunking settings for future document ingestions."""
        self.chunk_strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunker = create_chunker(
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def clear_conversation(self) -> None:
        """Reset multi-turn follow-up conversation memory."""
        self.conversation_history.clear()

    def ingest_file(
        self,
        file_path: str | Path,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
        overwrite: bool = False,
    ) -> tuple[ParsedDocument, list[TextChunk]]:
        """Run full ingestion pipeline for a local PDF or TXT file."""
        parsed = self.extractor.extract_from_path(
            file_path, status_callback=status_callback
        )
        return self._index_parsed_document(
            parsed, status_callback=status_callback, overwrite=overwrite
        )

    def ingest_uploaded_file(
        self,
        uploaded_file: Any,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
        overwrite: bool = False,
    ) -> tuple[ParsedDocument, list[TextChunk]]:
        """Run full ingestion pipeline for a Streamlit UploadedFile object."""
        parsed = self.extractor.extract_from_uploaded_file(
            uploaded_file, status_callback=status_callback
        )
        return self._index_parsed_document(
            parsed, status_callback=status_callback, overwrite=overwrite
        )

    def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
        overwrite: bool = False,
    ) -> tuple[ParsedDocument, list[TextChunk]]:
        """Run full ingestion pipeline from raw bytes and filename."""
        parsed = self.extractor.extract_from_bytes(
            filename=filename, raw_bytes=raw_bytes, status_callback=status_callback
        )
        return self._index_parsed_document(
            parsed, status_callback=status_callback, overwrite=overwrite
        )

    def _index_parsed_document(
        self,
        parsed: ParsedDocument,
        status_callback: Callable[[ProcessingStatus], None] | None = None,
        overwrite: bool = False,
    ) -> tuple[ParsedDocument, list[TextChunk]]:
        if not overwrite and self.vector_db_manager.document_exists(parsed.document_id):
            existing_chunks = self.db.get_chunks(parsed.document_id)
            self.last_indexing_result = IndexingResult(
                document_id=parsed.document_id,
                document_name=parsed.document_name,
                indexed_count=0,
                skipped_duplicate=True,
                backend=self.vector_store.backend_name,
                message=(
                    f"Duplicate prevented: '{parsed.document_name}' ({parsed.document_id}) "
                    "is already indexed."
                ),
            )
            self._documents_cache[parsed.document_id] = parsed
            if status_callback:
                status_callback(
                    ProcessingStatus(
                        stage="completed",
                        message=self.last_indexing_result.message,
                        progress=1.0,
                    )
                )
            return parsed, existing_chunks

        if status_callback:
            status_callback(
                ProcessingStatus(
                    stage="chunking",
                    message=f"Chunking '{parsed.document_name}' ({self.chunk_strategy})...",
                    progress=0.65,
                )
            )
        chunks = self.chunker.chunk_document(parsed)

        if status_callback:
            status_callback(
                ProcessingStatus(
                    stage="embedding",
                    message=f"Generating embeddings for {len(chunks)} chunks...",
                    progress=0.80,
                )
            )
        embeddings = self.embedder.embed_chunks(chunks)

        if status_callback:
            status_callback(
                ProcessingStatus(
                    stage="indexing",
                    message="Storing vectors and metadata in database...",
                    progress=0.92,
                )
            )
        self.last_indexing_result = self.vector_db_manager.index_document(
            document_id=parsed.document_id,
            document_name=parsed.document_name,
            chunks=chunks,
            embeddings=embeddings,
            overwrite=overwrite,
        )
        self.db.save_document(parsed, chunks)
        self._documents_cache[parsed.document_id] = parsed

        if status_callback:
            status_callback(
                ProcessingStatus(
                    stage="completed",
                    message=f"Indexed {len(chunks)} chunks for '{parsed.document_name}'.",
                    progress=1.0,
                )
            )
        return parsed, chunks

    def delete_document(self, document_id: str) -> int:
        """Delete a document from vector store, SQLite database, and cache."""
        removed_vectors = self.vector_db_manager.delete_document(document_id)
        self.db.delete_document(document_id)
        self._documents_cache.pop(document_id, None)
        return removed_vectors

    def load_stored_documents_into_vector_store(self) -> int:
        """Re-index persisted SQLite chunks when using an ephemeral vector backend."""
        docs = self.db.list_documents()
        total_loaded = 0
        for doc in docs:
            doc_id = doc["document_id"]
            if self.vector_db_manager.document_exists(doc_id):
                continue
            chunks = self.db.get_chunks(doc_id)
            if not chunks:
                continue
            embeddings = self.embedder.embed_chunks(chunks)
            res = self.vector_db_manager.index_document(
                document_id=doc_id,
                document_name=doc["document_name"],
                chunks=chunks,
                embeddings=embeddings,
                overwrite=False,
            )
            total_loaded += res.indexed_count
        return total_loaded

    def summarize_document(
        self,
        document_id: str,
        max_sentences: int | None = None,
        method: str = "textrank",
    ) -> SummaryResult:
        """Generate a multi-tier summary for an ingested document."""
        chunks = self.db.get_chunks(document_id)
        doc = self._documents_cache.get(document_id)
        if doc is None:
            meta = self.db.get_document(document_id)
            doc_name = meta["document_name"] if meta else document_id
            doc = ParsedDocument(
                document_id=document_id,
                document_name=doc_name,
                file_type=meta["file_type"] if meta else "pdf",
                file_size_bytes=meta["file_size_bytes"] if meta else 0,
                upload_date=meta["upload_date"] if meta else "",
                total_pages=meta["total_pages"] if meta else 0,
                non_empty_pages=meta["non_empty_pages"] if meta else 0,
                skipped_empty_pages=[],
                units=[],
            )
        return self.summarizer.summarize(
            document=doc,
            chunks=chunks,
            max_sentences=max_sentences or self.config.summary_max_sentences,
            method=method,
        )

    def retrieve(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Perform semantic vector search for a user query."""
        k = top_k or self.config.default_top_k
        return self.retriever.search(
            query=question,
            top_k=k,
            document_id=document_id,
            min_score=min_score,
        )

    def answer_question(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int | None = None,
        conversation_history: list[ConversationTurn] | None = None,
        remember_turn: bool = True,
    ) -> QAResponse:
        """Execute full 9-stage RAG QA pipeline with grounding, refusal, and citations."""
        history = (
            conversation_history
            if conversation_history is not None
            else self.conversation_history
        )
        processed = self.question_processor.process(question, history=history)

        if processed.is_ambiguous:
            response = self.qa_engine.generate_answer(
                processed=processed,
                results=[],
                history=history,
            )
        elif self.vector_db_manager.total_chunks() == 0:
            response = QAResponse(
                question=processed.normalized_question,
                answer=INSUFFICIENT_INFO_MESSAGE,
                citations=[],
                retrieved_results=[],
                confidence=0.0,
                used_llm=False,
                answer_mode="refusal",
                refused=True,
                refusal_reason="empty_knowledge_base",
                answer_status="refused",
            )
        else:
            results = self.retrieve(
                processed.resolved_question,
                document_id=document_id,
                top_k=top_k,
            )
            response = self.qa_engine.generate_answer(
                processed=processed,
                results=results,
                history=history,
            )

        self.db.log_qa(
            document_id=document_id,
            question=processed.normalized_question or question,
            answer=response.answer,
            citations=[
                {
                    "citation_number": c.citation_number,
                    "document_name": c.document_name,
                    "source_reference": c.source_reference,
                    "chunk_id": c.chunk_id,
                    "passage": c.passage,
                    "score": c.score,
                    "page_number": c.page_number,
                }
                for c in response.citations
            ],
            confidence=response.confidence,
        )

        if remember_turn and not response.refused:
            self.conversation_history.append(
                ConversationTurn(
                    question=processed.resolved_question,
                    answer=response.answer,
                    document_id=document_id,
                    source_references=[c.source_reference for c in response.citations],
                )
            )

        return response
