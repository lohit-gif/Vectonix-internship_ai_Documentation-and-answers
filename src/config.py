"""Application configuration settings for the RAG document tool."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class AppConfig:
    """Central configuration loaded from environment variables or defaults."""

    app_name: str = "AI Document Summarizer & Question Answering Tool"
    max_file_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    )
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt")

    # Chunking defaults
    default_chunk_strategy: str = field(
        default_factory=lambda: os.getenv("CHUNK_STRATEGY", "recursive")
    )
    default_chunk_size: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800"))
    )
    default_chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "120"))
    )

    # Embedding and vector database settings
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    vector_store_backend: str = field(
        default_factory=lambda: os.getenv("VECTOR_STORE_BACKEND", "auto")
    )
    chroma_persist_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db"))
    )

    # SQLite metadata database path
    sqlite_db_path: Path = field(
        default_factory=lambda: Path(os.getenv("SQLITE_DB_PATH", "data/metadata.db"))
    )

    # Retrieval, QA & summarization settings
    default_top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    max_context_chars: int = field(
        default_factory=lambda: int(os.getenv("MAX_CONTEXT_CHARS", "3600"))
    )
    qa_min_similarity: float = field(
        default_factory=lambda: float(os.getenv("QA_MIN_SIMILARITY", "0.05"))
    )
    qa_min_term_coverage: float = field(
        default_factory=lambda: float(os.getenv("QA_MIN_TERM_COVERAGE", "0.48"))
    )
    summary_max_sentences: int = field(
        default_factory=lambda: int(os.getenv("SUMMARY_MAX_SENTENCES", "6"))
    )
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "auto")
    )
    llm_api_base: str = field(
        default_factory=lambda: os.getenv("LLM_API_BASE", "https://api.openai.com/v1")
    )
    openai_api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )

    @property
    def max_file_size_bytes(self) -> int:
        """Convert the max file size limit from megabytes to bytes."""
        return self.max_file_size_mb * 1024 * 1024
