"""Shared data models used across extraction, chunking, RAG, and evaluation."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class ProcessingStatus:
    """Progress update emitted during document upload and ingestion."""

    stage: str
    message: str
    progress: float  # 0.0 to 1.0


@dataclass(slots=True)
class ExtractedUnit:
    """One extracted segment of a document (a PDF page or a TXT file block).

    For PDFs, `page_number` holds the 1-based physical page number and
    `source_reference` is `"page <N>"`.
    For TXT files, `page_number` is `None` and `source_reference` uses
    line ranges such as `"lines 1-42"`.
    """

    document_id: str
    document_name: str
    file_type: str
    extracted_text: str
    upload_date: str
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    source_reference: str = ""
    char_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.char_count:
            self.char_count = len(self.extracted_text)
        if not self.source_reference:
            if self.page_number is not None:
                self.source_reference = f"page {self.page_number}"
            elif self.line_start is not None and self.line_end is not None:
                self.source_reference = f"lines {self.line_start}-{self.line_end}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the extracted unit into a dictionary."""
        return asdict(self)


@dataclass(slots=True)
class ParsedDocument:
    """Complete extraction result for an uploaded PDF or TXT file."""

    document_id: str
    document_name: str
    file_type: str
    file_size_bytes: int
    upload_date: str
    total_pages: int
    non_empty_pages: int
    skipped_empty_pages: list[int]
    units: list[ExtractedUnit]
    is_scanned: bool = False
    ocr_required: bool = False
    warnings: list[str] = field(default_factory=list)
    document_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Join all extracted units into a single string."""
        return "\n\n".join(unit.extracted_text for unit in self.units)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the parsed document and all extracted units."""
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "file_type": self.file_type,
            "file_size_bytes": self.file_size_bytes,
            "upload_date": self.upload_date,
            "total_pages": self.total_pages,
            "non_empty_pages": self.non_empty_pages,
            "skipped_empty_pages": self.skipped_empty_pages,
            "is_scanned": self.is_scanned,
            "ocr_required": self.ocr_required,
            "warnings": self.warnings,
            "document_metadata": self.document_metadata,
            "units": [u.to_dict() for u in self.units],
        }


@dataclass(slots=True)
class TextChunk:
    """A single RAG-ready text chunk with preserved source and page/line metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    file_type: str
    extracted_text: str
    upload_date: str
    chunk_index: int
    strategy: str
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    source_reference: str = ""
    char_count: int = 0

    def __post_init__(self) -> None:
        if not self.char_count:
            self.char_count = len(self.extracted_text)
        if not self.source_reference:
            if self.page_number is not None:
                self.source_reference = f"page {self.page_number}"
            elif self.line_start is not None and self.line_end is not None:
                self.source_reference = f"lines {self.line_start}-{self.line_end}"

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return primitive-typed metadata safe for ChromaDB, FAISS, and SQLite."""
        meta: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "file_type": self.file_type,
            "upload_date": self.upload_date,
            "chunk_index": self.chunk_index,
            "strategy": self.strategy,
            "source_reference": self.source_reference,
            "char_count": self.char_count,
        }
        if self.page_number is not None:
            meta["page_number"] = self.page_number
        if self.line_start is not None:
            meta["line_start"] = self.line_start
        if self.line_end is not None:
            meta["line_end"] = self.line_end
        return meta

    def to_dict(self) -> dict[str, Any]:
        """Return full JSON-serializable chunk dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "file_type": self.file_type,
            "page_number": self.page_number,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "source_reference": self.source_reference,
            "chunk_index": self.chunk_index,
            "extracted_text": self.extracted_text,
            "upload_date": self.upload_date,
            "char_count": self.char_count,
            "strategy": self.strategy,
        }


@dataclass(slots=True)
class SearchResult:
    """Chunk returned by vector similarity search with similarity score."""

    chunk: TextChunk
    score: float

    def to_dict(self) -> dict[str, Any]:
        """Return search hit with original document name, page number, and passage."""
        return {
            "document_id": self.chunk.document_id,
            "document_name": self.chunk.document_name,
            "page_number": self.chunk.page_number,
            "source_reference": self.chunk.source_reference,
            "chunk_id": self.chunk.chunk_id,
            "passage": self.chunk.extracted_text,
            "score": round(self.score, 4),
        }


@dataclass(slots=True)
class IndexingResult:
    """Outcome of indexing a document's chunks into the vector database."""

    document_id: str
    document_name: str
    indexed_count: int
    skipped_duplicate: bool
    backend: str
    message: str


@dataclass(slots=True)
class ExecutiveSummary:
    """Structured six-part executive summary grounded in source text."""

    main_topic: str
    research_objective: str
    important_concepts: str
    research_methodology: str
    major_findings: str
    conclusion: str

    def to_dict(self) -> dict[str, str]:
        """Serialize executive summary sections."""
        return {
            "Main Topic": self.main_topic,
            "Research Objective": self.research_objective,
            "Important Concepts": self.important_concepts,
            "Research Methodology": self.research_methodology,
            "Major Findings": self.major_findings,
            "Conclusion": self.conclusion,
        }


@dataclass(slots=True)
class Citation:
    """Source citation pointing back to a specific page or TXT line range."""

    citation_number: int
    document_id: str
    document_name: str
    source_reference: str
    chunk_id: str
    snippet: str
    score: float
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    passage: str = ""

    def format_label(self) -> str:
        """Return a human-readable citation label."""
        return f"[{self.citation_number}] {self.document_name} ({self.source_reference})"


@dataclass(slots=True)
class ConversationTurn:
    """One question-answer turn stored for follow-up context resolution."""

    question: str
    answer: str
    document_id: str | None = None
    source_references: list[str] = field(default_factory=list)


@dataclass(slots=True)
class QAResponse:
    """Answer returned by the RAG pipeline along with grounded citations."""

    question: str
    answer: str
    citations: list[Citation]
    retrieved_results: list[SearchResult]
    confidence: float
    used_llm: bool = False
    answer_mode: str = "extractive_fallback"
    refused: bool = False
    refusal_reason: str | None = None
    rewritten_question: str | None = None
    context_text: str = ""
    answer_status: str = "answered"  # answered | partial | refused


@dataclass(slots=True)
class SummaryResult:
    """Structured multi-tier document summary with page/line citations."""

    document_id: str
    document_name: str
    overview: str
    key_points: list[dict[str, Any]]
    total_source_units: int
    total_chunks: int
    used_llm: bool = False
    summarization_method: str = "extractive_textrank"
    is_extractive: bool = True
    hierarchical_used: bool = False
    executive_summary: ExecutiveSummary | None = None
    warning: str | None = None
