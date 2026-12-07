"""Citation generation, passage highlighting, and formatting for RAG answers."""

import html
import re

from src.models import Citation, SearchResult

_TERM_RE = re.compile(r"[A-Za-z0-9]{3,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was",
        "were", "have", "has", "had", "not", "but", "can", "will", "what",
        "which", "when", "where", "how", "why", "who", "does", "did", "about",
        "into", "document", "uploaded", "tell", "explain", "describe",
    }
)


class CitationGenerator:
    """Builds structured citations with full passages, snippets, and highlighting."""

    def __init__(self, max_snippet_chars: int = 240) -> None:
        self.max_snippet_chars = max_snippet_chars

    def build_citations(self, results: list[SearchResult]) -> list[Citation]:
        """Convert ranked vector search results into numbered Citation objects."""
        citations: list[Citation] = []
        seen_keys: set[tuple[str, str]] = set()

        for res in results:
            chunk = res.chunk
            dedup_key = (chunk.document_id, chunk.chunk_id)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            snippet = self._make_snippet(chunk.extracted_text)
            citations.append(
                Citation(
                    citation_number=len(citations) + 1,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    source_reference=chunk.source_reference,
                    chunk_id=chunk.chunk_id,
                    snippet=snippet,
                    score=round(res.score, 4),
                    page_number=chunk.page_number,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    passage=chunk.extracted_text,
                )
            )

        return citations

    @staticmethod
    def extract_highlight_terms(query: str, answer: str = "") -> list[str]:
        """Extract unique meaningful keywords from query/answer for highlighting."""
        combined = f"{query} {answer}".lower()
        terms = [
            tok for tok in _TERM_RE.findall(combined) if tok not in _STOPWORDS
        ]
        # Preserve order while deduplicating and prioritizing longer terms first.
        unique = list(dict.fromkeys(terms))
        unique.sort(key=len, reverse=True)
        return unique[:15]

    def highlight_passage_html(
        self, passage: str, query: str = "", answer: str = ""
    ) -> str:
        """Escape HTML and wrap matching query/answer keywords in <mark> tags."""
        escaped = html.escape(passage)
        terms = self.extract_highlight_terms(query, answer)
        if not terms:
            return escaped

        pattern = re.compile(
            r"\b(" + "|".join(re.escape(t) for t in terms) + r"[a-z0-9]*)\b",
            flags=re.IGNORECASE,
        )
        return pattern.sub(r"<mark>\1</mark>", escaped)

    def format_reference_list(self, citations: list[Citation]) -> str:
        """Render citations as a clean markdown reference section."""
        if not citations:
            return "No supporting sources found."

        lines: list[str] = []
        for cit in citations:
            lines.append(
                f"- **{cit.format_label()}** "
                f"(chunk `{cit.chunk_id}`, score: `{cit.score:.2f}`): "
                f"\"{cit.snippet}\""
            )
        return "\n".join(lines)

    def _make_snippet(self, text: str) -> str:
        single_line = " ".join(text.split())
        if len(single_line) <= self.max_snippet_chars:
            return single_line
        return single_line[: self.max_snippet_chars - 3].rstrip() + "..."
