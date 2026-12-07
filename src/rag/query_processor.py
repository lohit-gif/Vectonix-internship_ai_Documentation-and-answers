"""Question processing, ambiguity detection, and follow-up context resolution."""

import re
from dataclasses import dataclass

from src.models import ConversationTurn

_WORD_RE = re.compile(r"[A-Za-z0-9]+")

_QUESTION_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "explain", "describe", "tell", "me",
        "for", "from", "give", "had", "has", "have", "how", "i", "in", "into",
        "is", "it", "its", "made", "make", "many", "may", "might", "more", "most",
        "much", "must", "need", "of", "on", "or", "our", "out", "over", "please",
        "provide", "say", "she", "should", "show", "so", "some", "such", "than",
        "that", "the", "their", "them", "then", "there", "these", "they", "thing",
        "things", "this", "those", "to", "us", "use", "used", "using", "was",
        "we", "were", "what", "when", "where", "which", "who", "whom", "why",
        "will", "with", "would", "you", "your", "about", "document", "documents",
        "file", "files", "pdf", "txt", "uploaded", "paper", "report", "text",
        "page", "pages", "section", "mentioned", "stated", "does", "total",
        "overall", "specific", "exact", "actual", "much", "many",
    }
)

_PRONOUN_OR_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|such|above|previous)\b",
    flags=re.IGNORECASE,
)
_FOLLOWUP_PREFIXES = (
    "what about",
    "how about",
    "and what",
    "and how",
    "why did",
    "how does it",
    "how is it",
    "tell me more",
    "elaborate",
    "can you expand",
)
_OVERVIEW_PATTERNS = (
    "what is this document about",
    "what is the document about",
    "what is the main topic",
    "main topic of the document",
    "overview of the document",
    "summarize the document",
    "what does this document cover",
    "what is this file about",
)


@dataclass(slots=True)
class ProcessedQuestion:
    """Normalized question with extracted terms and ambiguity/follow-up flags."""

    raw_question: str
    normalized_question: str
    resolved_question: str
    content_terms: list[str]
    is_follow_up: bool
    is_ambiguous: bool
    is_overview_query: bool


class QuestionProcessor:
    """Prepares user questions for embedding, retrieval, and refusal checks."""

    def process(
        self,
        question: str,
        history: list[ConversationTurn] | None = None,
    ) -> ProcessedQuestion:
        """Clean question, resolve follow-ups via history, and detect ambiguity."""
        normalized = " ".join((question or "").split()).strip()
        lower = normalized.lower().rstrip("?!.")

        is_overview = any(pat in lower for pat in _OVERVIEW_PATTERNS)
        raw_tokens = _WORD_RE.findall(lower)
        content_terms = [
            tok for tok in raw_tokens if tok not in _QUESTION_STOPWORDS and len(tok) >= 2
        ]

        has_pronoun_ref = bool(_PRONOUN_OR_FOLLOWUP_RE.search(lower))
        starts_followup = any(lower.startswith(prefix) for prefix in _FOLLOWUP_PREFIXES)
        looks_like_followup = has_pronoun_ref or starts_followup

        resolved = normalized
        is_follow_up = False
        if history and looks_like_followup and not is_overview:
            prev_turn = history[-1]
            prev_terms = [
                tok
                for tok in _WORD_RE.findall(prev_turn.question.lower())
                if tok not in _QUESTION_STOPWORDS and len(tok) >= 2
            ]
            # Merge previous turn context terms so follow-up retrieval stays on-topic.
            merged_terms = list(dict.fromkeys(prev_terms + content_terms))
            if prev_turn.question:
                resolved = f"{normalized} (Context: {prev_turn.question})"
                content_terms = merged_terms
                is_follow_up = True

        # A standalone query with zero meaningful content terms (e.g., "What about it?",
        # "Explain that", "Hi") and no overview intent is ambiguous.
        is_ambiguous = (
            not normalized
            or (len(content_terms) == 0 and not is_overview)
            or (looks_like_followup and not history and len(content_terms) <= 1 and not is_overview)
        )

        return ProcessedQuestion(
            raw_question=question,
            normalized_question=normalized,
            resolved_question=resolved,
            content_terms=list(dict.fromkeys(content_terms)),
            is_follow_up=is_follow_up,
            is_ambiguous=is_ambiguous,
            is_overview_query=is_overview,
        )
