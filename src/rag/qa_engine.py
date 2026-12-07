"""Grounded question-answering engine with refusal handling and LLM fallback."""

import re
from typing import Any

import requests

from src.citations import CitationGenerator
from src.config import AppConfig
from src.models import Citation, ConversationTurn, QAResponse, SearchResult
from src.rag.context_builder import ContextBuilder
from src.rag.query_processor import ProcessedQuestion

INSUFFICIENT_INFO_MESSAGE = (
    "I couldn't find sufficient information to answer this question "
    "from the uploaded document."
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class GroundedQAEngine:
    """Generates strictly document-grounded answers with citations or safe refusals."""

    def __init__(
        self,
        config: AppConfig | None = None,
        citation_generator: CitationGenerator | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.citation_generator = citation_generator or CitationGenerator()
        self.context_builder = ContextBuilder(
            max_context_chars=self.config.max_context_chars
        )

    def has_configured_llm(self) -> bool:
        """Return True only when an external LLM provider key is configured."""
        return (
            self.config.llm_provider.lower() != "none"
            and bool(self.config.openai_api_key and self.config.openai_api_key.strip())
        )

    def generate_answer(
        self,
        processed: ProcessedQuestion,
        results: list[SearchResult],
        history: list[ConversationTurn] | None = None,
    ) -> QAResponse:
        """Verify evidence, construct context, and produce a cited answer or refusal."""
        # 1. Refuse ambiguous/underspecified questions with no resolvable context.
        if processed.is_ambiguous:
            return self._refusal_response(
                processed=processed,
                results=[],
                reason="ambiguous_question",
            )

        # 2. Refuse when vector retrieval returns no passages.
        if not results:
            return self._refusal_response(
                processed=processed,
                results=[],
                reason="no_retrieved_chunks",
            )

        # 3. Assess grounded evidence overlap against retrieved chunks.
        status, matched_terms, unmatched_terms = self._assess_evidence(processed, results)
        if status == "refused":
            return self._refusal_response(
                processed=processed,
                results=results,
                reason="insufficient_evidence",
            )

        # 4. Build bounded context and structured citations.
        context = self.context_builder.build(results)
        all_citations = self.citation_generator.build_citations(context.used_results)

        used_llm = False
        answer = ""
        answer_mode = "extractive_fallback"

        if self.has_configured_llm():
            llm_reply = self._try_llm_answer(
                question=processed.resolved_question,
                context_text=context.context_text,
                history=history,
            )
            if llm_reply:
                if INSUFFICIENT_INFO_MESSAGE.lower() in llm_reply.lower():
                    return self._refusal_response(
                        processed=processed,
                        results=context.used_results,
                        reason="llm_refused_insufficient_evidence",
                    )
                answer = llm_reply
                used_llm = True
                answer_mode = "llm_generative"

        if not answer:
            answer, used_citations = self._extractive_grounded_answer(
                processed=processed,
                results=context.used_results,
                citations=all_citations,
                unmatched_terms=unmatched_terms if status == "partial" else [],
            )
        else:
            used_citations = self._filter_referenced_citations(answer, all_citations)

        best_score = max(r.score for r in context.used_results)
        confidence = round(max(0.0, min(1.0, best_score)), 4)

        return QAResponse(
            question=processed.normalized_question,
            answer=answer,
            citations=used_citations,
            retrieved_results=context.used_results,
            confidence=confidence,
            used_llm=used_llm,
            answer_mode=answer_mode,
            refused=False,
            refusal_reason=None,
            rewritten_question=(
                processed.resolved_question if processed.is_follow_up else None
            ),
            context_text=context.context_text,
            answer_status=status,
        )

    def _assess_evidence(
        self,
        processed: ProcessedQuestion,
        results: list[SearchResult],
    ) -> tuple[str, list[str], list[str]]:
        """Decide whether retrieved passages support a full, partial, or refused answer."""
        best_score = max(r.score for r in results)
        if best_score < self.config.qa_min_similarity and not processed.is_overview_query:
            return "refused", [], list(processed.content_terms)

        if processed.is_overview_query:
            return "answered", [], []

        terms = processed.content_terms
        if not terms:
            return "refused", [], []

        combined_text = " ".join(r.chunk.extracted_text.lower() for r in results)
        combined_tokens = set(_WORD_RE.findall(combined_text))

        matched: list[str] = []
        unmatched: list[str] = []
        for term in terms:
            if self._term_present(term, combined_text, combined_tokens):
                matched.append(term)
            else:
                unmatched.append(term)

        coverage = len(matched) / len(terms)
        if not matched:
            return "refused", matched, unmatched

        # Do not let generic title-word similarity bypass low query term coverage.
        if coverage < self.config.qa_min_term_coverage:
            return "refused", matched, unmatched

        # Partial answer when only a subset of multi-concept terms appear in context.
        if len(terms) >= 2 and unmatched and coverage < 0.75:
            return "partial", matched, unmatched

        return "answered", matched, unmatched

    @staticmethod
    def _term_present(term: str, combined_text: str, combined_tokens: set[str]) -> bool:
        if term in combined_tokens:
            return True
        if len(term) >= 5:
            stem = term[:5]
            return any(tok.startswith(stem) for tok in combined_tokens)
        if len(term) == 4:
            return any(tok.startswith(term) for tok in combined_tokens)
        return f" {term} " in f" {combined_text} "

    def _extractive_grounded_answer(
        self,
        processed: ProcessedQuestion,
        results: list[SearchResult],
        citations: list[Citation],
        unmatched_terms: list[str],
    ) -> tuple[str, list[Citation]]:
        """Build a strictly grounded extractive answer citing only contributing chunks."""
        q_terms = processed.content_terms
        cit_by_chunk = {c.chunk_id: c for c in citations}

        ranked_sentences: list[tuple[float, str, Citation]] = []
        for rank_idx, res in enumerate(results):
            cit = cit_by_chunk.get(res.chunk.chunk_id)
            if cit is None:
                continue
            sentences = [
                s.strip()
                for s in _SENTENCE_SPLIT_RE.split(
                    " ".join(res.chunk.extracted_text.split())
                )
                if s.strip()
            ]
            if not sentences:
                sentences = [res.chunk.extracted_text.strip()]

            for sent in sentences:
                sent_tokens = set(_WORD_RE.findall(sent.lower()))
                if q_terms:
                    hits = sum(
                        1
                        for t in q_terms
                        if self._term_present(t, sent.lower(), sent_tokens)
                    )
                    overlap = hits / len(q_terms)
                else:
                    overlap = 0.5
                score = (0.70 * overlap) + (0.30 * max(0.0, res.score))
                ranked_sentences.append((score, sent, cit))

        ranked_sentences.sort(key=lambda item: item[0], reverse=True)

        chosen_parts: list[str] = []
        seen_sents: set[str] = set()
        used_citations: dict[str, Citation] = {}
        top_sent_score = ranked_sentences[0][0] if ranked_sentences else 0.0

        for score, sent, cit in ranked_sentences:
            norm = sent.lower()
            if norm in seen_sents:
                continue
            # Keep additional sentences only when they are strongly relevant to the query.
            if chosen_parts and not processed.is_overview_query:
                if score < 0.25 or score < (0.60 * top_sent_score):
                    continue
            seen_sents.add(norm)
            chosen_parts.append(f"{sent} [{cit.citation_number}]")
            used_citations[cit.chunk_id] = cit
            if len(chosen_parts) >= 2:
                break

        if not chosen_parts and citations:
            top_cit = citations[0]
            chosen_parts.append(f"{top_cit.snippet} [{top_cit.citation_number}]")
            used_citations[top_cit.chunk_id] = top_cit

        answer = " ".join(chosen_parts)
        if unmatched_terms:
            missing_list = ", ".join(unmatched_terms)
            answer += (
                f"\n\nNote: The uploaded document does not contain sufficient "
                f"information regarding: {missing_list}."
            )

        ordered_cits = sorted(
            used_citations.values(), key=lambda c: c.citation_number
        )
        return answer, ordered_cits

    @staticmethod
    def _filter_referenced_citations(
        answer: str, citations: list[Citation]
    ) -> list[Citation]:
        referenced = [
            c for c in citations if f"[{c.citation_number}]" in answer
        ]
        return referenced if referenced else citations[:2]

    def _refusal_response(
        self,
        processed: ProcessedQuestion,
        results: list[SearchResult],
        reason: str,
    ) -> QAResponse:
        return QAResponse(
            question=processed.normalized_question or processed.raw_question,
            answer=INSUFFICIENT_INFO_MESSAGE,
            citations=[],
            retrieved_results=results,
            confidence=0.0,
            used_llm=False,
            answer_mode="refusal",
            refused=True,
            refusal_reason=reason,
            rewritten_question=(
                processed.resolved_question if processed.is_follow_up else None
            ),
            context_text="",
            answer_status="refused",
        )

    def _try_llm_answer(
        self,
        question: str,
        context_text: str,
        history: list[ConversationTurn] | None = None,
    ) -> str | None:
        api_base = self.config.llm_api_base.rstrip("/")
        history_block = ""
        if history:
            recent = history[-3:]
            history_block = "\n".join(
                f"User: {t.question}\nAssistant: {t.answer}" for t in recent
            )

        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "Answer strictly using ONLY the provided document context excerpts. "
                    "Cite sources inline using [1], [2], etc. Never invent facts or "
                    "use outside knowledge. If the answer cannot be found in the "
                    f"context, reply with exactly: {INSUFFICIENT_INFO_MESSAGE}"
                ),
            }
        ]
        if history_block:
            messages.append(
                {
                    "role": "system",
                    "content": f"Recent conversation context:\n{history_block}",
                }
            )
        messages.append(
            {
                "role": "user",
                "content": f"Document Context:\n{context_text}\n\nQuestion: {question}",
            }
        )

        try:
            response = requests.post(
                f"{api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.config.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.config.openai_model,
                    "temperature": 0.1,
                    "messages": messages,
                },
                timeout=25,
            )
            if response.status_code == 200:
                data: dict[str, Any] = response.json()
                return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
        return None
