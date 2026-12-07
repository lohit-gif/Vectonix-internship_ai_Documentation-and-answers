"""Multi-tier document summarization engine (Extractive TextRank, TF-IDF, Map-Reduce, optional LLM)."""

import json
import math
import re
from collections import Counter
from typing import Any, Callable

import numpy as np
import requests

from src.exceptions import SummarizationError
from src.models import ExecutiveSummary, ParsedDocument, SummaryResult, TextChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]*")
_ACRONYM_OR_TECH_RE = re.compile(
    r"\b(?:[A-Z]{2,}[A-Za-z0-9\-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b"
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was",
        "were", "have", "has", "had", "not", "but", "can", "will", "into",
        "their", "they", "them", "about", "which", "when", "where", "there",
        "been", "being", "also", "such", "more", "than", "other", "each",
        "these", "those", "using", "used", "use", "based", "between", "through",
        "while", "during", "after", "before", "over", "under", "within", "both",
    }
)

_SECTION_CUES: dict[str, tuple[str, ...]] = {
    "research_objective": (
        "objective", "objectives", "aim", "aims", "purpose", "goal", "goals",
        "propose", "proposes", "proposed", "investigate", "investigates",
        "study explores", "designed to", "intended to", "focuses on",
    ),
    "research_methodology": (
        "method", "methods", "methodology", "approach", "pipeline",
        "architecture", "algorithm", "framework", "experiment", "experiments",
        "dataset", "datasets", "evaluation", "implemented", "uses", "model",
    ),
    "major_findings": (
        "finding", "findings", "result", "results", "achieved", "achieve",
        "accuracy", "precision", "recall", "f1", "score", "outperform",
        "improved", "improvement", "demonstrate", "demonstrates", "showed",
        "shows", "observed", "reduction", "increase", "%",
    ),
    "conclusion": (
        "conclusion", "conclusions", "conclude", "concludes", "overall",
        "in summary", "therefore", "future work", "recommend", "recommended",
        "highlights that", "confirms that",
    ),
}

_NOT_STATED = "Not explicitly stated in the provided document."


class DocumentSummarizer:
    """Extractive-first summarizer with TextRank, TF-IDF, and Map-Reduce support."""

    VALID_METHODS = ("textrank", "tfidf", "generative")

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        hierarchical_chunk_threshold: int = 10,
        hierarchical_char_threshold: int = 10000,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.hierarchical_chunk_threshold = hierarchical_chunk_threshold
        self.hierarchical_char_threshold = hierarchical_char_threshold

    def summarize(
        self,
        document: ParsedDocument,
        chunks: list[TextChunk],
        max_sentences: int = 6,
        method: str = "textrank",
    ) -> SummaryResult:
        """Generate an Executive Summary and Key Takeaways from document chunks.

        Args:
            document: Parsed document metadata.
            chunks: Ordered TextChunk objects belonging to the document.
            max_sentences: Number of key takeaway bullets to extract.
            method: `'textrank'` (default extractive), `'tfidf'` (extractive),
                or `'generative'` (optional LLM with grounded extractive fallback).
        """
        norm_method = method.strip().lower()
        if norm_method not in self.VALID_METHODS:
            raise SummarizationError(
                f"Unknown summarization method '{method}'. "
                f"Choose from: {', '.join(self.VALID_METHODS)}."
            )
        if max_sentences <= 0:
            raise SummarizationError("max_sentences must be a positive integer.")

        if not chunks:
            return SummaryResult(
                document_id=document.document_id,
                document_name=document.document_name,
                overview="No extractable text available to summarize.",
                key_points=[],
                total_source_units=len(document.units),
                total_chunks=0,
                used_llm=False,
                summarization_method=f"extractive_{norm_method}",
                is_extractive=True,
                hierarchical_used=False,
                executive_summary=ExecutiveSummary(
                    main_topic=_NOT_STATED,
                    research_objective=_NOT_STATED,
                    important_concepts=_NOT_STATED,
                    research_methodology=_NOT_STATED,
                    major_findings=_NOT_STATED,
                    conclusion=_NOT_STATED,
                ),
            )

        total_chars = sum(c.char_count for c in chunks)
        use_hierarchical = (
            len(chunks) > self.hierarchical_chunk_threshold
            or total_chars > self.hierarchical_char_threshold
        )

        # Optional Generative LLM mode (falls back cleanly to extractive TextRank).
        if norm_method == "generative":
            if self.api_key:
                gen_result = self._try_llm_summary(
                    document=document,
                    chunks=chunks,
                    max_sentences=max_sentences,
                )
                if gen_result is not None:
                    return gen_result
                fallback_warning = (
                    "Generative LLM request failed or timed out; "
                    "generated extractive TextRank summary instead."
                )
            else:
                fallback_warning = (
                    "No LLM API key configured (OPENAI_API_KEY); "
                    "generated extractive TextRank summary instead."
                )
            extractive_result = self._run_extractive(
                document=document,
                chunks=chunks,
                max_sentences=max_sentences,
                ranking_algo="textrank",
                use_hierarchical=use_hierarchical,
            )
            extractive_result.warning = fallback_warning
            return extractive_result

        return self._run_extractive(
            document=document,
            chunks=chunks,
            max_sentences=max_sentences,
            ranking_algo=norm_method,
            use_hierarchical=use_hierarchical,
        )

    def _run_extractive(
        self,
        document: ParsedDocument,
        chunks: list[TextChunk],
        max_sentences: int,
        ranking_algo: str,
        use_hierarchical: bool,
    ) -> SummaryResult:
        if use_hierarchical:
            ranked_pool = self._hierarchical_map_reduce(
                chunks=chunks,
                ranking_algo=ranking_algo,
                target_count=max(max_sentences * 3, 14),
            )
            method_label = f"extractive_{ranking_algo}_hierarchical_map_reduce"
        else:
            candidates = self._collect_sentences(chunks)
            ranked_pool = self._rank_sentences(candidates, ranking_algo=ranking_algo)
            method_label = f"extractive_{ranking_algo}"

        key_points = self._select_diverse_takeaways(
            ranked_pool=ranked_pool,
            max_sentences=max_sentences,
        )
        exec_summary = self._build_executive_summary(
            chunks=chunks,
            ranked_pool=ranked_pool,
        )
        overview = (
            f"{exec_summary.main_topic} "
            + " ".join(p["text"] for p in key_points[:2])
        ).strip()

        return SummaryResult(
            document_id=document.document_id,
            document_name=document.document_name,
            overview=overview,
            key_points=key_points,
            total_source_units=len(document.units),
            total_chunks=len(chunks),
            used_llm=False,
            summarization_method=method_label,
            is_extractive=True,
            hierarchical_used=use_hierarchical,
            executive_summary=exec_summary,
        )

    def _hierarchical_map_reduce(
        self,
        chunks: list[TextChunk],
        ranking_algo: str,
        target_count: int,
        batch_size: int = 5,
    ) -> list[tuple[float, int, TextChunk, str]]:
        """Map-Reduce extractive ranking for long multi-page documents."""
        mapped_candidates: list[tuple[int, TextChunk, str]] = []
        global_offset = 0

        # MAP phase: extract top representative sentences per section batch.
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            batch_sents = self._collect_sentences(batch, order_offset=global_offset)
            global_offset += len(batch_sents)
            if not batch_sents:
                continue
            ranked_batch = self._rank_sentences(batch_sents, ranking_algo=ranking_algo)
            top_per_batch = max(3, min(6, len(ranked_batch)))
            for _, order_idx, chunk, sent in ranked_batch[:top_per_batch]:
                mapped_candidates.append((order_idx, chunk, sent))

        if not mapped_candidates:
            return []

        # REDUCE phase: globally rank the mapped sentences across the full document.
        reduced_ranked = self._rank_sentences(mapped_candidates, ranking_algo=ranking_algo)
        return reduced_ranked[:target_count]

    def _collect_sentences(
        self,
        chunks: list[TextChunk],
        order_offset: int = 0,
    ) -> list[tuple[int, TextChunk, str]]:
        candidates: list[tuple[int, TextChunk, str]] = []
        idx = order_offset
        for chunk in chunks:
            normalized = " ".join(chunk.extracted_text.split())
            if not normalized:
                continue
            raw_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if s.strip()]
            valid = [s for s in raw_sents if len(s) >= 18]
            if not valid:
                valid = [normalized[:280]]
            for sent in valid:
                candidates.append((idx, chunk, sent))
                idx += 1
        return candidates

    def _rank_sentences(
        self,
        candidates: list[tuple[int, TextChunk, str]],
        ranking_algo: str,
    ) -> list[tuple[float, int, TextChunk, str]]:
        if not candidates:
            return []
        if ranking_algo == "tfidf":
            return self._rank_tfidf(candidates)
        return self._rank_textrank(candidates)

    def _rank_tfidf(
        self, candidates: list[tuple[int, TextChunk, str]]
    ) -> list[tuple[float, int, TextChunk, str]]:
        doc_freq: Counter[str] = Counter()
        tokenized: list[list[str]] = []

        for _, _, sent in candidates:
            terms = self._content_terms(sent)
            tokenized.append(terms)
            for term in set(terms):
                doc_freq[term] += 1

        total = len(candidates)
        scored: list[tuple[float, int, TextChunk, str]] = []
        for (order_idx, chunk, sent), terms in zip(candidates, tokenized):
            if not terms:
                scored.append((0.01, order_idx, chunk, sent))
                continue
            tf_idf = sum(
                math.log(1.0 + total / (1.0 + doc_freq[t])) for t in terms
            ) / math.sqrt(len(terms))
            pos_bonus = 1.15 if chunk.chunk_index == 0 else 1.0
            scored.append((tf_idf * pos_bonus, order_idx, chunk, sent))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _rank_textrank(
        self,
        candidates: list[tuple[int, TextChunk, str]],
        damping: float = 0.85,
        iterations: int = 25,
    ) -> list[tuple[float, int, TextChunk, str]]:
        """Graph-based TextRank sentence scoring using TF-IDF cosine similarity."""
        n = len(candidates)
        if n == 1:
            order_idx, chunk, sent = candidates[0]
            return [(1.0, order_idx, chunk, sent)]

        # Build normalized sparse term vectors per sentence.
        term_lists = [self._content_terms(sent) for _, _, sent in candidates]
        doc_freq: Counter[str] = Counter()
        for terms in term_lists:
            for t in set(terms):
                doc_freq[t] += 1

        vocab = sorted(doc_freq.keys())
        if not vocab:
            return [
                (1.0 / (idx + 1), order_idx, chunk, sent)
                for idx, (order_idx, chunk, sent) in enumerate(candidates)
            ]

        vocab_index = {term: i for i, term in enumerate(vocab)}
        mat = np.zeros((n, len(vocab)), dtype=np.float32)
        for row_idx, terms in enumerate(term_lists):
            tf = Counter(terms)
            for term, count in tf.items():
                col = vocab_index[term]
                idf = math.log(1.0 + n / (1.0 + doc_freq[term]))
                mat[row_idx, col] = count * idf
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0.0:
                mat[row_idx] /= norm

        sim = mat @ mat.T
        np.fill_diagonal(sim, 0.0)
        sim = np.maximum(sim, 0.0)

        row_sums = sim.sum(axis=1, keepdims=True)
        transition = np.divide(
            sim,
            row_sums,
            out=np.full_like(sim, 1.0 / n),
            where=row_sums > 0.0,
        )

        scores = np.full(n, 1.0 / n, dtype=np.float32)
        teleport = (1.0 - damping) / n
        for _ in range(iterations):
            scores = teleport + damping * (transition.T @ scores)

        scored: list[tuple[float, int, TextChunk, str]] = []
        for idx, (order_idx, chunk, sent) in enumerate(candidates):
            pos_bonus = 1.10 if chunk.chunk_index == 0 else 1.0
            scored.append((float(scores[idx]) * pos_bonus, order_idx, chunk, sent))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _select_diverse_takeaways(
        self,
        ranked_pool: list[tuple[float, int, TextChunk, str]],
        max_sentences: int,
    ) -> list[dict[str, Any]]:
        """Pick top-ranked takeaways while removing duplicates and near-duplicates."""
        chosen: list[tuple[int, TextChunk, str]] = []
        chosen_term_sets: list[set[str]] = []

        for _, order_idx, chunk, sent in ranked_pool:
            term_set = set(self._content_terms(sent))
            if self._is_near_duplicate(term_set, chosen_term_sets, threshold=0.65):
                continue
            chosen.append((order_idx, chunk, sent))
            chosen_term_sets.append(term_set)
            if len(chosen) >= max_sentences:
                break

        # Present takeaways in natural document order.
        chosen.sort(key=lambda item: item[0])
        return [
            {
                "text": sent,
                "source_reference": chunk.source_reference,
                "chunk_id": chunk.chunk_id,
                "page_number": chunk.page_number,
            }
            for _, chunk, sent in chosen
        ]

    def _build_executive_summary(
        self,
        chunks: list[TextChunk],
        ranked_pool: list[tuple[float, int, TextChunk, str]],
    ) -> ExecutiveSummary:
        """Assemble a strictly grounded 6-section Executive Summary."""
        all_sentences = [
            (order_idx, chunk, sent)
            for _, order_idx, chunk, sent in sorted(ranked_pool, key=lambda x: x[1])
        ]
        # Ensure we scan all chunks for section cues even in long documents.
        if len(chunks) > self.hierarchical_chunk_threshold:
            all_sentences = self._collect_sentences(chunks)

        used_sentences: set[str] = set()

        # 1. Main Topic: highest-ranked opening sentence (prefer chunk_index == 0
        #    and avoid consuming dedicated objective/methodology/findings/conclusion
        #    sentences when a general topic sentence exists).
        main_topic = _NOT_STATED
        if ranked_pool:
            all_section_cues = tuple(
                cue for cues in _SECTION_CUES.values() for cue in cues
            )
            opening_general = [
                item
                for item in ranked_pool
                if item[2].chunk_index == 0
                and not any(cue in item[3].lower() for cue in all_section_cues)
            ]
            opening_any = [item for item in ranked_pool if item[2].chunk_index == 0]
            best_topic = (
                opening_general[0]
                if opening_general
                else (opening_any[0] if opening_any else ranked_pool[0])
            )
            main_topic = f"{best_topic[3]} [{best_topic[2].source_reference}]"
            used_sentences.add(best_topic[3].lower())

        # 2-5. Cue-matched sections before generic concept filler so specialized
        #      sentences (objective, methodology, findings, conclusion) are preserved.
        research_objective = self._match_section_sentence(
            all_sentences, "research_objective", used_sentences
        )
        research_methodology = self._match_section_sentence(
            all_sentences, "research_methodology", used_sentences
        )
        major_findings = self._match_section_sentence(
            all_sentences, "major_findings", used_sentences
        )
        conclusion = self._match_section_sentence(
            all_sentences,
            "conclusion",
            used_sentences,
            prefer_late=True,
        )

        # 6. Important Concepts: key technical terms + best remaining descriptive sentence.
        important_concepts = self._extract_important_concepts(
            chunks, ranked_pool, used_sentences
        )

        return ExecutiveSummary(
            main_topic=main_topic,
            research_objective=research_objective,
            important_concepts=important_concepts,
            research_methodology=research_methodology,
            major_findings=major_findings,
            conclusion=conclusion,
        )

    def _extract_important_concepts(
        self,
        chunks: list[TextChunk],
        ranked_pool: list[tuple[float, int, TextChunk, str]],
        used_sentences: set[str],
    ) -> str:
        full_text = " ".join(c.extracted_text for c in chunks)
        tech_tokens = _ACRONYM_OR_TECH_RE.findall(full_text)
        term_counts: Counter[str] = Counter(
            t for t in tech_tokens if t.lower() not in _STOPWORDS and len(t) >= 2
        )
        if len(term_counts) < 4:
            for tok in _WORD_RE.findall(full_text.lower()):
                if tok not in _STOPWORDS and len(tok) >= 4:
                    term_counts[tok] += 1

        top_terms = [term for term, _ in term_counts.most_common(6)]
        supporting = ""
        for _, _, chunk, sent in ranked_pool:
            if sent.lower() not in used_sentences:
                supporting = f"{sent} [{chunk.source_reference}]"
                used_sentences.add(sent.lower())
                break

        if top_terms and supporting:
            return f"Key terms: {', '.join(top_terms)}. {supporting}"
        if top_terms:
            return f"Key terms: {', '.join(top_terms)}."
        return supporting or _NOT_STATED

    def _match_section_sentence(
        self,
        sentences: list[tuple[int, TextChunk, str]],
        section_name: str,
        used_sentences: set[str],
        prefer_late: bool = False,
    ) -> str:
        cues = _SECTION_CUES[section_name]
        best_score = 0.0
        best_match: tuple[TextChunk, str] | None = None
        total = max(1, len(sentences))

        for pos_idx, (_, chunk, sent) in enumerate(sentences):
            lower = sent.lower()
            if lower in used_sentences:
                continue
            hits = sum(1 for cue in cues if cue in lower)
            if hits == 0:
                continue
            # Avoid stealing sentences that clearly belong to another section.
            other_max = max(
                sum(1 for cue in other_cues if cue in lower)
                for other_name, other_cues in _SECTION_CUES.items()
                if other_name != section_name
            )
            if other_max > hits:
                continue
            pos_weight = (0.5 + pos_idx / total) if prefer_late else 1.0
            score = hits * pos_weight
            if score > best_score:
                best_score = score
                best_match = (chunk, sent)

        if best_match is None:
            return _NOT_STATED

        chunk, sent = best_match
        used_sentences.add(sent.lower())
        return f"{sent} [{chunk.source_reference}]"

    @staticmethod
    def _content_terms(text: str) -> list[str]:
        return [
            tok
            for tok in _WORD_RE.findall(text.lower())
            if tok not in _STOPWORDS and len(tok) >= 2
        ]

    @staticmethod
    def _is_near_duplicate(
        candidate_terms: set[str],
        existing_sets: list[set[str]],
        threshold: float,
    ) -> bool:
        if not candidate_terms:
            return True
        for prev in existing_sets:
            if not prev:
                continue
            union = len(candidate_terms | prev)
            if union == 0:
                continue
            jaccard = len(candidate_terms & prev) / union
            if jaccard >= threshold:
                return True
        return False

    def _try_llm_summary(
        self,
        document: ParsedDocument,
        chunks: list[TextChunk],
        max_sentences: int,
    ) -> SummaryResult | None:
        """Optional generative summarization via OpenAI Chat Completions."""
        sampled_chunks = chunks[:12] if len(chunks) <= 12 else (chunks[:6] + chunks[-6:])
        context = "\n\n".join(
            f"[{c.source_reference}] {c.extracted_text}" for c in sampled_chunks
        )
        prompt = (
            "Return valid JSON with keys: "
            "`main_topic`, `research_objective`, `important_concepts`, "
            "`research_methodology`, `major_findings`, `conclusion`, and "
            f"`key_takeaways` (list of up to {max_sentences} objects with "
            "`text` and `source_reference`). "
            "Use ONLY facts present in the text. If a section is not present in the "
            f"document, set it strictly to '{_NOT_STATED}'."
        )
        try:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": prompt},
                        {
                            "role": "user",
                            "content": f"Document: {document.document_name}\n\n{context}",
                        },
                    ],
                },
                timeout=25,
            )
            if response.status_code != 200:
                return None

            payload = json.loads(response.json()["choices"][0]["message"]["content"])
            exec_sum = ExecutiveSummary(
                main_topic=str(payload.get("main_topic", _NOT_STATED)),
                research_objective=str(payload.get("research_objective", _NOT_STATED)),
                important_concepts=str(payload.get("important_concepts", _NOT_STATED)),
                research_methodology=str(payload.get("research_methodology", _NOT_STATED)),
                major_findings=str(payload.get("major_findings", _NOT_STATED)),
                conclusion=str(payload.get("conclusion", _NOT_STATED)),
            )
            takeaways = [
                {
                    "text": str(item.get("text", "")),
                    "source_reference": str(item.get("source_reference", "document")),
                    "chunk_id": "generative",
                    "page_number": None,
                }
                for item in payload.get("key_takeaways", [])
                if item.get("text")
            ]
            return SummaryResult(
                document_id=document.document_id,
                document_name=document.document_name,
                overview=exec_sum.main_topic,
                key_points=takeaways,
                total_source_units=len(document.units),
                total_chunks=len(chunks),
                used_llm=True,
                summarization_method="generative_llm",
                is_extractive=False,
                hierarchical_used=False,
                executive_summary=exec_sum,
            )
        except Exception:
            return None
