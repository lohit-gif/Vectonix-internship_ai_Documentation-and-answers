"""Evaluation metrics for RAG retrieval, summarization (ROUGE), QA, and citations."""

import re
from collections import Counter
from dataclasses import dataclass

from src.models import QAResponse, SearchResult, SummaryResult

_WORD_RE = re.compile(r"[a-z0-9]+")
_CITATION_TAG_RE = re.compile(r"\[\d+\]")


@dataclass(slots=True)
class RougeScore:
    """Precision, Recall, and F1 for a ROUGE variant."""

    precision: float
    recall: float
    f1: float


@dataclass(slots=True)
class SummarizationMetrics:
    """Computed summarization evaluation scores against a reference summary."""

    rouge_1: RougeScore
    rouge_2: RougeScore
    rouge_l: RougeScore
    content_coverage: float
    factual_consistency: float


@dataclass(slots=True)
class EvaluationMetrics:
    """Computed metrics for a single QA response."""

    precision_at_k: float
    recall_at_k: float
    mrr: float
    retrieval_relevance: float
    groundedness: float
    citation_accuracy: float
    answer_f1: float
    citation_count: int


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n or n <= 0:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Compute Longest Common Subsequence length in O(len(b)) space."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


def compute_rouge_n(
    hypothesis: str, reference: str, n: int = 1
) -> RougeScore:
    """Compute ROUGE-N precision, recall, and F1 between hypothesis and reference."""
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)
    hyp_ngrams = _ngrams(hyp_tokens, n)
    ref_ngrams = _ngrams(ref_tokens, n)

    if not hyp_ngrams or not ref_ngrams:
        return RougeScore(precision=0.0, recall=0.0, f1=0.0)

    overlap = sum((hyp_ngrams & ref_ngrams).values())
    precision = overlap / sum(hyp_ngrams.values())
    recall = overlap / sum(ref_ngrams.values())
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    return RougeScore(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )


def compute_rouge_l(hypothesis: str, reference: str) -> RougeScore:
    """Compute ROUGE-L precision, recall, and F1 via Longest Common Subsequence."""
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)
    if not hyp_tokens or not ref_tokens:
        return RougeScore(precision=0.0, recall=0.0, f1=0.0)

    lcs = _lcs_length(hyp_tokens, ref_tokens)
    precision = lcs / len(hyp_tokens)
    recall = lcs / len(ref_tokens)
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    return RougeScore(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )


class RAGEvaluator:
    """Evaluates retrieval quality, summarization ROUGE, QA accuracy, and citations."""

    def precision_at_k(
        self,
        retrieved: list[SearchResult],
        expected_pages: list[int] | None = None,
        expected_keywords: list[str] | None = None,
    ) -> float:
        """Fraction of retrieved top-K chunks matching expected pages or keywords."""
        if not retrieved:
            return 0.0

        hits = 0
        for res in retrieved:
            page_hit = bool(expected_pages and res.chunk.page_number in expected_pages)
            kw_hit = bool(
                expected_keywords
                and any(
                    kw.lower() in res.chunk.extracted_text.lower()
                    for kw in expected_keywords
                )
            )
            if expected_pages and page_hit:
                hits += 1
            elif not expected_pages and kw_hit:
                hits += 1
            elif expected_pages and not page_hit and kw_hit and not expected_pages:
                hits += 1
        return round(hits / len(retrieved), 4)

    def recall_at_k(
        self,
        retrieved: list[SearchResult],
        expected_pages: list[int] | None = None,
        expected_keywords: list[str] | None = None,
    ) -> float:
        """Compute whether relevant page(s) or keywords appear in top-k results."""
        if not retrieved:
            return 0.0

        if expected_pages:
            retrieved_pages = {
                r.chunk.page_number for r in retrieved if r.chunk.page_number is not None
            }
            hits = len(set(expected_pages) & retrieved_pages)
            return round(hits / len(set(expected_pages)), 4)

        if expected_keywords:
            combined = " ".join(r.chunk.extracted_text.lower() for r in retrieved)
            hits = sum(1 for kw in expected_keywords if kw.lower() in combined)
            return round(hits / len(expected_keywords), 4)

        return 1.0

    def mean_reciprocal_rank(
        self,
        retrieved: list[SearchResult],
        expected_pages: list[int] | None = None,
        expected_keywords: list[str] | None = None,
    ) -> float:
        """Compute Reciprocal Rank (1 / rank) of the first relevant retrieved chunk."""
        for rank, res in enumerate(retrieved, start=1):
            if expected_pages and res.chunk.page_number in expected_pages:
                return round(1.0 / rank, 4)
            if expected_keywords:
                text_lower = res.chunk.extracted_text.lower()
                if any(kw.lower() in text_lower for kw in expected_keywords):
                    return round(1.0 / rank, 4)
        return 0.0

    def retrieval_relevance(self, retrieved: list[SearchResult]) -> float:
        """Average similarity score across retrieved passages."""
        if not retrieved:
            return 0.0
        return round(sum(max(0.0, r.score) for r in retrieved) / len(retrieved), 4)

    def groundedness_score(
        self, answer: str, retrieved: list[SearchResult]
    ) -> float:
        """Measure fraction of answer content tokens supported by retrieved chunks."""
        clean_answer = _CITATION_TAG_RE.sub("", answer or "")
        answer_tokens = set(_tokenize(clean_answer))
        if not answer_tokens:
            return 0.0
        context_tokens = set(
            _tokenize(" ".join(r.chunk.extracted_text for r in retrieved))
        )
        supported = len(answer_tokens & context_tokens)
        return round(supported / len(answer_tokens), 4)

    def citation_accuracy(
        self,
        response: QAResponse,
        expected_pages: list[int] | None = None,
    ) -> float:
        """Fraction of citations pointing to expected ground-truth page numbers."""
        if response.refused:
            return 1.0 if not response.citations else 0.0
        if not response.citations:
            return 0.0
        if not expected_pages:
            return 1.0
        hits = sum(
            1 for c in response.citations if c.page_number in expected_pages
        )
        return round(hits / len(response.citations), 4)

    def answer_token_f1(self, predicted: str, expected: str) -> float:
        """Compute token-level F1 overlap between predicted and expected answers."""
        clean_pred = _CITATION_TAG_RE.sub("", predicted or "")
        pred_tokens = Counter(_tokenize(clean_pred))
        exp_tokens = Counter(_tokenize(expected))
        if not pred_tokens or not exp_tokens:
            return 0.0
        overlap = sum((pred_tokens & exp_tokens).values())
        if overlap == 0:
            return 0.0
        precision = overlap / sum(pred_tokens.values())
        recall = overlap / sum(exp_tokens.values())
        return round(2 * precision * recall / (precision + recall), 4)

    def evaluate_summary(
        self,
        summary: SummaryResult,
        reference_text: str,
        source_text: str,
    ) -> SummarizationMetrics:
        """Evaluate generated Executive Summary + Key Takeaways with ROUGE & consistency."""
        parts: list[str] = []
        seen: set[str] = set()

        def _add_unique(text: str) -> None:
            norm = " ".join(text.split())
            if norm and norm.lower() not in seen:
                seen.add(norm.lower())
                parts.append(norm)

        if summary.executive_summary:
            for val in summary.executive_summary.to_dict().values():
                if val != "Not explicitly stated in the provided document.":
                    _add_unique(val)
        for kp in summary.key_points:
            _add_unique(kp["text"])
        if not parts and summary.overview:
            _add_unique(summary.overview)

        generated_text = " ".join(parts)

        r1 = compute_rouge_n(generated_text, reference_text, n=1)
        r2 = compute_rouge_n(generated_text, reference_text, n=2)
        rl = compute_rouge_l(generated_text, reference_text)

        ref_tokens = {t for t in _tokenize(reference_text) if len(t) >= 4}
        gen_tokens = {t for t in _tokenize(generated_text) if len(t) >= 4}
        coverage = (
            round(len(ref_tokens & gen_tokens) / len(ref_tokens), 4)
            if ref_tokens
            else 0.0
        )

        src_tokens = set(_tokenize(source_text))
        factual = (
            round(len(gen_tokens & src_tokens) / len(gen_tokens), 4)
            if gen_tokens
            else 0.0
        )

        return SummarizationMetrics(
            rouge_1=r1,
            rouge_2=r2,
            rouge_l=rl,
            content_coverage=coverage,
            factual_consistency=factual,
        )

    def evaluate_response(
        self,
        response: QAResponse,
        expected_pages: list[int] | None = None,
        expected_keywords: list[str] | None = None,
        expected_answer: str = "",
    ) -> EvaluationMetrics:
        """Compute all RAG retrieval, QA, and citation metrics for one response."""
        return EvaluationMetrics(
            precision_at_k=self.precision_at_k(
                response.retrieved_results,
                expected_pages=expected_pages,
                expected_keywords=expected_keywords,
            ),
            recall_at_k=self.recall_at_k(
                response.retrieved_results,
                expected_pages=expected_pages,
                expected_keywords=expected_keywords,
            ),
            mrr=self.mean_reciprocal_rank(
                response.retrieved_results,
                expected_pages=expected_pages,
                expected_keywords=expected_keywords,
            ),
            retrieval_relevance=self.retrieval_relevance(response.retrieved_results),
            groundedness=self.groundedness_score(
                response.answer, response.retrieved_results
            ),
            citation_accuracy=self.citation_accuracy(
                response, expected_pages=expected_pages
            ),
            answer_f1=(
                self.answer_token_f1(response.answer, expected_answer)
                if expected_answer
                else 0.0
            ),
            citation_count=len(response.citations),
        )
