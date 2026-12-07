"""Context construction module formatting retrieved chunks with source metadata."""

from dataclasses import dataclass

from src.models import SearchResult


@dataclass(slots=True)
class ConstructedContext:
    """Bounded context string and the exact chunks included inside it."""

    context_text: str
    used_results: list[SearchResult]


class ContextBuilder:
    """Assembles retrieved chunks into a grounded prompt context within char limits."""

    def __init__(self, max_context_chars: int = 3600) -> None:
        self.max_context_chars = max_context_chars

    def build(self, results: list[SearchResult]) -> ConstructedContext:
        """Format ranked SearchResult chunks up to `max_context_chars`."""
        if not results:
            return ConstructedContext(context_text="", used_results=[])

        blocks: list[str] = []
        used: list[SearchResult] = []
        current_len = 0

        for idx, res in enumerate(results, start=1):
            chunk = res.chunk
            block = (
                f"[{idx}] Source: {chunk.document_name} | "
                f"Reference: {chunk.source_reference} | "
                f"Chunk ID: {chunk.chunk_id}\n"
                f"{chunk.extracted_text.strip()}"
            )
            added_len = len(block) + (2 if blocks else 0)
            if not blocks and len(block) > self.max_context_chars:
                block = block[: self.max_context_chars].rstrip()
                added_len = len(block)
            elif blocks and (current_len + added_len > self.max_context_chars):
                break
            blocks.append(block)
            used.append(res)
            current_len += added_len

        return ConstructedContext(
            context_text="\n\n".join(blocks),
            used_results=used,
        )
