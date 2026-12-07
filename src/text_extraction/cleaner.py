"""Text cleaning utilities for extracted PDF and TXT content."""

import re

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\n(\w)")


def clean_text(raw_text: str | None, fix_hyphenation: bool = True) -> str:
    """Normalize line endings, join broken hyphenated words, and trim noise.

    Args:
        raw_text: Raw extracted text from a PDF page or TXT file.
        fix_hyphenation: Whether to rejoin words split across lines with '-'.

    Returns:
        Cleaned, readable text ready for chunking and embedding.
    """
    if not raw_text:
        return ""

    # Standardize line endings first.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters or non-printable control characters except \n and \t.
    text = "".join(ch for ch in text if ch in ("\n", "\t") or ord(ch) >= 32)

    if fix_hyphenation:
        text = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)

    text = _TRAILING_SPACE_RE.sub("\n", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def is_text_empty(text: str | None) -> bool:
    """Return True if the text has no non-whitespace characters."""
    return not text or not text.strip()
