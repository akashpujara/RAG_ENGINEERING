"""Deterministic text normalisation utilities."""
from __future__ import annotations

import re
import unicodedata

_HTML_TAG = re.compile(r"<[^>]*>")
_WHITESPACE = re.compile(r"\s+")

def clean_text(text: str) -> str:
    """Normalise Unicode and whitespace without deleting meaningful punctuation."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = _HTML_TAG.sub(" ", text)
    text = text.replace("\u00a0", " ")
    return _WHITESPACE.sub(" ", text).strip()

def word_count(text: str) -> int:
    return len(clean_text(text).split())
