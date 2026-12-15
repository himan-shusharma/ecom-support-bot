"""Shared text handling for queries and documents."""

from __future__ import annotations

import re

STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "can",
        "do",
        "does",
        "for",
        "have",
        "how",
        "i",
        "is",
        "it",
        "my",
        "of",
        "or",
        "the",
        "to",
        "what",
        "when",
        "where",
        "why",
        "you",
    }
)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def query_terms(text: str) -> set[str]:
    """Meaningful terms of a query, with stop words removed."""
    return {token for token in tokens(text) if token not in STOP_WORDS}
