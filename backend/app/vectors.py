"""Vector helpers shared by retrieval, ingestion and evaluation code."""

from __future__ import annotations

import math


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors.

    Returns 0.0 when either vector has zero norm. Vectors of differing length
    are compared pairwise over the common prefix (the historical zip-based
    behaviour).
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def to_pgvector(values: list[float]) -> str:
    """Format floats as a pgvector literal, e.g. ``[0.1,0.2]``."""
    return "[" + ",".join(str(v) for v in values) + "]"
