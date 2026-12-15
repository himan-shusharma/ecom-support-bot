"""One relevance contract for every retrieval adapter.

Adapters used to return raw scores on incomparable scales -- a keyword count, a
Postgres ts_rank, a weighted hybrid score, reciprocal-rank-fusion points, a
Voyage rerank score -- and callers compared all of them against one threshold.
Each adapter now calibrates to `relevance` in [0, 1], where the same threshold
means the same thing, while the native value stays available as `score`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

#: Minimum relevance for an answer to be used without escalation.
CONFIDENCE_THRESHOLD = 0.30
#: Minimum relevance for a retrieved passage to be cited as a source.
SOURCE_THRESHOLD = 0.15
#: ts_rank value treated as a half-confident match.
FTS_HALF_SCORE = 0.05


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def from_keyword(matched_terms: int, query_terms: int) -> float:
    """Fraction of the query's meaningful terms that matched."""
    if query_terms <= 0:
        return 0.0
    return clamp01(matched_terms / query_terms)


def from_ts_rank(score: float, half_score: float = FTS_HALF_SCORE) -> float:
    """Map an unbounded ts_rank to [0, 1] with a saturating curve.

    ts_rank is not bounded, so a fixed divisor would clip. score/(score+half)
    is monotonic, 0 at 0, 0.5 at the half score, and never reaches 1.
    """
    score = max(0.0, float(score))
    return clamp01(score / (score + half_score))


def from_rrf(fused_score: float, k: int) -> float:
    """Normalise RRF points against the best possible fused score.

    Retrieval fuses exactly two ranked lists: a document ranked first in both
    scores 1.0, first in one of them scores 0.5.
    """
    best = 2 / (k + 1)
    if best <= 0:
        return 0.0
    return clamp01(float(fused_score) / best)


def attach(results: Iterable[dict[str, Any]], calibrate: Callable[[dict[str, Any]], float]):
    """Return copies of the results with a calibrated `relevance` field."""
    calibrated: list[dict[str, Any]] = []
    for result in results:
        item = dict(result)
        item["relevance"] = clamp01(calibrate(item))
        calibrated.append(item)
    return calibrated
