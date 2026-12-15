"""The relevance contract: one comparable scale across retrieval adapters."""

from __future__ import annotations

from backend.app.relevance import (
    CONFIDENCE_THRESHOLD,
    SOURCE_THRESHOLD,
    attach,
    clamp01,
    from_keyword,
    from_rrf,
    from_ts_rank,
)


def test_clamp_bounds():
    assert clamp01(-1) == 0.0
    assert clamp01(0.4) == 0.4
    assert clamp01(9) == 1.0


def test_keyword_is_the_fraction_of_query_terms_matched():
    assert from_keyword(0, 4) == 0.0
    assert from_keyword(2, 4) == 0.5
    assert from_keyword(4, 4) == 1.0
    assert from_keyword(3, 0) == 0.0


def test_ts_rank_is_monotonic_bounded_and_saturating():
    values = [from_ts_rank(score) for score in (0.0, 0.01, 0.05, 0.2, 5.0)]
    assert values[0] == 0.0
    assert values == sorted(values)
    assert all(0.0 <= value <= 1.0 for value in values)
    assert values[2] == 0.5  # the half score


def test_rrf_normalises_against_the_best_possible_fusion():
    assert from_rrf(2 / 61, k=60, lists=2) == 1.0
    assert from_rrf(1 / 61, k=60, lists=2) == 0.5
    assert from_rrf(0.0, k=60) == 0.0


def test_attach_copies_and_never_mutates():
    original = [{"id": "a", "score": 0.5}]
    calibrated = attach(original, lambda item: item["score"])
    assert calibrated[0]["relevance"] == 0.5
    assert "relevance" not in original[0]
    assert calibrated[0] is not original[0]


def test_a_strong_match_is_confident_in_every_adapter():
    """The point of the contract: the same threshold means the same thing."""
    strong = {
        "keyword": from_keyword(2, 2),
        "fulltext": from_ts_rank(0.2),
        "hybrid": clamp01(0.72),
        "rrf": from_rrf(2 / 61, k=60),
    }
    weak = {
        "keyword": from_keyword(1, 4),
        "fulltext": from_ts_rank(0.005),
        "hybrid": clamp01(0.05),
        "rrf": from_rrf(1 / 61 / 3, k=60),
    }
    assert all(value >= CONFIDENCE_THRESHOLD for value in strong.values()), strong
    assert all(value < CONFIDENCE_THRESHOLD for value in weak.values()), weak
    assert SOURCE_THRESHOLD < CONFIDENCE_THRESHOLD
