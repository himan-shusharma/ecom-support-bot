"""Unit tests for the shared vector helpers."""

from __future__ import annotations

import math

import pytest

from backend.app.vectors import cosine_similarity, to_pgvector


def test_identical_vectors_score_one():
    assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_orthogonal_vectors_score_zero():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_zero_vector_scores_zero():
    assert cosine_similarity([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]) == 0.0
    assert cosine_similarity([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]) == 0.0


def test_length_mismatch_compares_common_prefix():
    # zip() stops at the shorter vector; the full norm of each vector is still used.
    a = [3.0, 4.0]
    b = [3.0, 4.0, 5.0]
    expected = 25.0 / (5.0 * math.sqrt(50.0))
    assert cosine_similarity(a, b) == pytest.approx(expected)
    assert cosine_similarity(b, a) == pytest.approx(expected)


def test_to_pgvector_formats_literal():
    assert to_pgvector([0.1, 2.0, -3.5]) == "[0.1,2.0,-3.5]"
    assert to_pgvector([]) == "[]"
