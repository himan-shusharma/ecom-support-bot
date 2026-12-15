"""Each retrieval adapter must calibrate to the shared relevance contract.

These tests drive the adapters themselves (not just the pure helpers), so
removing a calibration call fails here instead of silently emptying sources.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from backend.app.repository import InMemoryRepository, PostgresRepository
from backend.tests.fakes import FakeDatabase


def _repo(rows: list[tuple]) -> tuple[PostgresRepository, MagicMock]:
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = rows
    repo = PostgresRepository(
        database=FakeDatabase(connection),
        fallback=InMemoryRepository(orders={}, knowledge_documents=[]),
        voyage_api_key="fake",
        retrieval_mode="rrf",
    )
    return repo, cursor


def test_fulltext_adapter_calibrates_ts_rank() -> None:
    repo, _ = _repo([("d1", "Title", "policy", "text", 0.05)])

    results = repo._fulltext_search("q", k=3)

    assert results[0]["score"] == 0.05
    assert results[0]["relevance"] == pytest.approx(0.5)


def test_hybrid_adapter_calibrates_weighted_score() -> None:
    repo, _ = _repo([("d1", "Title", "policy", "text", 0.72)])
    with patch("backend.app.data_loader.embed_query", return_value=[0.1, 0.2]):
        results = repo._hybrid_search("q", k=3)

    assert results[0]["relevance"] == pytest.approx(0.72)


def test_rrf_adapter_calibrates_fused_score() -> None:
    repo, _ = _repo([])
    sparse = [{"id": "a", "title": "A", "content": "a", "score": 0.8}]
    dense = [{"id": "a", "title": "A", "content": "a", "score": 0.9}]
    with (
        patch.object(repo, "_sparse_search", return_value=sparse),
        patch.object(repo, "_dense_search", return_value=dense),
    ):
        results = repo._rrf_search("q", k=5)

    assert results[0]["id"] == "a"
    assert results[0]["relevance"] == pytest.approx(1.0)
    assert results[0]["fused_score"] > 0


def test_rrf_adapter_marks_degraded_when_one_stage_is_empty() -> None:
    repo, _ = _repo([])
    with (
        patch.object(repo, "_sparse_search", return_value=[]),
        patch.object(repo, "_dense_search", return_value=[{"id": "b", "score": 0.5}]),
    ):
        results = repo._rrf_search("q", k=5)

    assert results[0]["degraded"] == "rrf_sparse_unavailable"
    assert 0.0 <= results[0]["relevance"] <= 1.0


def test_in_memory_adapter_calibrates_keyword_overlap() -> None:
    from backend.app.data import KNOWLEDGE_BASE, ORDERS

    repo = InMemoryRepository(orders=ORDERS, knowledge_documents=KNOWLEDGE_BASE)

    results = repo.search_knowledge("refund window")

    assert results
    assert all(0.0 <= result["relevance"] <= 1.0 for result in results)
    assert results[0]["relevance"] >= results[-1]["relevance"]
