"""Contracts at the HTTP seam: validation, auth, limits, safe errors, readiness."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.rate_limit import SlidingWindowLimiter

client = TestClient(app)
chat_payload = {"session_id": "s1", "message": "hello"}


def test_health_is_liveness_only() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_reports_unconfigured_database() -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_chat_requires_fields() -> None:
    assert client.post("/api/chat", json={}).status_code == 422
    assert client.post("/api/chat", json={"session_id": "s1"}).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"session_id": "s1", "message": "x" * 8001},
        {"session_id": "s1", "message": "hi", "mode": "phase9"},
        {"session_id": "bad id with spaces", "message": "hi"},
        {"session_id": "s1", "message": "hi", "customer_email": "not-an-email"},
    ],
)
def test_chat_rejects_invalid_input(payload: dict) -> None:
    assert client.post("/api/chat", json=payload).status_code == 422


def test_request_id_is_echoed_and_generated() -> None:
    response = client.get("/health", headers={"x-request-id": "abc123"})
    assert response.headers["x-request-id"] == "abc123"
    generated = client.get("/health").headers["x-request-id"]
    assert generated


def test_api_key_boundary_when_configured() -> None:
    with patch(
        "backend.app.main.get_settings",
        return_value=MagicMock(
            api_key="secret", rate_limit_requests=60, rate_limit_window_seconds=60
        ),
    ):
        assert client.post("/api/chat", json=chat_payload).status_code == 401
        assert (
            client.post(
                "/api/chat", json=chat_payload, headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )
        with patch("backend.app.main.handle_message", return_value={"reply": "hi"}):
            response = client.post(
                "/api/chat", json=chat_payload, headers={"Authorization": "Bearer secret"}
            )
    assert response.status_code == 200
    assert response.json()["request_id"]


def test_unhandled_error_is_generic_and_correlated() -> None:
    raising_client = TestClient(app, raise_server_exceptions=False)
    with patch(
        "backend.app.main.handle_message",
        side_effect=RuntimeError("postgresql://user:pw@internal-host/db"),
    ):
        response = raising_client.post(
            "/api/chat", json=chat_payload, headers={"x-request-id": "req-42"}
        )
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["request_id"] == "req-42"
    assert "internal-host" not in response.text
    assert "user:pw" not in response.text


def test_memory_eval_is_post_only() -> None:
    assert client.get("/eval/memory").status_code == 405


def test_eval_is_hidden_when_disabled() -> None:
    with patch(
        "backend.app.main.get_settings",
        return_value=MagicMock(
            api_key=None,
            eval_enabled=False,
            rate_limit_requests=60,
            rate_limit_window_seconds=60,
        ),
    ):
        assert client.get("/eval").status_code == 404


# --------------------------------------------------------------- limiter ----


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_limiter_allows_up_to_the_limit_then_denies() -> None:
    clock = Clock()
    limiter = SlidingWindowLimiter(limit=2, window_seconds=10, clock=clock)
    assert limiter.allow("a")
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")  # keys are independent
    clock.now = 11
    assert limiter.allow("a")  # window has passed


def test_limiter_keeps_its_key_map_bounded() -> None:
    clock = Clock()
    limiter = SlidingWindowLimiter(limit=2, window_seconds=10, clock=clock, max_keys=5)
    for index in range(50):
        clock.now = index
        limiter.allow(f"key-{index}")
    assert limiter.active_keys <= 5
