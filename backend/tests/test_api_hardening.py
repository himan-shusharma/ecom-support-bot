"""Contracts at the HTTP seam: validation, auth, limits, safe errors, readiness."""

from __future__ import annotations

import json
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


def test_chat_persists_to_the_injected_conversation_store() -> None:
    from backend.app.conversation_store import InMemoryConversationStore

    store = InMemoryConversationStore()
    with patch("backend.app.main.get_conversation_store", return_value=store):
        response = client.post("/api/chat", json=chat_payload)

    assert response.status_code == 200
    assert [turn["role"] for turn in store.load_turns("s1")] == ["user", "assistant"]


def test_api_key_check_handles_non_ascii_header() -> None:
    """A hostile header must be a 401, not a 500 from compare_digest."""
    from fastapi import HTTPException

    from backend.app.main import require_api_key

    with patch("backend.app.main.get_settings", return_value=MagicMock(api_key="secret")):
        require_api_key("Bearer secret")  # the correct key passes
        with pytest.raises(HTTPException) as caught:
            require_api_key("Bearer caf\xe9")
    assert caught.value.status_code == 401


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


def test_stream_done_carries_the_correlation_id() -> None:
    response = client.post(
        "/api/chat/stream",
        json={"session_id": "s-stream", "message": "hello"},
        headers={"x-request-id": "req-42"},
    )
    assert response.status_code == 200
    done = next(
        line
        for line in response.text.splitlines()
        if line.startswith("data:") and "request_id" in line
    )
    assert json.loads(done[len("data:") :])["request_id"] == "req-42"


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


def test_limiter_evicts_the_least_recently_used_key() -> None:
    limiter = SlidingWindowLimiter(limit=1, window_seconds=100, max_keys=2)
    assert limiter.allow("a")
    assert not limiter.allow("a")  # a is tracked and exhausted
    assert limiter.allow("b")  # keys: a, b
    assert not limiter.allow("a")  # touching a makes it the most recent
    assert limiter.allow("c")  # evicts b, the least recently used
    assert limiter.allow("b")  # b was evicted, so it starts fresh


def _request(peer: str, forwarded: str | None = None):
    request = MagicMock()
    request.client.host = peer
    request.headers = {"x-forwarded-for": forwarded} if forwarded else {}
    return request


def test_forwarded_for_is_ignored_from_an_untrusted_peer() -> None:
    from backend.app.main import _client_key

    with patch("backend.app.main.get_settings", return_value=MagicMock(trusted_proxies="")):
        assert _client_key(_request("1.1.1.1", "9.9.9.9")) == "1.1.1.1"


def test_forwarded_for_uses_the_rightmost_untrusted_hop() -> None:
    from backend.app.main import _client_key

    with patch("backend.app.main.get_settings", return_value=MagicMock(trusted_proxies="10.0.0.1")):
        key = _client_key(_request("10.0.0.1", "spoofed, 203.0.113.7, 10.0.0.1"))
    assert key == "203.0.113.7"
