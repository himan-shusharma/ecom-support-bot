"""Controls at the agent seam: bounded loops, structured tool failures, safe errors."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from backend.app import agent
from backend.app.agent import (
    SESSION_MEMORY,
    _extract_sources,
    handle_message,
    handle_message_stream,
)


def _text_block(text: str) -> MagicMock:
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _tool_use_block(name: str, inputs: dict[str, Any], tool_id: str = "tu-1") -> MagicMock:
    block = MagicMock()
    block.type = "tool_use"
    block.id = tool_id
    block.name = name
    block.input = inputs
    return block


def _response(stop_reason: str, *blocks: MagicMock) -> MagicMock:
    response = MagicMock()
    response.stop_reason = stop_reason
    response.content = list(blocks)
    response.usage = None
    return response


class AgentTestCase(unittest.TestCase):
    """Shared setup: an offline agent with a mocked Anthropic client."""

    def setUp(self) -> None:
        SESSION_MEMORY.clear()
        patcher = patch(
            "backend.app.agent.get_settings",
            return_value=MagicMock(anthropic_api_key="test-key"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(SESSION_MEMORY.clear)

    def _patch_client(self, create=None, stream=None) -> MagicMock:
        client = MagicMock()
        if create is not None:
            client.messages.create.side_effect = create
        if stream is not None:
            client.messages.stream.side_effect = stream
        patcher = patch("anthropic.Anthropic", return_value=client)
        patcher.start()
        self.addCleanup(patcher.stop)
        return client


class AgentControlTests(AgentTestCase):
    def test_tool_loop_stops_at_the_round_limit(self) -> None:
        looping = [
            _response("tool_use", _tool_use_block("lookup_order", {"order_id": "ORD-1001"}))
            for _ in range(agent.MAX_TOOL_ROUNDS + 5)
        ]
        client = self._patch_client(create=looping)

        result = handle_message("session-loop", "where is my order ORD-1001?")

        self.assertEqual(client.messages.create.call_count, agent.MAX_TOOL_ROUNDS)
        self.assertEqual(result["reply"], agent._STEP_LIMIT_REPLY)

    def test_tool_failure_is_a_structured_result_not_an_exception(self) -> None:
        # lookup_order requires order_id, so this raises TypeError inside the tool.
        self._patch_client(
            create=[
                _response("tool_use", _tool_use_block("lookup_order", {"wrong": "arg"})),
                _response("end_turn", _text_block("Let me hand this to a human.")),
            ]
        )

        result = handle_message("session-bad-tool", "check my order")

        output = result["tool_events"][0]["output"]
        self.assertEqual(output["error"], "tool_failed")
        self.assertEqual(result["reply"], "Let me hand this to a human.")

    def test_session_memory_is_bounded(self) -> None:
        session = "bounded"
        for _ in range(agent.MAX_HISTORY_MESSAGES):
            agent._persist_turn(session, "hi", "hello", None)
        self.assertLessEqual(len(SESSION_MEMORY[session]), agent.MAX_HISTORY_MESSAGES)

    def test_stream_error_is_generic_and_correlated(self) -> None:
        self._patch_client(stream=RuntimeError("postgresql://user:pw@internal-host/db"))

        events = list(handle_message_stream("session-error", "help"))
        payload = "\n".join(events)
        self.assertIn("event: error", payload)
        self.assertNotIn("internal-host", payload)
        self.assertNotIn("user:pw", payload)
        self.assertIn("request_id", payload)

    def test_sources_are_unique_sorted_and_suppress_weak_matches(self) -> None:
        events = [
            agent.ToolEvent(
                "search_knowledge_base",
                {"query": "q"},
                [
                    {
                        "id": "shipping",
                        "title": "Shipping policy",
                        "category": "policy",
                        "relevance": 0.9,
                    },
                    {
                        "id": "shipping",
                        "title": "Shipping policy",
                        "category": "policy",
                        "relevance": 0.8,
                    },
                    {"id": "weak", "title": "Weak", "category": "policy", "relevance": 0.05},
                    {
                        "id": "refund",
                        "title": "Refund policy",
                        "category": "policy",
                        "relevance": 0.4,
                    },
                ],
            ),
            agent.ToolEvent("lookup_order", {}, {"found": True}),
        ]

        sources = _extract_sources(events)

        self.assertEqual([s["title"] for s in sources], ["Shipping policy", "Refund policy"])
        # The API contract consumed by the frontend: no raw score field.
        self.assertEqual(set(sources[0]), {"id", "title", "category", "relevance"})
        self.assertGreaterEqual(sources[0]["relevance"], sources[1]["relevance"])

    def test_done_payload_carries_sources_and_customer_state(self) -> None:
        result = {
            "session_id": "s",
            "tool_events": [],
            "sources": [{"id": "d", "title": "T", "category": "c", "relevance": 0.5}],
            "returning_customer": True,
        }

        payload = agent._done_payload(result)

        self.assertEqual(payload["sources"], result["sources"])
        self.assertTrue(payload["returning_customer"])
        self.assertEqual(payload["tool_count"], 0)


class FakeStream:
    """Minimal stand-in for the Anthropic message stream context manager."""

    def __init__(self, events: list[MagicMock], final: MagicMock) -> None:
        self._events = events
        self._final = final

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def __iter__(self):
        return iter(self._events)

    def get_final_message(self) -> MagicMock:
        return self._final


def _event(kind: str, **fields: Any) -> MagicMock:
    event = MagicMock()
    event.type = kind
    for key, value in fields.items():
        setattr(event, key, value)
    return event


class StreamPersistenceTests(AgentTestCase):
    def test_stream_persists_turns_in_the_conversation_store(self) -> None:
        from backend.app.conversation_store import InMemoryConversationStore

        final = _response("end_turn", _text_block("Hello!"))
        events = [
            _event("content_block_start", content_block=MagicMock(type="text")),
            _event("content_block_delta", delta=MagicMock(type="text_delta", text="Hello!")),
            _event("content_block_stop"),
        ]
        client = self._patch_client()
        client.messages.stream.return_value = FakeStream(events, final)
        store = InMemoryConversationStore()

        chunks = list(
            handle_message_stream("sess-persist", "Hi", conv_store=store, request_id="req-42")
        )

        self.assertEqual(
            store.load_turns("sess-persist"),
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        )
        self.assertNotIn("sess-persist", SESSION_MEMORY)
        done = next(chunk for chunk in chunks if chunk.startswith("event: done"))
        payload = json.loads(done.split("data: ", 1)[1])
        self.assertIn("sources", payload)
        self.assertEqual(payload["request_id"], "req-42")

    def test_stream_deterministic_failure_becomes_an_error_event(self) -> None:
        with (
            patch(
                "backend.app.agent.get_settings",
                return_value=MagicMock(anthropic_api_key=None),
            ),
            patch(
                "backend.app.agent._repo_for_mode",
                side_effect=RuntimeError("postgresql://hidden-host"),
            ),
        ):
            chunks = list(handle_message_stream("sess-down", "hello"))

        payload = "\n".join(chunks)
        self.assertIn("event: error", payload)
        self.assertNotIn("hidden-host", payload)

    def test_deterministic_path_shares_the_conversation_store(self) -> None:
        from backend.app.conversation_store import InMemoryConversationStore

        store = InMemoryConversationStore()
        with patch(
            "backend.app.agent.get_settings", return_value=MagicMock(anthropic_api_key=None)
        ):
            agent._handle_message_deterministic(
                "sess-det", "where is my order ORD-1001", mode="phase1", conv_store=store
            )
            recalled = agent._handle_message_deterministic(
                "sess-det", "where is my order?", mode="phase1", conv_store=store
            )

        self.assertEqual(
            [turn["role"] for turn in store.load_turns("sess-det")],
            ["user", "assistant", "user", "assistant"],
        )
        # The order id is recalled from the store, not from a second memory.
        self.assertIn("ORD-1001", recalled["reply"])
        self.assertNotIn("sess-det", SESSION_MEMORY)


if __name__ == "__main__":
    unittest.main()
