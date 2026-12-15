"""The escalation hand-off: one seam, an in-memory adapter, and a durable one."""

from __future__ import annotations

import json

from backend.app.tickets import InMemoryTicketSink, JsonlTicketSink, new_ticket_id


def test_ids_are_unique_and_carry_the_order_suffix() -> None:
    first = new_ticket_id("ORD-1002")
    second = new_ticket_id("ORD-1002")
    assert first.startswith("TCK-1002-")
    assert first != second
    assert new_ticket_id(None).startswith("TCK-GEN-")


def test_in_memory_sink_keeps_tickets() -> None:
    sink = InMemoryTicketSink()
    ticket = sink.create("Damaged item", "Screen cracked", "ORD-1002")
    assert sink.tickets == [ticket]
    assert ticket.as_tool_result()["ticket_id"] == ticket.ticket_id
    assert ticket.order_id == "ORD-1002"


def test_jsonl_sink_is_durable_and_append_only(tmp_path) -> None:
    path = tmp_path / "tickets.jsonl"
    sink = JsonlTicketSink(path)
    first = sink.create("Damaged item", "Screen cracked", "ORD-1002")
    second = sink.create("Late delivery", "Still not arrived", None)

    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["ticket_id"] for record in records] == [first.ticket_id, second.ticket_id]
    assert records[1]["order_id"] is None
    assert records[0]["subject"] == "Damaged item"


def test_configured_sink_is_selected(monkeypatch) -> None:
    from backend.app import tickets
    from backend.app.config import Settings

    settings = Settings(ticket_log_path="/tmp/supportbot-tickets.jsonl")
    tickets.reset_ticket_sink()
    with monkeypatch.context() as patch:
        patch.setattr("backend.app.config.get_settings", lambda: settings)
        assert isinstance(tickets.get_ticket_sink(), JsonlTicketSink)
    tickets.reset_ticket_sink()


def test_tool_result_shape_is_unchanged() -> None:
    from backend.app.agent import create_ticket

    result = create_ticket("Follow-up", "Customer needs a human", "ORD-1001")
    assert set(result) == {"ticket_id", "subject", "message"}
    assert result["message"] == "Support ticket created for human follow-up."
