"""Durable hand-off for escalations.

`create_ticket` used to invent an id and nothing else happened. The agent now
depends on a TicketSink: the local adapter writes an auditable record, and a
real provider (Zendesk, Intercom, HubSpot) is another adapter at the same seam.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    subject: str
    description: str
    order_id: str | None
    created_at: str

    def as_tool_result(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "subject": self.subject,
            "message": "Support ticket created for human follow-up.",
        }


def new_ticket_id(order_id: str | None) -> str:
    suffix = order_id[-4:] if order_id else "GEN"
    return f"TCK-{suffix}-{uuid.uuid4().hex[:6].upper()}"


def _now() -> str:
    return datetime.now(tz=UTC).isoformat()


class TicketSink(Protocol):
    def create(self, subject: str, description: str, order_id: str | None = None) -> Ticket: ...


class InMemoryTicketSink:
    """Default adapter: keeps tickets for the life of the process."""

    def __init__(self) -> None:
        self.tickets: list[Ticket] = []
        self._lock = threading.Lock()

    def create(self, subject: str, description: str, order_id: str | None = None) -> Ticket:
        ticket = Ticket(new_ticket_id(order_id), subject, description, order_id, _now())
        with self._lock:
            self.tickets.append(ticket)
        return ticket


class JsonlTicketSink:
    """Append-only JSONL adapter: a durable, inspectable audit trail."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def create(self, subject: str, description: str, order_id: str | None = None) -> Ticket:
        ticket = Ticket(new_ticket_id(order_id), subject, description, order_id, _now())
        line = json.dumps(asdict(ticket), sort_keys=True)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return ticket


@lru_cache(maxsize=1)
def get_ticket_sink() -> TicketSink:
    from .config import get_settings

    path = get_settings().ticket_log_path
    if path:
        return JsonlTicketSink(path)
    return InMemoryTicketSink()


def reset_ticket_sink() -> None:
    get_ticket_sink.cache_clear()
