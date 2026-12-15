"""Test doubles for seams that are injected rather than created."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock


class FakeDatabase:
    """A Database that hands out one supplied connection and records use.

    Tests that never touch storage can assert `calls == 0`, which is stronger
    than patching a driver: it proves the adapter was not reached.
    """

    def __init__(self, connection: Any | None = None) -> None:
        self.connection_obj = connection if connection is not None else MagicMock()
        self.calls = 0

    @contextmanager
    def connection(self) -> Iterator[Any]:
        self.calls += 1
        yield self.connection_obj
