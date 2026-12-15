"""Shared credential lookup for live integration tests.

Integration tests must never pick up a developer's real credentials by
accident. `backend/tests/conftest.py` marks every run offline, and this helper
is the only place that knows how to read optional credentials.
"""

from __future__ import annotations

import os

from dotenv import dotenv_values


def read_env(key: str) -> str | None:
    """Return a credential for a live test, or None when the run is offline."""
    if os.getenv("SUPPORTBOT_TEST_OFFLINE"):
        return None
    return os.getenv(key) or dotenv_values(".env").get(key) or None
