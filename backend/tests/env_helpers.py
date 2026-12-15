"""Shared credential lookup for live integration tests.

Integration tests must never pick up a developer's real credentials by accident.
`backend/tests/conftest.py` marks every run offline, and this helper is the only
place that knows how to read optional credentials, so the rule is enforced once.
"""

from __future__ import annotations

import os
from pathlib import Path


def read_env(key: str) -> str | None:
    """Return a credential for a live test, or None when the run is offline."""
    if os.getenv("SUPPORTBOT_TEST_OFFLINE"):
        return None
    value = os.getenv(key)
    if value:
        return value
    env_path = Path(".env")
    if not env_path.exists():
        return None
    for line in env_path.read_text().splitlines():
        if line.startswith(key + "="):
            raw = line[len(key) + 1 :].strip()
            return raw or None
    return None
