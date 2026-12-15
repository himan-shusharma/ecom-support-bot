"""Test isolation.

The application reads `.env` from the working directory, so a developer's real
credentials used to leak into the suite: integration tests then made live
Postgres/Voyage calls and could hang for minutes. Tests must never depend on the
machine's secrets, so this module runs before any test module is imported and:

1. forces the offline, in-memory configuration;
2. marks the run as offline so helpers that read `.env` directly skip;
3. fails any single test that blocks longer than a bounded time instead of
   hanging the whole suite.
"""

from __future__ import annotations

import os
import signal

# Must happen at import time: test modules evaluate skipUnless() at import.
os.environ["SUPPORTBOT_TEST_OFFLINE"] = "1"
os.environ["SUPPORTBOT_DATA_BACKEND"] = "memory"
os.environ["DATABASE_URL"] = ""
os.environ["VOYAGE_API_KEY"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["SUPPORTBOT_TRACE_ENABLED"] = "false"
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""

_TIMEOUT_SECONDS = int(os.environ.get("SUPPORTBOT_TEST_TIMEOUT", "60"))


def _timeout(signum, frame):  # noqa: ANN001, ARG001
    raise TimeoutError(f"test exceeded {_TIMEOUT_SECONDS}s; it is probably blocking on the network")


def pytest_runtest_setup(item) -> None:  # noqa: ANN001, ARG001
    from backend.app.agent import _FALLBACK_MEMORY, SESSION_MEMORY
    from backend.app.config import reset_settings

    SESSION_MEMORY.clear()
    _FALLBACK_MEMORY.clear()
    reset_settings()
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(_TIMEOUT_SECONDS)


def pytest_runtest_teardown(item, nextitem) -> None:  # noqa: ANN001, ARG001
    from backend.app.config import reset_settings
    from backend.app.database import reset_database
    from backend.app.stores import reset_stores
    from backend.app.tickets import reset_ticket_sink

    if hasattr(signal, "SIGALRM"):
        signal.alarm(0)
    reset_stores()
    reset_ticket_sink()
    reset_database()
    reset_settings()
