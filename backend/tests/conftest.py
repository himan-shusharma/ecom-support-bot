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
import sys

# Read before the purge below removes every SUPPORTBOT_* key.
_TIMEOUT_SECONDS = int(os.environ.get("SUPPORTBOT_TEST_TIMEOUT", "60"))

# Must happen at import time: test modules evaluate skipUnless() at import.
# Drop every key a developer's shell or .env could have supplied, not a known list.
for _key in list(os.environ):
    if _key.startswith("SUPPORTBOT_") or _key in {
        "DATABASE_URL",
        "VOYAGE_API_KEY",
        "ANTHROPIC_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    }:
        del os.environ[_key]

os.environ["SUPPORTBOT_TEST_OFFLINE"] = "1"
os.environ["SUPPORTBOT_DATA_BACKEND"] = "memory"
os.environ["DATABASE_URL"] = ""
os.environ["VOYAGE_API_KEY"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["SUPPORTBOT_TRACE_ENABLED"] = "false"
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""


def _timeout(signum, frame):  # noqa: ANN001, ARG001
    raise TimeoutError(f"test exceeded {_TIMEOUT_SECONDS}s; it is probably blocking on the network")


def pytest_runtest_setup(item) -> None:  # noqa: ANN001, ARG001
    from backend.app.agent import SESSION_MEMORY
    from backend.app.config import reset_settings

    SESSION_MEMORY.clear()
    reset_settings()
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(_TIMEOUT_SECONDS)


def pytest_runtest_teardown(item, nextitem) -> None:  # noqa: ANN001, ARG001
    from backend.app import agent, repository
    from backend.app.config import reset_settings
    from backend.app.database import reset_database
    from backend.app.stores import reset_stores
    from backend.app.tickets import reset_ticket_sink

    if hasattr(signal, "SIGALRM"):
        signal.alarm(0)
    agent._keyword_repository.cache_clear()
    agent._fulltext_repository.cache_clear()
    repository.get_repository.cache_clear()
    main_module = sys.modules.get("backend.app.main")
    if main_module is not None:
        main_module.reset_limiter()
    reset_stores()
    reset_ticket_sink()
    reset_database()
    reset_settings()
