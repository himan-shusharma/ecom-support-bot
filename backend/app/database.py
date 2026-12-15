"""One owner for database connections.

Every query used to open and close its own connection, so the system was both
contended and leaky. This module hides a small bounded pool behind a single
interface: `Database.connection()` yields a healthy connection and always gives
it back.

The pool is deliberately boring: a LifoQueue of idle connections, a count under
a lock, a connect timeout, and discard-on-failure. The connector is injectable
so pool behaviour can be tested without a database.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Protocol

_LOG = logging.getLogger(__name__)


class PoolClosedError(RuntimeError):
    """Raised when a connection is requested from a closed pool."""


class PoolExhaustedError(RuntimeError):
    """Raised when no connection becomes available within the acquire timeout."""


class Database(Protocol):
    @contextmanager
    def connection(self) -> Iterator[Any]: ...


class PostgresDatabase:
    """Thread-safe bounded pool of psycopg connections."""

    def __init__(
        self,
        dsn: str,
        *,
        max_size: int = 10,
        acquire_timeout: float = 5.0,
        connect_timeout: int = 5,
        connector: Callable[[], Any] | None = None,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be at least 1")
        self._dsn = dsn
        self._max_size = max_size
        self._acquire_timeout = acquire_timeout
        self._connect_timeout = connect_timeout
        self._connector = connector or self._connect
        self._idle: queue.LifoQueue[Any] = queue.LifoQueue()
        self._lock = threading.Lock()
        self._created = 0
        self._closed = False

    def _connect(self) -> Any:
        import psycopg

        return psycopg.connect(self._dsn, connect_timeout=self._connect_timeout)

    @property
    def size(self) -> int:
        """Number of live connections owned by the pool."""
        with self._lock:
            return self._created

    def _acquire(self) -> Any:
        with self._lock:
            if self._closed:
                raise PoolClosedError("database pool is closed")

        # An idle connection is always preferred over opening a new one.
        try:
            connection = self._idle.get_nowait()
        except queue.Empty:
            connection = None
        if connection is not None:
            return self._replace_closed(connection) if connection.closed else connection

        with self._lock:
            if self._closed:
                raise PoolClosedError("database pool is closed")
            may_create = self._created < self._max_size
            if may_create:
                self._created += 1

        if may_create:
            try:
                return self._connector()
            except BaseException:
                with self._lock:
                    self._created -= 1
                raise

        try:
            connection = self._idle.get(timeout=self._acquire_timeout)
        except queue.Empty as exc:
            raise PoolExhaustedError(
                f"no database connection available within {self._acquire_timeout}s"
            ) from exc
        return self._replace_closed(connection) if connection.closed else connection

    def _replace_closed(self, connection: Any) -> Any:
        # Keeping the count correct matters more than the replacement: one lock
        # section decides whether a slot exists, so concurrent acquires cannot
        # both grow the pool past max_size.
        with self._lock:
            self._created = max(0, self._created - 1)
            pool_closed = self._closed
            if not pool_closed and self._created < self._max_size:
                self._created += 1
                may_replace = True
            else:
                may_replace = False
        try:
            connection.close()
        except Exception:
            _LOG.debug("closing a dead connection failed", exc_info=True)
        if not may_replace:
            if pool_closed:
                raise PoolClosedError("database pool is closed")
            raise PoolExhaustedError("no free slot to replace a dead connection")
        try:
            return self._connector()
        except BaseException:
            with self._lock:
                self._created -= 1
            raise

    def _discard(self, connection: Any) -> None:
        with self._lock:
            self._created = max(0, self._created - 1)
        try:
            connection.close()
        except Exception:
            _LOG.debug("closing a dead connection failed", exc_info=True)

    def _release(self, connection: Any) -> None:
        if getattr(connection, "closed", False):
            self._discard(connection)
            return
        with self._lock:
            if self._closed:
                closed = True
            else:
                self._idle.put(connection)
                closed = False
        if closed:
            self._discard(connection)

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """Yield a pooled connection; commit on success, roll back on failure."""
        connection = self._acquire()
        try:
            yield connection
        except BaseException:
            try:
                connection.rollback()
            except Exception:
                self._discard(connection)
                raise
            self._release(connection)
            raise
        else:
            try:
                connection.commit()
            except Exception:
                self._discard(connection)
                raise
            self._release(connection)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        while True:
            try:
                connection = self._idle.get_nowait()
            except queue.Empty:
                break
            self._discard(connection)


@lru_cache(maxsize=1)
def get_database() -> PostgresDatabase | None:
    """Return the process-wide pool, or None when no database is configured."""
    from .config import get_settings

    settings = get_settings()
    if not settings.database_url:
        return None
    return PostgresDatabase(settings.database_url)


def reset_database() -> None:
    """Close and forget the pool. Tests and shutdown use it."""
    database = get_database()
    if database is not None:
        database.close()
    get_database.cache_clear()
