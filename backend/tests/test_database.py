"""Pool behaviour, tested through the Database interface with a fake connector."""

from __future__ import annotations

import threading
import time

import pytest

from backend.app.database import PoolClosedError, PoolExhaustedError, PostgresDatabase


class FakeConnection:
    def __init__(self) -> None:
        self.closed = False
        self.commits = 0
        self.rollbacks = 0
        self.close_calls = 0
        self.fail_rollback = False
        self.close_gate: threading.Event | None = None

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1
        if self.fail_rollback:
            raise RuntimeError("connection is broken")

    def close(self) -> None:
        if self.close_gate is not None:
            self.close_gate.wait(2)
        self.closed = True
        self.close_calls += 1


class Connector:
    def __init__(self) -> None:
        self.created: list[FakeConnection] = []

    def __call__(self) -> FakeConnection:
        connection = FakeConnection()
        self.created.append(connection)
        return connection


def make_pool(
    max_size: int = 2, acquire_timeout: float = 0.05
) -> tuple[PostgresDatabase, Connector]:
    connector = Connector()
    pool = PostgresDatabase(
        "postgresql://unused",
        max_size=max_size,
        acquire_timeout=acquire_timeout,
        connector=connector,
    )
    return pool, connector


def test_connection_is_reused_after_release() -> None:
    pool, connector = make_pool()
    with pool.connection() as first:
        pass
    with pool.connection() as second:
        pass
    assert first is second
    assert len(connector.created) == 1
    assert first.commits == 2


def test_pool_grows_to_max_size_and_then_blocks() -> None:
    pool, connector = make_pool(max_size=2)
    held = []
    with pool.connection() as a:
        held.append(a)
        with pool.connection() as b:
            held.append(b)
            with pytest.raises(PoolExhaustedError):
                with pool.connection():
                    pass
    assert len(connector.created) == 2


def test_failure_rolls_back_and_keeps_the_connection() -> None:
    pool, connector = make_pool()
    with pytest.raises(ValueError):
        with pool.connection():
            raise ValueError("boom")
    with pool.connection() as connection:
        pass
    assert connection is connector.created[0]
    assert connection.rollbacks == 1
    assert connection.commits == 1


def test_broken_connection_is_discarded() -> None:
    pool, connector = make_pool()
    with pytest.raises(RuntimeError):
        with pool.connection() as connection:
            connection.fail_rollback = True
            raise ValueError("boom")
    assert connector.created[0].close_calls == 1
    assert pool.size == 0
    with pool.connection() as replacement:
        pass
    assert replacement is connector.created[1]


def test_closed_connection_is_replaced_on_acquire() -> None:
    pool, connector = make_pool()
    with pool.connection() as connection:
        pass
    connection.closed = True
    with pool.connection() as replacement:
        pass
    assert replacement is not connection
    assert len(connector.created) == 2


def test_release_after_close_does_not_leak() -> None:
    pool, connector = make_pool()
    with pool.connection() as connection:
        pool.close()
    assert pool.size == 0
    assert connection.close_calls == 1


def test_replacing_closed_connections_keeps_the_cap() -> None:
    pool, connector = make_pool(max_size=1)
    with pool.connection() as connection:
        pass
    connection.closed = True
    with pool.connection():
        pass
    assert pool.size == 1
    assert len(connector.created) == 2


def test_replacing_a_closed_connection_never_exceeds_the_cap() -> None:
    """The count is decided under one lock, before the dead connection closes."""
    gate = threading.Event()
    pool, connector = make_pool(max_size=1)
    pool._acquire_timeout = 2.0
    with pool.connection() as first:
        pass
    first.closed = True  # the idle connection died while nobody held it
    first.close_gate = gate

    finished: list[str] = []

    def replace() -> None:
        with pool.connection():
            pass
        finished.append("replace")

    def contender() -> None:
        with pool.connection():
            pass
        finished.append("contender")

    replacer = threading.Thread(target=replace)
    contender_thread = threading.Thread(target=contender)
    replacer.start()
    time.sleep(0.05)  # replacer is blocked closing the dead connection
    contender_thread.start()
    time.sleep(0.05)  # contender cannot be granted a second slot
    gate.set()
    replacer.join(5)
    contender_thread.join(5)

    assert not replacer.is_alive() and not contender_thread.is_alive()
    assert sorted(finished) == ["contender", "replace"]
    assert pool.size == 1


def test_close_rejects_new_connections() -> None:
    pool, _ = make_pool()
    with pool.connection():
        pass
    pool.close()
    with pytest.raises(PoolClosedError):
        with pool.connection():
            pass


def test_concurrent_holders_never_exceed_max_size() -> None:
    pool, _ = make_pool(max_size=3, acquire_timeout=1.0)
    in_use = 0
    peak = 0
    lock = threading.Lock()

    def worker() -> None:
        nonlocal in_use, peak
        with pool.connection():
            with lock:
                in_use += 1
                peak = max(peak, in_use)
            time.sleep(0.01)
            with lock:
                in_use -= 1

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert peak <= 3
