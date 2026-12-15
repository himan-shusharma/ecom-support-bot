"""Selects the durable adapters for customer memory and conversations.

The Postgres implementations existed but nothing ever constructed them, so a
deployment silently lost memory and history on restart. This module is the one
place that decides which adapter the process uses.
"""

from __future__ import annotations

from functools import lru_cache

from .config import get_settings
from .conversation_store import (
    ConversationStore,
    InMemoryConversationStore,
    PostgresConversationStore,
)
from .customer_store import CustomerStore, InMemoryCustomerStore, PostgresCustomerStore
from .database import get_database


def _database():
    settings = get_settings()
    if settings.data_backend != "postgres":
        return None
    return get_database()


@lru_cache(maxsize=1)
def get_customer_store() -> CustomerStore:
    database = _database()
    if database is not None:
        return PostgresCustomerStore(database)
    return InMemoryCustomerStore()


@lru_cache(maxsize=1)
def get_conversation_store() -> ConversationStore:
    database = _database()
    if database is not None:
        return PostgresConversationStore(database)
    return InMemoryConversationStore()


def reset_stores() -> None:
    """Forget the selected adapters. Tests and shutdown use it."""
    get_customer_store.cache_clear()
    get_conversation_store.cache_clear()
