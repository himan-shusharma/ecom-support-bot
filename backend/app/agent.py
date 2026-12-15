from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .config import get_settings
from .conversation_store import ConversationStore
from .customer_store import CustomerStore
from .data import KNOWLEDGE_BASE, ORDERS
from .database import get_database
from .memory_context import build_customer_context, build_system_prompt
from .prompts import SYSTEM_PROMPT
from .refund_policy import decide_refund
from .relevance import CONFIDENCE_THRESHOLD, SOURCE_THRESHOLD
from .repository import (
    InMemoryRepository,
    PostgresRepository,
    get_repository,
)
from .stores import get_customer_store
from .tickets import get_ticket_sink
from .tracing import begin_trace, finish_trace, timed_fields

SESSION_MEMORY: dict[str, list[dict[str, Any]]] = {}


TOOLS: list[dict[str, Any]] = [
    {
        "name": "lookup_order",
        "description": "Look up an order by its ID to get status, shipping date, and delivery estimate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID (e.g. ORD-1001 or a 32-character hex ID)",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "request_refund",
        "description": "Request a refund for a delivered order. Validates delivery status before approving.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "The order ID"},
                "reason": {"type": "string", "description": "The reason for the refund"},
            },
            "required": ["order_id", "reason"],
        },
    },
    {
        "name": "search_knowledge_base",
        "description": "Search product guides and store policies for answers to customer questions.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The customer's question"}},
            "required": ["query"],
        },
    },
    {
        "name": "create_ticket",
        "description": "Create a support ticket for a human agent when the bot cannot resolve the issue.",
        "input_schema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "description": "Short description of the issue"},
                "description": {"type": "string", "description": "Full details of the problem"},
                "order_id": {
                    "type": "string",
                    "description": "Associated order ID if applicable",
                },
            },
            "required": ["subject", "description"],
        },
    },
]


@dataclass
class ToolEvent:
    name: str
    input: dict[str, Any]
    output: dict[str, Any]


MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 1024
MAX_TOOL_ROUNDS = 6
MAX_HISTORY_MESSAGES = 20
LLM_TIMEOUT_SECONDS = 30.0

_LOG = logging.getLogger(__name__)

_NO_REPLY = "I'm sorry, I couldn't process that request."
_STEP_LIMIT_REPLY = (
    "I stopped after several steps without finishing, so I have not completed this request. "
    "Please retry with a narrower question or contact support."
)


@dataclass
class TurnContext:
    messages: list[dict[str, Any]]
    customer_id: str | None
    customer_store: CustomerStore
    system_prompt: str
    returning_customer: bool


def _prepare_turn(
    session_id: str,
    message: str,
    customer_email: str | None,
    conv_store: ConversationStore | None,
    customer_store: CustomerStore | None,
) -> TurnContext:
    """Load history and customer context once, for both the sync and stream paths."""
    if conv_store is not None:
        prior: list[dict[str, Any]] = conv_store.load_turns(session_id)
    else:
        prior = SESSION_MEMORY.get(session_id, [])[-MAX_HISTORY_MESSAGES:]
    messages: list[dict[str, Any]] = [*prior, {"role": "user", "content": message}]

    effective_store = customer_store if customer_store is not None else get_customer_store()
    customer_id: str | None = None
    returning_customer = False
    system_prompt = SYSTEM_PROMPT
    if customer_email:
        customer = effective_store.upsert_customer(email=customer_email, name="")
        customer_id = customer["customer_id"]
        effective_store.link_session(session_id, customer_id)
        facts = effective_store.load_memory_facts(customer_id)
        prior_orders = effective_store.get_customer_orders(customer_id)
        returning_customer = bool(facts or prior_orders)
        context = build_customer_context(facts=facts, prior_order_ids=prior_orders)
        system_prompt = build_system_prompt(customer_context=context)

    return TurnContext(
        messages=messages,
        customer_id=customer_id,
        customer_store=effective_store,
        system_prompt=system_prompt,
        returning_customer=returning_customer,
    )


def _execute_tool_event(
    name: str,
    inputs: dict[str, Any],
    repo: Any,
    turn: TurnContext,
    trace: Any,
) -> tuple[Any, ToolEvent]:
    """Run one tool call. Failures become a structured result, never a 500."""
    try:
        result = _execute_tool(name, inputs, repo=repo)
    except Exception:
        _LOG.warning("tool %s failed", name, exc_info=True)
        result = {
            "error": "tool_failed",
            "message": f"The {name} tool could not be completed.",
        }
    degraded = isinstance(result, dict) and "error" in result
    trace.observe("tool_call", {"name": name, "degraded": degraded})
    if name == "lookup_order" and turn.customer_id:
        order_id = inputs.get("order_id")
        if order_id:
            turn.customer_store.link_order(turn.customer_id, order_id)
    return result, ToolEvent(name, inputs, result)


def _persist_turn(
    session_id: str,
    message: str,
    reply: str,
    conv_store: ConversationStore | None,
) -> None:
    """Store plain text turns in exactly one place, bounded."""
    if conv_store is not None:
        conv_store.save_turn(session_id, "user", message)
        conv_store.save_turn(session_id, "assistant", reply)
        return
    history = SESSION_MEMORY.setdefault(session_id, [])
    history.extend(
        [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
    )
    del history[:-MAX_HISTORY_MESSAGES]


def _build_result(
    reply: str,
    tool_events: list[ToolEvent],
    session_id: str,
    mode: str,
    returning_customer: bool,
) -> dict[str, Any]:
    return {
        "reply": reply,
        "tool_events": [
            {"name": event.name, "input": event.input, "output": event.output}
            for event in tool_events
        ],
        "sources": _extract_sources(tool_events),
        "session_id": session_id,
        "mode": mode,
        "returning_customer": returning_customer,
    }


def _error_payload(request_id: str) -> dict[str, Any]:
    return {
        "code": "internal_error",
        "message": "Something went wrong handling this request. Please retry.",
        "request_id": request_id,
    }


def _done_payload(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": result["session_id"],
        "tool_count": len(result["tool_events"]),
        "sources": result["sources"],
        "returning_customer": result.get("returning_customer", False),
    }


def _text_of(content: list[Any], default: str = _NO_REPLY) -> str:
    return next((block.text for block in content if hasattr(block, "text")), default)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def lookup_order(order_id: str) -> dict[str, Any]:
    order = get_repository().get_order(order_id)
    if not order:
        return {"found": False, "message": f"No order found for {order_id}."}
    return {"found": True, "order": order}


def request_refund(order_id: str, reason: str) -> dict[str, Any]:
    order = get_repository().get_order(order_id)
    return decide_refund(order, reason).as_tool_result()


def create_ticket(subject: str, description: str, order_id: str | None = None) -> dict[str, Any]:
    ticket = get_ticket_sink().create(subject=subject, description=description, order_id=order_id)
    return ticket.as_tool_result()


def search_knowledge_base(query: str, repo=None) -> list[dict[str, Any]]:
    r = repo if repo is not None else get_repository()
    return r.search_knowledge(query)


def _execute_tool(name: str, inputs: dict[str, Any], repo=None) -> dict[str, Any] | list[Any]:
    if name == "lookup_order":
        return lookup_order(**inputs)
    if name == "request_refund":
        return request_refund(**inputs)
    if name == "search_knowledge_base":
        return search_knowledge_base(repo=repo, **inputs)
    if name == "create_ticket":
        return create_ticket(**inputs)
    return {"error": f"Unknown tool: {name}"}


# ---------------------------------------------------------------------------
# Repository selection by mode
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _keyword_repository() -> InMemoryRepository:
    return InMemoryRepository(orders=ORDERS, knowledge_documents=KNOWLEDGE_BASE)


@lru_cache(maxsize=1)
def _fulltext_repository() -> Any:
    """Phase 2 comparison: Postgres full-text only, no embeddings or reranking."""
    settings = get_settings()
    database = get_database()
    if database is None or settings.data_backend != "postgres":
        return _keyword_repository()
    return PostgresRepository(
        database=database,
        fallback=_keyword_repository(),
        voyage_api_key=None,
        enable_reranking=False,
        candidate_depth=settings.retrieval_candidate_depth,
        final_depth=settings.retrieval_final_depth,
        retrieval_mode=settings.retrieval_mode,
    )


def _repo_for_mode(mode: str):
    """phase1 and phase2 are fixed comparison adapters; everything else is configured."""
    if mode == "phase1":
        return _keyword_repository()
    if mode == "phase2":
        return _fulltext_repository()
    return get_repository()


# ---------------------------------------------------------------------------
# Phase 3 / 4 — Claude agent tool loop (synchronous)
# ---------------------------------------------------------------------------


def _handle_message_impl(
    session_id: str,
    message: str,
    mode: str = "phase3",
    customer_email: str | None = None,
    conv_store: ConversationStore | None = None,
    customer_store: CustomerStore | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    trace = begin_trace(session_id, {"mode": mode, "request": "chat"})

    if mode in ("phase1", "phase2") or not settings.anthropic_api_key:
        return _handle_message_deterministic(
            session_id, message, mode=mode, trace=trace, conv_store=conv_store
        )

    import anthropic

    repo = _repo_for_mode(mode)
    if hasattr(repo, "tracer"):
        repo.tracer = trace

    turn = _prepare_turn(session_id, message, customer_email, conv_store, customer_store)
    client = anthropic.Anthropic(
        api_key=settings.anthropic_api_key,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=2,
    )
    tool_events: list[ToolEvent] = []
    reply = _NO_REPLY

    for _round in range(MAX_TOOL_ROUNDS):
        started = time.monotonic()
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=turn.system_prompt,
            tools=TOOLS,
            messages=turn.messages,
        )
        usage = _usage_metadata(response)
        trace.observe(
            "generation",
            timed_fields(
                started,
                model=MODEL,
                **usage,
                estimated_cost_usd=_estimated_cost(usage),
                degraded=False,
            ),
        )

        assistant_content = response.content
        turn.messages.append({"role": "assistant", "content": assistant_content})

        if response.stop_reason != "tool_use":
            reply = _text_of(assistant_content, reply)
            break

        tool_result_blocks: list[dict[str, Any]] = []
        for block in assistant_content:
            if block.type != "tool_use":
                continue
            inputs = dict(block.input)
            result, event = _execute_tool_event(block.name, inputs, repo, turn, trace)
            tool_events.append(event)
            tool_result_blocks.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result)}
            )
        turn.messages.append({"role": "user", "content": tool_result_blocks})
    else:
        reply = _STEP_LIMIT_REPLY

    _persist_turn(session_id, message, reply, conv_store)
    finish_trace(session_id)
    return _build_result(reply, tool_events, session_id, mode, turn.returning_customer)


def handle_message(
    session_id: str,
    message: str,
    mode: str = "phase3",
    customer_email: str | None = None,
    conv_store: ConversationStore | None = None,
    customer_store: CustomerStore | None = None,
) -> dict[str, Any]:
    """Run a chat request. Tracing is always closed, including on exceptions."""
    try:
        return _handle_message_impl(
            session_id, message, mode, customer_email, conv_store, customer_store
        )
    except Exception:
        # The implementation owns the handle, but this fallback covers failures
        # before it can return (for example, a provider exception).
        finish_trace(session_id)
        raise


# ---------------------------------------------------------------------------
# Phase 4 — SSE streaming generator
# ---------------------------------------------------------------------------


def _handle_message_stream_impl(
    session_id: str,
    message: str,
    customer_email: str | None = None,
    conv_store: ConversationStore | None = None,
    customer_store: CustomerStore | None = None,
    request_id: str | None = None,
):
    """Generator yielding SSE-formatted events.

    Shares history, customer context, tool execution, persistence, and limits
    with the synchronous path; only the token delivery differs.
    """
    settings = get_settings()
    trace = begin_trace(session_id, {"mode": "phase4", "request": "chat_stream"})
    request_id = request_id or uuid.uuid4().hex[:12]

    if not settings.anthropic_api_key:
        try:
            result = _handle_message_deterministic(
                session_id, message, mode="phase3", trace=trace, conv_store=conv_store
            )
            yield _sse("token", {"text": result["reply"]})
            for event in result["tool_events"]:
                yield _sse("tool_result", event)
            yield _sse("done", {**_done_payload(result), "request_id": request_id})
        except Exception:
            _LOG.exception("chat stream failed", extra={"request_id": request_id})
            yield _sse("error", _error_payload(request_id))
        return

    import anthropic

    tool_events: list[ToolEvent] = []
    final_reply = ""

    try:
        repo = _repo_for_mode("phase4")
        if hasattr(repo, "tracer"):
            repo.tracer = trace
        turn = _prepare_turn(session_id, message, customer_email, conv_store, customer_store)
        client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=2,
        )
        for _round in range(MAX_TOOL_ROUNDS):
            tool_result_blocks: list[dict[str, Any]] = []
            round_text = ""
            stop_reason = None
            started = time.monotonic()

            with client.messages.stream(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=turn.system_prompt,
                tools=TOOLS,
                messages=turn.messages,
            ) as stream:
                current_tool_use: dict[str, Any] | None = None
                current_input_json = ""

                for event in stream:
                    etype = event.type

                    if etype == "content_block_start":
                        block = event.content_block
                        if block.type == "tool_use":
                            current_tool_use = {"id": block.id, "name": block.name}
                            current_input_json = ""
                            yield _sse("tool_start", {"name": block.name})
                        elif block.type == "text":
                            current_tool_use = None

                    elif etype == "content_block_delta":
                        delta = event.delta
                        if delta.type == "text_delta":
                            round_text += delta.text
                            yield _sse("token", {"text": delta.text})
                        elif delta.type == "input_json_delta":
                            current_input_json += delta.partial_json

                    elif etype == "content_block_stop" and current_tool_use is not None:
                        name = current_tool_use["name"]
                        try:
                            parsed_input = (
                                json.loads(current_input_json) if current_input_json else {}
                            )
                        except json.JSONDecodeError:
                            parsed_input = None
                        if parsed_input is None:
                            result = {
                                "error": "invalid_tool_input",
                                "message": "The tool call was malformed and was not executed.",
                            }
                            event_out = ToolEvent(name, {}, result)
                        else:
                            result, event_out = _execute_tool_event(
                                name, parsed_input, repo, turn, trace
                            )
                        tool_events.append(event_out)
                        yield _sse(
                            "tool_result",
                            {
                                "name": event_out.name,
                                "input": event_out.input,
                                "output": event_out.output,
                            },
                        )
                        tool_result_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": current_tool_use["id"],
                                "content": json.dumps(result),
                            }
                        )
                        current_tool_use = None

                final_message = stream.get_final_message()
                usage = _usage_metadata(final_message)
                trace.observe(
                    "generation",
                    timed_fields(
                        started,
                        model=MODEL,
                        **usage,
                        estimated_cost_usd=_estimated_cost(usage),
                        degraded=False,
                    ),
                )
                stop_reason = final_message.stop_reason
                turn.messages.append({"role": "assistant", "content": final_message.content})

            if stop_reason != "tool_use":
                final_reply = round_text or final_reply or _NO_REPLY
                break
            turn.messages.append({"role": "user", "content": tool_result_blocks})
        else:
            final_reply = _STEP_LIMIT_REPLY
            yield _sse("token", {"text": final_reply})

        _persist_turn(session_id, message, final_reply, conv_store)
        yield _sse(
            "done",
            {
                "session_id": session_id,
                "tool_count": len(tool_events),
                "sources": _extract_sources(tool_events),
                "returning_customer": turn.returning_customer,
                "request_id": request_id,
            },
        )

    except Exception:
        _LOG.exception(
            "chat stream failed",
            extra={"request_id": request_id, "session_id": session_id},
        )
        yield _sse("error", _error_payload(request_id))


def handle_message_stream(
    session_id: str,
    message: str,
    customer_email: str | None = None,
    conv_store: ConversationStore | None = None,
    customer_store: CustomerStore | None = None,
    request_id: str | None = None,
):
    """Stream a chat request and always close its tracing context."""
    try:
        yield from _handle_message_stream_impl(
            session_id, message, customer_email, conv_store, customer_store, request_id
        )
    finally:
        finish_trace(session_id)


def _extract_sources(tool_events: list[ToolEvent]) -> list[dict[str, Any]]:
    """Collect unique cited sources from search_knowledge_base tool results.

    Returns {id, title, category, relevance} dicts sorted by relevance. Sources
    below SOURCE_THRESHOLD are suppressed: too weak to cite confidently.
    """
    seen: set[str] = set()
    sources: list[dict[str, Any]] = []
    for evt in tool_events:
        if evt.name != "search_knowledge_base":
            continue
        results = evt.output if isinstance(evt.output, list) else []
        for r in results:
            title = r.get("title", "")
            relevance = float(r.get("relevance", 0.0))
            if relevance < SOURCE_THRESHOLD or title in seen:
                continue
            seen.add(title)
            sources.append(
                {
                    "id": r.get("id", ""),
                    "title": title,
                    "category": r.get("category", ""),
                    "relevance": round(relevance, 4),
                }
            )
    return sorted(sources, key=lambda s: s["relevance"], reverse=True)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ---------------------------------------------------------------------------
# Compare — run phase1, phase2, phase3 concurrently
# ---------------------------------------------------------------------------


async def handle_compare(message: str) -> dict[str, Any]:
    loop = asyncio.get_event_loop()

    def run(mode: str) -> dict[str, Any]:
        import uuid

        session_id = f"compare-{mode}-{uuid.uuid4().hex[:8]}"
        return handle_message(session_id, message, mode=mode)

    results = await asyncio.gather(
        loop.run_in_executor(None, run, "phase1"),
        loop.run_in_executor(None, run, "phase2"),
        loop.run_in_executor(None, run, "phase3"),
    )

    return {
        "phase1": results[0],
        "phase2": results[1],
        "phase3": results[2],
    }


# ---------------------------------------------------------------------------
# Deterministic fallback — phase1 and phase2, and no-API-key path
# ---------------------------------------------------------------------------


def _history_messages(
    session_id: str, conv_store: ConversationStore | None
) -> list[dict[str, Any]]:
    """The same two adapters the model path uses: injected store, else process memory."""
    if conv_store is not None:
        return conv_store.load_turns(session_id)
    return list(SESSION_MEMORY.get(session_id, []))


def _recall_last_order_id(
    session_id: str, conv_store: ConversationStore | None = None
) -> str | None:
    for item in reversed(_history_messages(session_id, conv_store)):
        match = _extract_order_id(str(item.get("content", "")))
        if match:
            return match
    return None


def _extract_order_id(text: str) -> str | None:
    upper = re.search(r"\bORD-\d{4}\b", text.upper())
    if upper:
        return upper.group(0)
    olist = re.search(r"\b[a-f0-9]{32}\b", text.lower())
    if olist:
        return olist.group(0)
    return None


def _handle_message_deterministic(
    session_id: str,
    message: str,
    mode: str = "phase1",
    trace=None,
    conv_store: ConversationStore | None = None,
) -> dict[str, Any]:
    trace = trace or begin_trace(session_id, {"mode": mode, "request": "chat"})
    repo = _repo_for_mode(mode)
    tool_events: list[ToolEvent] = []
    order_id = _extract_order_id(message) or _recall_last_order_id(session_id, conv_store)
    lower = message.lower()

    if any(p in lower for p in ["where is my order", "order status", "track my order"]):
        if not order_id:
            reply = "Please share your order ID so I can look it up."
        else:
            result = lookup_order(order_id)
            tool_events.append(ToolEvent("lookup_order", {"order_id": order_id}, result))
            if result["found"]:
                o = result["order"]
                reply = (
                    f"Order {order_id} is currently {o['status']}. "
                    f"It shipped on {o['shipping_date']} and is expected by {o['delivery_estimate']}."
                )
            else:
                reply = result["message"]
    elif "refund" in lower:
        if not order_id:
            reply = "I can help with that refund request. Please share the order ID first."
        else:
            lookup_result = lookup_order(order_id)
            tool_events.append(ToolEvent("lookup_order", {"order_id": order_id}, lookup_result))
            decision = decide_refund(
                lookup_result.get("order") if lookup_result["found"] else None, message
            )
            if decision.approved:
                tool_events.append(
                    ToolEvent(
                        "request_refund",
                        {"order_id": order_id, "reason": message},
                        decision.as_tool_result(),
                    )
                )
            reply = decision.message
    elif any(p in lower for p in ["ticket", "human", "agent", "escalate"]):
        result = create_ticket("Customer support follow-up", message, order_id)
        tool_events.append(
            ToolEvent(
                "create_ticket",
                {"subject": "Customer support follow-up", "order_id": order_id},
                result,
            )
        )
        reply = f"{result['message']} Reference: {result['ticket_id']}."
    else:
        results = search_knowledge_base(message, repo=repo)
        trace.observe(
            "sparse_retrieval",
            {
                "candidate_depth": len(results),
                "final_depth": min(3, len(results)),
                "document_ids": [r.get("id") for r in results],
                "stage_ranks": list(range(1, len(results) + 1)),
                "degraded": not results,
            },
        )
        tool_events.append(ToolEvent("search_knowledge_base", {"query": message}, results))
        top = results[0] if results else None
        top_relevance = 0.0
        if top is not None:
            top_relevance = float(top.get("relevance", top.get("score", 0.0)))
        if top is not None and top_relevance >= CONFIDENCE_THRESHOLD:
            reply = f"Here's the best answer I found from {top['title']}: {top['content']}"
        else:
            result = create_ticket("Low-confidence support query", message, order_id)
            tool_events.append(
                ToolEvent(
                    "create_ticket",
                    {"subject": "Low-confidence support query", "order_id": order_id},
                    result,
                )
            )
            reply = (
                "I'm not confident enough to answer that from the current knowledge base. "
                f"I created a follow-up ticket: {result['ticket_id']}."
            )

    _persist_turn(session_id, message, reply, conv_store)
    for event in tool_events:
        trace.observe("tool_call", {"name": event.name, "degraded": False})
    result = {
        "reply": reply,
        "tool_events": [
            {"name": e.name, "input": e.input, "output": e.output} for e in tool_events
        ],
        "sources": _extract_sources(tool_events),
        "session_id": session_id,
        "mode": mode,
    }
    finish_trace(session_id)
    return result


def _usage_metadata(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    result: dict[str, int] = {}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if isinstance(value, int):
            result[key] = value
    return result


def _estimated_cost(usage: dict[str, int]) -> float | None:
    if not usage:
        return None
    # Approximate Haiku pricing. This is operational metadata only.
    return round(
        (usage.get("input_tokens", 0) * 0.8 + usage.get("output_tokens", 0) * 4) / 1_000_000, 8
    )
