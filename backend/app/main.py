from __future__ import annotations

import hmac
import logging
import uuid
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agent import handle_compare, handle_message, handle_message_stream
from .config import get_settings
from .database import get_database
from .eval_dashboard import render_dashboard
from .rate_limit import SlidingWindowLimiter
from .stores import get_conversation_store

_LOG = logging.getLogger(__name__)
_SETTINGS = get_settings()

# The interactive docs would otherwise be ungated routes around the API-key boundary.
app = FastAPI(title="SupportBot API", docs_url=None, redoc_url=None, openapi_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_SETTINGS.allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@lru_cache(maxsize=1)
def get_limiter() -> SlidingWindowLimiter:
    settings = get_settings()
    return SlidingWindowLimiter(
        limit=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )


def reset_limiter() -> None:
    get_limiter.cache_clear()


_SESSION_ID = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
_MESSAGE = Field(min_length=1, max_length=8000)
_EMAIL = Field(
    default=None,
    max_length=254,
    pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
)


class ChatRequest(BaseModel):
    session_id: str = _SESSION_ID
    message: str = _MESSAGE
    mode: Literal["phase1", "phase2", "phase3", "phase4"] = "phase3"
    customer_email: str | None = _EMAIL


class CompareRequest(BaseModel):
    message: str = _MESSAGE


class StreamRequest(BaseModel):
    session_id: str = _SESSION_ID
    message: str = _MESSAGE
    customer_email: str | None = _EMAIL


def require_api_key(authorization: Annotated[str | None, Header()] = None) -> None:
    """Shared-secret boundary. A gateway or identity provider owns real auth."""
    expected = get_settings().api_key
    if not expected:
        return
    if not _matches_api_key(authorization, expected):
        raise HTTPException(status_code=401, detail="unauthorized")


def _matches_api_key(provided: str | None, expected: str) -> bool:
    """Constant-time comparison over bytes: headers may carry non-ASCII text."""
    return hmac.compare_digest(
        (provided or "").encode("utf-8", "surrogateescape"),
        f"Bearer {expected}".encode(),
    )


def _trusted_proxies() -> set[str]:
    raw = get_settings().trusted_proxies
    return {item.strip() for item in raw.split(",") if item.strip()}


def _client_key(request: Request) -> str:
    """Identify the client without trusting a header anyone can send.

    X-Forwarded-For is honoured only when the direct peer is a configured
    trusted proxy, and then only the rightmost hop that is not itself a
    trusted proxy is used.
    """
    peer = request.client.host if request.client else "unknown"
    trusted = _trusted_proxies()
    if peer not in trusted:
        return peer
    hops = [
        hop.strip() for hop in request.headers.get("x-forwarded-for", "").split(",") if hop.strip()
    ]
    for hop in reversed(hops):
        if hop not in trusted:
            return hop
    return peer


def enforce_rate_limit(request: Request) -> None:
    if not get_limiter().allow(_client_key(request)):
        raise HTTPException(status_code=429, detail="too many requests")


Protected = [Depends(require_api_key), Depends(enforce_rate_limit)]


@app.middleware("http")
async def correlation_id(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:12])
    _LOG.exception("unhandled error", extra={"request_id": request_id})
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": "Something went wrong handling this request. Please retry.",
                "request_id": request_id,
            }
        },
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness: the process is up. It deliberately touches no dependency."""
    return {"status": "ok"}


@app.get("/ready")
def ready(response: Response) -> dict[str, str]:
    """Readiness: can this process actually serve requests?"""
    database = get_database()
    if database is None:
        return {"status": "ready", "database": "not_configured"}
    try:
        with database.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("select 1")
    except Exception:
        _LOG.warning("readiness check failed", exc_info=True)
        response.status_code = 503
        return {"status": "unavailable", "database": "error"}
    return {"status": "ready", "database": "ok"}


def run_fact_extraction(session_id: str, customer_email: str) -> None:
    """Load the session's turns, extract facts, persist them for the customer."""
    from .fact_extractor import extract_facts_from_conversation
    from .stores import get_customer_store

    settings = get_settings()
    conversation = get_conversation_store().load_turns(session_id)
    if not conversation:
        return
    facts = extract_facts_from_conversation(conversation, api_key=settings.anthropic_api_key)
    if not facts:
        return
    customer_store = get_customer_store()
    customer = customer_store.upsert_customer(email=customer_email, name="")
    for fact in facts:
        customer_store.save_memory_fact(
            customer_id=customer["customer_id"],
            fact_type=fact["fact_type"],
            fact_text=fact["fact_text"],
            confidence=fact["confidence"],
            source_session_id=session_id,
        )


@app.post("/api/chat", dependencies=Protected)
def chat(payload: ChatRequest, background_tasks: BackgroundTasks, request: Request) -> dict:
    # A sync route: FastAPI runs it in a worker thread, so provider and database
    # calls cannot block the event loop for other requests.
    result = handle_message(
        payload.session_id,
        payload.message,
        mode=payload.mode,
        customer_email=payload.customer_email,
        conv_store=get_conversation_store(),
    )
    result["request_id"] = request.state.request_id
    if payload.customer_email:
        background_tasks.add_task(
            run_fact_extraction,
            session_id=payload.session_id,
            customer_email=payload.customer_email,
        )
    return result


@app.post("/api/chat/stream", dependencies=Protected)
def chat_stream(payload: StreamRequest, request: Request) -> StreamingResponse:
    # StreamingResponse iterates a sync generator in a worker thread.
    return StreamingResponse(
        handle_message_stream(
            payload.session_id,
            payload.message,
            customer_email=payload.customer_email,
            conv_store=get_conversation_store(),
            request_id=request.state.request_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/compare", dependencies=Protected)
async def compare(payload: CompareRequest) -> dict:
    return await handle_compare(payload.message)


@app.get("/eval", response_class=HTMLResponse, dependencies=Protected)
def eval_dashboard() -> str:
    if not get_settings().eval_enabled:
        raise HTTPException(status_code=404, detail="not found")
    return render_dashboard()


@app.post("/eval/memory", dependencies=Protected)
def eval_memory() -> dict:
    """Run the memory evaluation. A POST because it writes a result file."""
    if not get_settings().eval_enabled:
        raise HTTPException(status_code=404, detail="not found")
    import json
    from pathlib import Path

    from backend.eval.memory_eval import run_memory_eval

    fixtures_path = Path(__file__).parent.parent / "eval" / "memory_fixtures.json"
    fixtures = json.loads(fixtures_path.read_text()) if fixtures_path.exists() else []
    result = run_memory_eval(fixtures)

    results_dir = Path(__file__).parent.parent / "eval" / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "memory_eval.json").write_text(json.dumps(result, indent=2))

    return result
