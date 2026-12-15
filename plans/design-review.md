# Design review: where the depth is, and where it isn't

Branch: `refactor/deep-module-redesign`
Date: 2026-12-15

This review uses the deep-module vocabulary: **module**, **interface**, **implementation**,
**depth**, **seam**, **adapter**, **leverage**, **locality**. The question for every part of the
system is the same: how much behaviour does a caller (or a test) get per unit of interface they
have to learn, and is the seam in a place that earns it?

## Verdict

The AI layer is genuinely deep and well evaluated. Retrieval, ranking, tracing, and the eval
harness are the strongest parts of the repository, and the decision records show real engineering
judgment.

The application shell around it is shallow in the worst way: a small public interface
(`handle_message`) sitting on top of a 748-line module that mixes tool schemas, tool bodies,
storage selection, conversation persistence, customer context assembly, two copies of the model
loop, SSE encoding, and a deterministic router. Every production control that matters
(timeouts, budgets, error boundaries, auth, pooling) is missing or leaked to the caller.

So the redesign is not "throw the AI work away". It is: keep the deep cores, cut the seams in
the right places, and delete the historical scaffolding that currently sits on the public
interface.

## Current module map

| Module | Interface | Implementation | Depth verdict |
|---|---|---|---|
| `app/agent.py` | 4 public functions | ~750 lines, 8 responsibilities | **Shallow in the harmful sense** — one interface hides a tangle, not a concept |
| `app/repository.py` | `Repository` (2 methods) | 500 lines, SQL + fusion + rerank + fallback | **Deep but over-wide** — two unrelated capabilities behind one protocol |
| `app/tracing.py` | `begin_trace` / `observe` / `finish_trace` | 219 lines, 4 adapters, fail-open | **Deep** — the best-shaped module in the app |
| `app/config.py` | `get_settings()` | hand-rolled `.env` parser, re-read per call | **Shallow** — no validation, no caching, ambient state |
| `app/customer_store.py` | `CustomerStore` (8 methods) | in-memory + Postgres adapters | **Reasonably deep**, but wide interface and never wired into the app |
| `app/conversation_store.py` | `ConversationStore` (2 methods) | in-memory + Postgres adapters | **Deep**, but never wired into the app |
| `app/data_loader.py` | loaders / chunkers / embedders | 512 lines | **Deep utility**, mixes ingestion, chunking policy, dedup, and vendor SDK |
| `app/main.py` | 7 HTTP routes | thin, but reaches into `agent` globals | **Shallow** — no validation, no error boundary, no auth |
| `app/eval_dashboard.py` | `render_dashboard()` | 304 lines of HTML | **Deep enough** for its job; one unescaped field path |
| `app/data.py` | constants | hardcoded KB + orders | **Duplicate source of truth** with `backend/knowledge/*.md` |

## The findings that matter

### 1. The `agent.py` god module has two implementations of one interface

`handle_message` (sync) and `handle_message_stream` (async) each re-implement: history load,
customer context, model loop, tool execution, order linkage, trace observation, persistence, and
source extraction. The streaming copy is ~170 lines that differ only in how tokens are emitted.
Any fix to tool semantics has to be made twice, so it will eventually be made once.

The interface is also dishonest: `mode: str` selects between four historical "phases", but the
caller cannot know what a mode guarantees. Mode is validated nowhere, it reaches a private
`_repo_for_mode` construction path, and it exists for a demo comparison page. A display concern
is on the production interface.

### 2. `mode` is a hypothetical seam presented as a real one

Only one adapter is actually deployed at a time. `_repo_for_mode` builds a fresh
`InMemoryRepository` or `PostgresRepository` **on every request**, so the seam costs a
connection per message and buys a comparison page. Two adapters (memory, Postgres) do justify a
seam for storage, but not four mode strings threaded through the API.

### 3. The same seam returns incomparable values

`Repository.search_knowledge` promises a `score`, but:

- `InMemoryRepository` returns a raw keyword-match count (1, 2, 3…).
- `PostgresRepository` returns `0.3 * ts_rank + 0.7 * cosine`, in `[0, 1]`.
- With RRF it returns reciprocal-rank-fusion scores, a third scale.
- Reranking replaces the score with Voyage relevance, a fourth scale.

Then `agent.py` compares that number against one constant, `HYBRID_CONFIDENCE_THRESHOLD = 0.30`.
The interface is under-specified, so no caller can treat the adapters uniformly, and the
escalation policy is calibrated against whichever adapter happens to be active.

### 4. Adapters disagree on conversation semantics

`ConversationStore` stores `{role, content: str}`. The live agent appends Anthropic content
blocks (including `tool_use` / `tool_result`) to `SESSION_MEMORY`, and `PostgresConversationStore`
drops them. Switching adapters silently changes what the model can remember. There are also two
independent in-process histories (`SESSION_MEMORY` and `_FALLBACK_MEMORY`) with different
semantics in the same process.

### 5. Postgres stores exist but nothing selects them

`PostgresCustomerStore` and `PostgresConversationStore` are constructed only in tests.
`main.py` and `agent.py` use the in-memory singletons unconditionally. This is an adapter with no
selector: memory and conversation history vanish on restart in every real deployment, while the
README implies Postgres-backed memory.

### 6. Ambient `.env` breaks test hermeticity (reproduced)

`get_settings()` re-reads `.env` from the current directory on every call, and several tests gate
live integration paths on the presence of `VOYAGE_API_KEY` / `DATABASE_URL` in that file. With the
developer `.env` present:

- `backend/tests/test_phase_modes.py` hangs (Postgres connection attempt).
- `backend/tests/test_retrieval_quality.py` hangs (live Voyage call).
- The full suite did not finish within 5 minutes.

With `SUPPORTBOT_DATA_BACKEND=memory DATABASE_URL=`, `test_phase_modes.py` passes (22 tests,
0.38s). A test suite that depends on the machine's secrets is not a regression gate.

### 7. Tests cross the interface instead of using it

Tests patch `backend.app.agent.get_repository` and reach into `SESSION_MEMORY`. That is the
classic sign the module is the wrong shape: the test wants to substitute a dependency that the
module creates internally rather than accepts.

### 8. Production controls are absent at the seam where they belong

- The model loop is `while True`: no iteration cap, token budget, cost budget, or wall clock.
- The Anthropic and Voyage clients have no timeout, retry policy, or circuit breaker.
- Every Postgres call opens and closes a new connection; no pool.
- Streaming errors are sent to the client as `str(exc)`.
- Request fields are unvalidated and unbounded.
- CORS is `*`, with no authentication or rate limiting.
- `get_health` checks nothing about its dependencies.

These are not style issues; they are the difference between a demo and a service.

### 9. Policy lives in an `if` statement inside a tool

`request_refund` decides eligibility inline. The model chooses to call it, the `if` decides
delivery and reason, and the reply is the tool's message. The business rule cannot be tested
without the agent, and it cannot be changed without touching the agent. The roadmap already
names this: "policy as code".

### 10. Duplicate sources of truth and dead weight

- `backend/app/data.py` hardcodes the same 15 documents that `backend/knowledge/*.md` holds.
- Stop-word list duplicated inline in `repository.py`; `agent.py`'s `_STOP_WORDS` is dead.
- `_CONFIDENCE_THRESHOLD = 0.7` defined independently in `customer_store.py` and
  `fact_extractor.py`.
- `.env` parsing duplicated between `config.py` and `cli.py`.

## Target design

Keep the deep cores. Reshape the shell. Proposed modules, each one interface with a real
implementation behind it:

```
app/
  chat/            ChatService            respond() / stream()  → Reply / Event
    agent_loop.py  (internal seam: ModelClient, ToolRegistry, Budget)
    tools.py       (lookup_order, request_refund, search_kb, create_ticket)
  retrieval/
    knowledge.py   KnowledgeSearch        search(query, limit) → SearchOutcome
    orders.py      OrderLookup            get(order_id) → Order | None
    policy.py      SearchPolicy           (weights, fusion, threshold as one value)
    postgres.py    adapters (pool injected)
    memory.py      adapters
  support/
    refund_policy.py  decide(order, reason) → RefundDecision   (pure)
    tickets.py        TicketSink                               (adapter seam)
  memory/
    conversations.py CustomerStore, ConversationStore (pool injected)
  platform/
    settings.py    Settings (pydantic-settings, cached, fail-fast)
    database.py    Database.pool()  (hides psycopg_pool)
    tracing.py     (keep; make per-request, not session-keyed)
    errors.py      AppError → safe client message + correlation id
  api/
    http.py        routes only: validate, call ChatService, map errors
```

Depth at each seam:

- `ChatService`: one method for a caller, hides the loop, tools, memory, tracing, budgets. Both
  the sync and streaming paths are one implementation with an event sink.
- `KnowledgeSearch`: returns a typed `SearchOutcome` (ranked passages, `degraded` reason,
  normalized relevance). Score scale becomes part of the interface contract; the escalation
  threshold moves inside the retrieval module where it is calibrated.
- `RefundPolicy`: pure, fully testable without a model, and the agent only explains the result.
- `Settings`: one validated object, constructed once, injected. No module reads `.env` on its own.
  Tests construct settings explicitly, so ambient secrets cannot change test behaviour.
- Stores take a `Database` (pool), not a URL or an open connection.

Delete from the public surface: `mode`, `SESSION_MEMORY`, `_default_customer_store`,
`_default_conv_store`, `_repo_for_mode`, `get_repository` service locator. Keep the
phase comparison as an eval/demo adapter, not as production parameters.

## Migration order (replace, don't layer)

1. `platform/settings.py` + hermetic test fixture. Prove the two hanging test files pass with a
   hostile `.env` present.
2. `platform/database.py` pool; make stores accept it; wire the Postgres stores behind a selector.
3. Split `repository.py` into `KnowledgeSearch` + `OrderLookup`; define `SearchOutcome`; make
   adapters conform. Keep eval harness green against the interface.
4. Extract `RefundPolicy`; have the tool call it.
5. Collapse the two agent loops into `ChatService`; delete `mode` from the production interface;
   add budget, iteration cap, timeouts, and safe errors at this seam.
6. Move HTTP concerns to `api/http.py`: validation, correlation ids, error mapping, CORS from
   settings, auth/rate-limit boundary.
7. Delete `data.py` duplication (load the markdown corpus), dead `_STOP_WORDS`, duplicated
   constants.

Each step is independently shippable and testable through the interface it creates.

## Open question

This review proposes the shape. Implementing all seven steps is a multi-session change, so the
next decision is scope: do we execute the migration on this branch, or start with steps 1–2
(hermetic config + pooling) as the production-grade foundation?
