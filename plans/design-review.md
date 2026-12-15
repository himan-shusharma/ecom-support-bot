# Design review: where the depth is, and where it is not

Branch: `refactor/production-hardening`
Date: 2026-12-15

This review uses the deep-module vocabulary: **module**, **interface**, **implementation**,
**depth**, **seam**, **adapter**, **leverage**, **locality**. The question for each part of the
system is the same. How much behaviour does a caller, or a test, get for each unit of interface
that they must learn? Is the seam in a place that earns it?

## Verdict

The AI layer is deep and well evaluated. Retrieval, ranking, tracing, and the eval harness are the
strongest parts of the repository. The decision records show good engineering judgment.

The application shell around the AI layer is shallow in the worst way. The public interface
(`handle_message`) is small. The module below it was 748 lines. That module mixed tool schemas,
tool bodies, storage selection, conversation persistence, customer context assembly, two copies of
the model loop, SSE encoding, and a deterministic router. Most production controls were missing
or leaked to the caller: timeouts, budgets, error boundaries, auth, and pooling.

The redesign is not a rewrite of the AI work. Keep the deep cores. Cut the seams in the right
places. Delete the historical scaffolding that sits on the public interface.

## Current module map

| Module | Interface | Implementation | Depth verdict |
|---|---|---|---|
| `app/agent.py` | 4 public functions | ~750 lines, 8 responsibilities | **Shallow in the harmful sense.** One interface hides a tangle, not a concept |
| `app/repository.py` | `Repository`, 2 methods | 500 lines: SQL, fusion, rerank, fallback | **Deep but too wide.** Two unrelated capabilities behind one protocol |
| `app/tracing.py` | `begin_trace`, `observe`, `finish_trace` | 219 lines, 4 adapters, fail-open | **Deep.** The best-shaped module in the app |
| `app/config.py` | `get_settings()` | Hand-rolled `.env` parser, read on each call | **Shallow.** No validation, no cache, ambient state |
| `app/customer_store.py` | `CustomerStore`, 8 methods | In-memory and Postgres adapters | **Reasonably deep.** Wide interface. Never wired into the app |
| `app/conversation_store.py` | `ConversationStore`, 2 methods | In-memory and Postgres adapters | **Deep.** Never wired into the app |
| `app/data_loader.py` | Loaders, chunkers, embedders | 512 lines | **Deep utility.** Mixes ingestion, chunking policy, dedup, and a vendor SDK |
| `app/main.py` | 7 HTTP routes | Thin, but reaches into `agent` globals | **Shallow.** No validation, no error boundary, no auth |
| `app/eval_dashboard.py` | `render_dashboard()` | 304 lines of HTML | **Deep enough** for its job. One unescaped field path |
| `app/data.py` | Constants | Hardcoded KB and orders | **Duplicate source of truth** with `backend/knowledge/*.md` |

## The findings that matter

### 1. The `agent.py` god module had two implementations of one interface

`handle_message` (sync) and `handle_message_stream` (async) each did this work again: history
load, customer context, model loop, tool execution, order linkage, trace observation,
persistence, and source extraction. The streaming copy was about 170 lines. It differed only in
how it emitted tokens.

A fix to tool semantics had to be made twice. In time, it would be made once.

The interface was also not honest. `mode: str` selected one of four historical "phases". The
caller could not know what a mode guaranteed. Nothing validated the mode. A display concern was
on the production interface.

### 2. `mode` was a hypothetical seam presented as a real one

Only one adapter was deployed at a time. `_repo_for_mode` built a new `InMemoryRepository` or
`PostgresRepository` on each request. So the seam cost a connection per message and gave back a
comparison page.

Two adapters (memory and Postgres) do justify a seam for storage. Four mode strings threaded
through the API do not.

### 3. The same seam returned values that you cannot compare

`Repository.search_knowledge` promised a `score`. Each adapter meant something different:

- `InMemoryRepository` returned a raw keyword-match count (1, 2, 3...).
- `PostgresRepository` returned `0.3 * ts_rank + 0.7 * cosine`, in `[0, 1]`.
- In RRF mode it returned reciprocal-rank-fusion points, a third scale.
- Reranking replaced the score with a Voyage relevance value, a fourth scale.

`agent.py` then compared that number against one constant, `HYBRID_CONFIDENCE_THRESHOLD = 0.30`.
The interface was under-specified. No caller could treat the adapters in the same way. The
escalation policy was calibrated against whichever adapter was active.

### 4. The adapters disagreed on conversation semantics

`ConversationStore` stores `{role, content: str}`. The live agent appended Anthropic content
blocks (including `tool_use` and `tool_result`) to `SESSION_MEMORY`. `PostgresConversationStore`
dropped them. A change of adapter silently changed what the model could remember.

The process also had two independent histories, `SESSION_MEMORY` and `_FALLBACK_MEMORY`, with
different semantics.

### 5. The Postgres stores existed, but nothing selected them

`PostgresCustomerStore` and `PostgresConversationStore` were constructed only in tests.
`main.py` and `agent.py` used the in-memory singletons without a condition. This is an adapter
with no selector. In a real deployment, memory and history were lost on restart. The README
implied Postgres-backed memory.

### 6. An ambient `.env` broke test isolation (reproduced)

`get_settings()` read `.env` from the current directory on each call. Several tests enabled live
integration paths when `VOYAGE_API_KEY` or `DATABASE_URL` was present in that file. With the
developer `.env` in place:

- `backend/tests/test_phase_modes.py` hung (Postgres connection attempt).
- `backend/tests/test_retrieval_quality.py` hung (live Voyage call).
- The full suite did not finish in 5 minutes.

With `SUPPORTBOT_DATA_BACKEND=memory DATABASE_URL=`, `test_phase_modes.py` passed (22 tests,
0.38s). A test suite that depends on the machine's secrets is not a regression gate.

### 7. The tests crossed the interface instead of using it

The tests patched `backend.app.agent.get_repository` and read `SESSION_MEMORY`. That is the
classic sign that a module has the wrong shape. The test wants to replace a dependency that the
module creates internally. It cannot, because the module does not accept it.

### 8. Production controls were absent at the seam where they belong

- The model loop was `while True`. There was no iteration cap, token budget, cost budget, or
  wall clock.
- The Anthropic and Voyage clients had no timeout, retry policy, or circuit breaker.
- Each Postgres call opened and closed a new connection. There was no pool.
- The streaming path sent `str(exc)` to the client.
- Nothing validated or bounded the request fields.
- CORS was `*`. There was no authentication and no rate limit.
- The health endpoint checked nothing about its dependencies.

These are not style issues. They separate a demo from a service.

### 9. Policy lived in an `if` statement inside a tool

`request_refund` decided eligibility inline. The model chose to call it. The `if` decided
delivery and reason. The reply was the tool message. You could not test the business rule without
the agent. You could not change the rule without changing the agent. The roadmap already named
this: "policy as code".

### 10. Duplicate sources of truth and dead weight

- `backend/app/data.py` hardcoded the same 15 documents that `backend/knowledge/*.md` holds.
- The stop-word list appeared inline in `repository.py`. The copy in `agent.py` was dead.
- `_CONFIDENCE_THRESHOLD = 0.7` was defined in `customer_store.py` and again in
  `fact_extractor.py`.
- `.env` parsing existed in both `config.py` and `cli.py`.

## Target design

Keep the deep cores. Reshape the shell. Each module below has one interface, with a real
implementation behind it:

```
app/
  chat/            ChatService            respond() / stream()  -> Reply / Event
    agent_loop.py  (internal seam: ModelClient, ToolRegistry, Budget)
    tools.py       (lookup_order, request_refund, search_kb, create_ticket)
  retrieval/
    knowledge.py   KnowledgeSearch        search(query, limit) -> SearchOutcome
    orders.py      OrderLookup            get(order_id) -> Order | None
    policy.py      SearchPolicy           (weights, fusion, threshold as one value)
    postgres.py    adapters (pool injected)
    memory.py      adapters
  support/
    refund_policy.py  decide(order, reason) -> RefundDecision   (pure)
    tickets.py        TicketSink                               (adapter seam)
  memory/
    conversations.py CustomerStore, ConversationStore (pool injected)
  platform/
    settings.py    Settings (validated, cached, injected)
    database.py    Database.pool()  (hides the connection pool)
    tracing.py     (keep, but make it per-request, not session-keyed)
    errors.py      AppError -> safe client message + correlation id
  api/
    http.py        routes only: validate, call ChatService, map errors
```

Depth at each seam:

- `ChatService`: one method for a caller. It hides the loop, tools, memory, tracing, and budgets.
  The sync and streaming paths are one implementation with an event sink.
- `KnowledgeSearch`: returns a typed `SearchOutcome` with ranked passages, a `degraded` reason,
  and normalized relevance. The score scale is part of the interface contract. The escalation
  threshold moves inside the retrieval module, where it is calibrated.
- `RefundPolicy`: pure. Fully testable without a model. The agent only explains the result.
- `Settings`: one validated object, constructed once, injected. No module reads `.env` alone.
  Tests construct settings explicitly, so ambient secrets cannot change test behaviour.
- The stores take a `Database` (pool), not a URL and not an open connection.

Items removed from the public surface: `mode`, `SESSION_MEMORY`, `_default_customer_store`,
`_default_conv_store`, `_repo_for_mode`, and the `get_repository` service locator. The phase
comparison stays as an eval or demo adapter, not as a production parameter.

## Migration order (replace, do not layer)

1. `platform/settings.py` and a hermetic test fixture. Prove that the two hanging test files pass
   with a hostile `.env` present.
2. `platform/database.py` pool. Make the stores accept it. Wire the Postgres stores behind a
   selector.
3. Split `repository.py` into `KnowledgeSearch` and `OrderLookup`. Define `SearchOutcome`. Make
   the adapters conform. Keep the eval harness green against the interface.
4. Extract `RefundPolicy`. Make the tool call it.
5. Collapse the two agent loops into `ChatService`. Delete `mode` from the production interface.
   Add a budget, an iteration cap, timeouts, and safe errors at this seam.
6. Move HTTP concerns to `api/http.py`: validation, correlation ids, error mapping, CORS from
   settings, and an auth or rate-limit boundary.
7. Delete the `data.py` duplication. Load the markdown corpus. Remove the dead `_STOP_WORDS` and
   the duplicated constants.

Each step is independently shippable. Each step is testable through the interface that it
creates.

## Result

The migration ran on the branch above. The measured outcome, the decisions, and the items left
out are in [decisions/production-hardening.md](decisions/production-hardening.md).
