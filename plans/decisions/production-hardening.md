# Production hardening pass

Branch: `refactor/production-hardening`
Started: 2026-12-15

This record covers the hardening pass that followed the
[design review](../design-review.md). The rule was the same as in each earlier phase. Measure the
failure first. Fix it. Then publish the difference.

## Measured before

| Symptom | Measurement |
|---|---|
| The test suite hangs when a developer `.env` is present | The full run did not finish in 5 minutes. `test_phase_modes.py` and `test_retrieval_quality.py` blocked on live Postgres and Voyage calls |
| The test suite with a neutralized environment | `test_phase_modes.py`: 22 passed in 0.38s |
| Durable stores never selected | `grep` found `PostgresCustomerStore` and `PostgresConversationStore` constructed only in tests |
| One connection for each query | Five `psycopg.connect()` sites in `repository.py`. One connection for each store instance |
| Unbounded agent loop | `while True` in the sync path and in the streaming path |
| Retrieval scores that you cannot compare | Keyword count, `ts_rank`, weighted hybrid, RRF points, and Voyage relevance were all compared to `0.30` |

## Measured after

| Symptom | Measurement |
|---|---|
| Full suite with the ambient `.env` present | 419 passed, 15 skipped, ~2.8s (before: hang) |
| Blocking in one test | The watchdog fails one test after 60s. The run does not hang |
| Durable stores | Selected from settings and injected into the API. Both use the shared pool |
| Pool | Bounded. Tested for reuse, exhaustion, discard on failure, and concurrency |
| Agent loop | Capped at `MAX_TOOL_ROUNDS`, with a hand-off reply |
| Retrieval | Each adapter returns `relevance` in `[0,1]`. The native value stays in `score` |

## Decisions

### One integration branch, no long-lived worktrees

The migration is mostly sequential: config, storage, agent, API, retrieval. Parallel worktrees
would have made merge conflicts in `agent.py` and `main.py` for no gain. Sub-agents did read-only
audits and one isolated cleanup (the vector helpers). The branch is
`refactor/production-hardening`.

### Configuration is explicit, never ambient

`get_settings()` no longer reads `.env`. Entrypoints call `load_env_file()`. This change makes
the tests hermetic. It also stops a deployment from silently using the `.env` file that sits in
the working directory. `Settings` validates its own fields and stops at contradictions.

### Errors have one shape

Unhandled HTTP errors return `{error: {code, message, request_id}}`. SSE errors return
`{code, message, request_id}`. The server logs the real exception with the same id. Tool
failures become structured tool results, so one bad model call cannot end the request.

### Blocking work stays off the event loop

`/api/chat` is a sync route. The SSE generator is a sync generator. Starlette runs both in a
worker thread, so Anthropic and Postgres calls cannot freeze other requests.

### Trust boundaries are explicit

- Customer memory is untrusted text. The code sanitizes it, caps it, delimits it, and places it
  after the rules.
- An optional shared-secret API key with a constant-time check gates every route except the
  `/health` and `/ready` probes. A gateway owns real identity. Rate-limit keys use
  `X-Forwarded-For` only from configured trusted proxies.
- CORS comes from configuration.
- The per-worker sliding-window limiter is a guard. It is not a global quota.

## Adversarial review

An independent reviewer was asked to falsify this work. It found these problems. This pass fixed
them:

- The frontend read `sources[].score`, which no longer exists. It now reads `relevance`, with a
  fallback. A source-shape contract test was added.
- `get_conversation_store()` had no production caller, so history still vanished on restart. The
  API now injects it into both chat routes, and fact extraction reads the store.
- The tests checked relevance calibration only on the pure helpers. Adapter-level tests now drive
  each adapter, so a deleted calibration call fails.
- `_prepare_turn` ran outside the `try` of the stream, so store failures escaped as raw
  exceptions.
- Test isolation depended on specific keys. `main` no longer loads `.env` at import. The conftest
  clears each `SUPPORTBOT_*` key. This was verified with a hostile `SUPPORTBOT_API_KEY`.
- `/docs`, `/redoc`, and `/openapi.json` were ungated routes around the key boundary. They are
  disabled.
- The eval pages were open by default. `SUPPORTBOT_EVAL_ENABLED` now defaults to false.
- The limiter used one bucket behind a gateway, and its eviction was not LRU. It now uses
  `X-Forwarded-For` and evicts least-recently-used keys.
- The pool could exceed its cap while it replaced a dead connection. It could also release a
  connection into a closed pool. Both problems are fixed and covered.
- A stored fact could close the `<customer_context>` delimiter. Angle brackets are stripped.
- Several fixes had no test that failed without them. Each now has a regression test. Each test
  was checked by reverting the fix in a copy of the repository and confirming the failure:
  delimiter escaping, X-Forwarded-For trust, limiter LRU, conversation-store injection,
  stream `sources` and request id, and pool replacement accounting.

## Deliberately not done

- Full authentication, tenant isolation, and session ownership. These belong to the layer in
  front of the service. The repository now has a boundary that they can plug into.
- A real ticketing provider. `TicketSink` is the seam. `JsonlTicketSink` is durable and
  auditable. A Zendesk or Intercom adapter can use the same seam.
- Regeneration of the in-memory knowledge corpus from `backend/knowledge/*.md`. The duplication is
  documented and is a known limit.
