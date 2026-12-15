# Production hardening pass

Branch: `refactor/production-hardening`
Started: 2026-12-15

This record covers the hardening pass that followed the
[design review](../design-review.md). The rule was the same as every earlier phase: measure the
failure first, then fix it, then publish the difference.

## Measured before

| Symptom | Measurement |
|---|---|
| Test suite hangs with a developer `.env` present | Full run did not finish in 5 minutes; `test_phase_modes.py` and `test_retrieval_quality.py` blocked on live Postgres/Voyage calls |
| Test suite with the environment neutralized | `test_phase_modes.py`: 22 passed in 0.38s |
| Durable stores never selected | `grep` found `PostgresCustomerStore`/`PostgresConversationStore` constructed only in tests |
| Connection per query | Five `psycopg.connect()` sites in `repository.py`, one per store instance in each store |
| Unbounded agent loop | `while True` in both the sync and streaming paths |
| Incomparable retrieval scores | Keyword count, `ts_rank`, weighted hybrid, RRF points, and Voyage relevance all compared to `0.30` |

## Measured after

| Symptom | Measurement |
|---|---|
| Full suite, ambient `.env` present | 418 passed, 15 skipped, ~2.4s (was: hang) |
| Per-test blocking | Watchdog fails a single test after 60s instead of hanging the run |
| Durable stores | Selected from settings and injected into the API; both use the shared pool |
| Pool | Bounded, tested for reuse, exhaustion, discard-on-failure, and concurrency |
| Agent loop | Capped at `MAX_TOOL_ROUNDS`, with a hand-off reply |
| Retrieval | Every adapter returns `relevance` in `[0,1]`; native value kept as `score` |

## Decisions

### One integration branch, no long-lived worktrees

The migration is mostly sequential (config → storage → agent → API → retrieval), so parallel
worktrees would have created merge conflicts in `agent.py` and `main.py` for no gain. Sub-agents
were used for read-only audits and for one isolated cleanup (vector helpers). The branch is
`refactor/production-hardening`.

### Configuration is explicit, never ambient

`get_settings()` no longer reads `.env`; entrypoints call `load_env_file()`. This is what makes
tests hermetic and stops a deployment from silently using whatever `.env` sits in the working
directory. `Settings` validates its own fields and fails fast on contradictions.

### Errors have one shape

Unhandled HTTP errors return `{error: {code, message, request_id}}`, SSE errors return
`{code, message, request_id}`, and the real exception is logged with the same id. Tool failures
become structured tool results, so one bad model call cannot end the request.

### Blocking work stays off the event loop

`/api/chat` is a sync route, and the SSE generator is a sync generator. Starlette runs both in a
worker thread, so Anthropic and Postgres calls cannot freeze other requests.

### Trust boundaries are explicit

- Customer memory is untrusted text: sanitized, capped, delimited, and placed after the rules.
- An optional shared-secret API key (constant-time check) gates every route except the
  `/health` and `/ready` probes; a gateway owns real identity. Rate-limit keys honour
  `X-Forwarded-For` only from configured trusted proxies.
- CORS comes from configuration.
- A per-worker sliding-window limiter is a guard, not a global quota.

## Adversarial review

An independent reviewer was asked to falsify this work. It found, and this pass fixed:

- The frontend still read `sources[].score`, which no longer exists (it now reads
  `relevance`, with a fallback). A source-shape contract test was added.
- `get_conversation_store()` had no production caller, so history still vanished on restart.
  It is now injected into both chat routes, and fact extraction reads the store.
- Relevance calibration was tested only on the pure helpers. Adapter-level tests now drive each
  adapter, so deleting a calibration call fails.
- `_prepare_turn` ran outside the stream's `try`, so store failures escaped as raw exceptions.
- Test isolation was key-specific. `main` no longer loads `.env` at import; conftest clears every
  `SUPPORTBOT_*` key, verified by running the suite with a hostile `SUPPORTBOT_API_KEY` set.
- `/docs`, `/redoc`, and `/openapi.json` were ungated routes around the key boundary. They are
  disabled.
- Eval pages were open by default. `SUPPORTBOT_EVAL_ENABLED` now defaults to false.
- The limiter shared one bucket behind a gateway and its eviction was not LRU. It now honours
  `X-Forwarded-For` and evicts least-recently-used keys.
- The pool could exceed its cap while replacing a dead connection, and could release into a
  closed pool. Both are fixed and covered.
- A stored fact could close the `<customer_context>` delimiter. Angle brackets are stripped.
- Several fixes had no test that failed without them. Each now has a regression test, and each
  was checked by reverting the fix in a copy of the repo and confirming the test fails:
  delimiter escaping, X-Forwarded-For trust, limiter LRU, conversation-store injection,
  stream `sources`/request id, and pool replacement accounting.

## Deliberately not done

- Full authentication, tenant isolation, and session ownership. These belong to the layer in
  front of the service; the repo now has a boundary they can plug into.
- A real ticketing provider. `TicketSink` is the seam; `JsonlTicketSink` is durable and auditable,
  and a Zendesk/Intercom adapter is a drop-in.
- Regenerating the in-memory knowledge corpus from `backend/knowledge/*.md`. The duplication is
  documented and remains a known limit.
