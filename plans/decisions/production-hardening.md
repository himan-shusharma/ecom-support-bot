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
| Full suite, ambient `.env` present | 390 passed, 15 skipped, ~2s (was: hang) |
| Per-test blocking | Watchdog fails a single test after 60s instead of hanging the run |
| Durable stores | Selected from settings; both use the shared pool |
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
- An optional shared-secret API key gates every non-health route; a gateway owns real identity.
- CORS comes from configuration.
- A per-worker sliding-window limiter is a guard, not a global quota.

## Deliberately not done

- Full authentication, tenant isolation, and session ownership. These belong to the layer in
  front of the service; the repo now has a boundary they can plug into.
- A real ticketing provider. `TicketSink` is the seam; `JsonlTicketSink` is durable and auditable,
  and a Zendesk/Intercom adapter is a drop-in.
- Regenerating the in-memory knowledge corpus from `backend/knowledge/*.md`. The duplication is
  documented and remains a known limit.
