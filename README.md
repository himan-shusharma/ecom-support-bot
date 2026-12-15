# SupportBot

SupportBot is an e-commerce support agent. It answers product questions from a knowledge base. It looks up orders. It guides refunds. It remembers customer context.

[Read the build notes](https://himanshu-sharma.medium.com/i-kept-adding-ai-to-my-support-bot-it-kept-breaking-in-new-ways-49b1ae4ff658)

[Related case study: Dinsko AI support agent](https://www.nocodeassistant.agency/blog/ai-support-agent-ecommerce/)

Stack: Python, FastAPI, Claude API, Voyage AI, Supabase, Postgres, pgvector, and Langfuse.

## Architecture

```mermaid
flowchart LR
    C[Customer] --> UI[Browser UI]
    UI --> API[FastAPI]
    API --> A[Agent loop]
    A --> L[Claude API]
    A --> R[Knowledge retrieval]
    R --> V[Voyage embeddings and rerank]
    R --> DB[(Supabase / Postgres + pgvector)]
    A --> O[Order and refund tools]
    O --> DB
    A --> M[Customer memory]
    M --> DB
    A -. optional traces .-> T[Langfuse]
    API --> E[Evaluation dashboard]
```

You do not need API keys to run the API. Without keys, the API uses deterministic routing. It also uses in-memory knowledge and order data.

## Repository guide

- [`plans/decisions/`](plans/decisions/) contains the architecture decisions.
- [`docs/changelog.md`](docs/changelog.md) contains the phase history.
- [`docs/benchmark.md`](docs/benchmark.md) contains benchmark results.
- [`docs/eval.md`](docs/eval.md) explains the metrics and test limits.
- [`plans/roadmap.md`](plans/roadmap.md) lists remaining work.
- [`plans/archive/`](plans/archive/) contains old plans.

## Request flow

Start the server. Open [`frontend/index.html`](frontend/index.html). Send this message:

> My order ORD-1002 arrived damaged, I want a refund.

The request shows:

- streamed response tokens.
- `lookup_order` and `request_refund` tool activity.
- the knowledge documents used for the answer.
- phase 1, 2, and 3 responses on the same query.

## Current features

| Feature | Status |
|---|---|
| Knowledge questions | Hybrid text and vector retrieval. Optional Voyage reranking |
| Order lookup | Supabase. In-memory fallback |
| Refund requests | Checks delivery status before the request |
| Chat UI | Streams tokens, tool activity, and sources over SSE |
| Customer memory | Stores orders and facts in Postgres. Facts expire after 90 days |
| Tests | Retrieval, agent, unsafe request, synthetic, end-to-end, API contract, and control checks |
| Results page | `GET /eval` and `POST /eval/memory`. Only when `SUPPORTBOT_EVAL_ENABLED=true` |
| CI | Checks saved retrieval and unsafe request baselines |
| Tracing | Optional Langfuse traces for live runs |

## Known limits

| Area | Current limit |
|---|---|
| Access | The API has a shared-secret key boundary, per-client rate limiting, and configurable CORS. It has no authentication, tenant isolation, or session ownership. A gateway owns identity |
| Agent loop | Tool rounds are capped. Provider calls have timeouts and retries. There is no per-conversation token or cost budget yet |
| Customer memory | Facts are sanitized, capped, and delimited as untrusted data. There is no review step before storage |
| Human handoff | Tickets go to an in-memory or JSONL sink (`SUPPORTBOT_TICKET_LOG`). No external support system is connected |
| Database | Connections are pooled. Schema migrations are still applied by hand |
| Knowledge sources | `backend/app/data.py` duplicates the markdown corpus in `backend/knowledge/` for the in-memory path |

## Quick start

```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --env-file .env
```

`--env-file` is optional. If you omit it, the process uses the ambient environment. It then falls back to in-memory data and deterministic routing.

Run tests:

```bash
python3 -m pytest backend/tests/ -v --tb=short
```

Tests that need `DATABASE_URL` or `VOYAGE_API_KEY` skip when those values are missing. Without `.env`, the bot uses in-memory data and deterministic routing.

## Optional: Supabase, Voyage AI, and Claude

Add these values to `.env`:

```text
SUPPORTBOT_DATA_BACKEND=postgres
DATABASE_URL=<supabase-postgres-url>
VOYAGE_API_KEY=<voyage-api-key>
ANTHROPIC_API_KEY=<anthropic-api-key>
```

Apply [`backend/sql/schema.sql`](backend/sql/schema.sql) in Supabase. Then apply these migrations:

- `migrate_5c_metadata.sql`
- `migrate_7_customer_memory.sql`
- `migrate_8_memory_wiring.sql`

Import the included Olist data and the knowledge documents:

```bash
python3 -m backend.app.cli import-orders --dataset-dir ./data-set --limit 10000
python3 -m backend.app.cli import-knowledge --knowledge-dir ./backend/knowledge
```

## Example requests

Ask a policy question:

```bash
curl -s -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"example","message":"Can I get my money back?"}' | jq
```

Request a refund:

```bash
curl -s -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"example","message":"My order ORD-1002 arrived damaged, I want a refund."}' | jq
```

Use customer memory:

```bash
curl -s -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"example","message":"What is my order status?","customer_email":"alice@example.com"}' | jq
```

## Tests and evals

The retrieval test has 15 documents and 62 questions. 52 of these questions have an expected answer. The tests compare retrieval methods. They also check for drops against the saved results. A smaller end-to-end set checks the final answer and the tool calls together.

```bash
# Test all retrieval methods
python -m backend.eval.run --all-modes --benchmark

# Use Claude to check whether the retrieved text is relevant
python -m backend.eval.run --all-modes --llm-judge --benchmark

# Test tool choice, refusals, unsafe requests, and full answers
python -m backend.eval.run --agent-eval
python -m backend.eval.run --adversarial-eval
python -m backend.eval.run --e2e-eval

# Create and run more test questions
python -m backend.eval.generate_queries --api-key $ANTHROPIC_API_KEY
python -m backend.eval.run --all-modes --query-set synthetic
python -m backend.eval.run --all-modes --query-set both
```

Each run saves JSON files in `backend/eval/results/`. The results page is at `GET /eval` when the API is running.

[`docs/benchmark.md`](docs/benchmark.md) has the result table, cost and latency charts, and run history. [`docs/eval.md`](docs/eval.md) explains the metrics.

The tests cover retrieval, tool choice, refusals, unsafe requests, and a small set of full conversations. They do not cover every order ID format. They do not cover every unknown order response. They do not cover every difference between the in-memory and Postgres paths.

Built by [Himanshu Sharma](https://nocodeassistant.agency).
