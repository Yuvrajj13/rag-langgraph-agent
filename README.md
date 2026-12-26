# Calldesk RAG + Agent: an LLMOps portfolio project

A production-style question-answering API and tool-using agent for **Calldesk**, an AI phone receptionist
for home-service businesses, built from scratch to learn LLM engineering end to end: RAG, embeddings,
vector search with pgvector, evaluation, observability, LangChain, LangGraph, MCP, Docker and CI.

> **Disclaimer:** this is a **learning project** built collaboratively, and it is **not affiliated with Calldesk**
> or **the Calldesk product**: it is not built, run or endorsed by Calldesk, LLC, and it uses **no internal
> code, data or systems**. The knowledge base in `rag/data/` is a short summary of information that was
> publicly available on calldesk.app in October 2026, and may be out of date. No real bookings, messages or
> payments are ever made: all "write" tools are simulated.

## Architecture

```mermaid
flowchart TD
    C1[Website / phone app] --> ASK["FastAPI /ask<br/>RAG"]
    C2[Customer chat] --> AGENT["FastAPI /agent<br/>LangGraph agent"]
    C3[Claude Desktop] --> MCP["MCP server<br/>read-only tools, stdio"]
    ASK --> RAG[Retrieve chunks, then answer with citations]
    AGENT --> TOOLS["Tools: search_docs, get_plan, calculate_bill"]
    MCP --> TOOLS
    TOOLS --> BILL[Billing rules in plain, tested code]
    RAG --> PG[("Postgres + pgvector<br/>chunks, conversation checkpoints")]
    TOOLS --> PG
    RAG --> GEM["Gemini: gemini-embedding-001 + gemini-3.5-flash-lite"]
    TOOLS --> GEM
    ASK -.-> OBS["JSON logs + LangSmith traces<br/>tokens, cost, latency"]
    AGENT -.-> OBS
```

**One question through `/ask`:** API key and input checked → question embedded (`gemini-embedding-001`, 1,536 dims) → 4 nearest chunks from
pgvector (HNSW, cosine) → chunks below `MIN_SCORE=0.3` are dropped (when all chunks are dropped, off-topic
questions are refused **without calling the LLM**; see the Gemini threshold note below) → Gemini (`gemini-3.5-flash-lite` via OpenAI-compatible Chat Completions) answers only from the chunks, with citations → one JSON log line with tokens,
cost, latency and the chunks used.

**`/agent`:** a LangGraph `model ⇄ tools` loop. The model chooses tools; **pricing is done by code**
(`calculate_bill`), never by the model. A small `GeminiChatOpenAI` subclass preserves Gemini's
`extra_content.google.thought_signature` across tool-call turns. Conversations are stored as Postgres
checkpoints per `thread_id` (UUIDs scoped to the API key), so memory survives restarts and works across
several containers.

## Results (Gemini)

**Evaluation**: 32 hand-written questions (25 answerable, 7 that must be refused, including a prompt
injection), run locally against Docker Postgres + pgvector using `gemini-3.5-flash-lite` and
`gemini-embedding-001` (1,536 dimensions, `MIN_SCORE=0.3`), paced at ~12.5 req/min to stay within Gemini
Free Tier's 15 RPM limit:

| Metric | Result |
|---|---|
| Retrieval hit rate (25 answerable) | **100%** |
| Answer accuracy (25 answerable) | **100%** |
| Refusal accuracy (7 refusals) | **100%** |
| Total paced run time | 206.5 s (includes 4.8 s delay between questions) |

**Measured latency and tokens** (same 32-question run):
- Total latency: p50 **1,470 ms**, p95 **3,490 ms**
- Retrieval latency: p50 **472 ms**, p95 **691 ms**
- LLM latency: p50 **999 ms**, p95 **3,052 ms**
- Average tokens per request: **425.8 in / 34.2 out** (Gemini's OpenAI-compatible embeddings endpoint omits
  `usage`, so `embed_tokens` and `cost_usd` log as `null`)

**Threshold note (`MIN_SCORE=0.3`):** `MIN_SCORE=0.3` was tuned for OpenAI embeddings. With
`gemini-embedding-001`, all **7/7** refusal questions scored above `0.3` (`0.385–0.767`), so Gemini was
still called for every refusal (purely off-topic questions scored `0.385` and `0.460`, while answerable
questions scored `0.573–0.853`).

100% means this eval set is saturated, not that the system is perfect (see limitations).

**Smoke checks against the Docker stack:**
- `GET /health` → `200 {"status": "ok"}` (148 ms)
- `POST /ask` (answerable) → `200` with `[pricing.txt #5]` citation (4,112 ms)
- `POST /ask` (off-topic) → `200 "I don't know based on the Calldesk docs."` (1,937 ms)
- `POST /agent` (billing, Growth + 900 extra minutes) → `200` calling `calculate_bill`, answered `$1,199` (5,368 ms)
- `POST /agent` (follow-up on same `thread_id`, Scale with 0 extra) → `200` calling `calculate_bill`, answered `$1,299` (8,246 ms)

## Things learned by measuring

- **OpenAI-compatibility has sharp edges.** Gemini's OpenAI-compatible endpoint returns `usage: None` for
  embeddings and requires `extra_content.google.thought_signature` to be echoed back on tool calls—which
  `langchain-openai` 1.7.0 strips by default (fixed with `GeminiChatOpenAI` in `rag/agent_service.py`).
- **Thresholds don't transfer across embedding models.** With `gemini-embedding-001`, `MIN_SCORE=0.3`
  (originally set for OpenAI embeddings) let all 7/7 refusal questions through to the LLM.
- **Framework churn is real.** Versions are pinned and the core RAG uses the plain OpenAI SDK pointed at
  Gemini's OpenAI-compatible endpoint.

## Run it

Requires Docker and a Gemini API key.

```bash
cp .env.example .env            # then fill in OPENAI_API_KEY (your Gemini key) and APP_API_KEY
docker compose up -d --build    # Postgres + pgvector, and the API on :8000
docker compose run --rm app python rag/ingest.py
```

```bash
curl -s -X POST localhost:8000/ask -H "X-API-Key: $APP_API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "How much do extra minutes cost?"}'

curl -s -X POST localhost:8000/agent -H "X-API-Key: $APP_API_KEY" -H "Content-Type: application/json" \
  -d '{"message": "What would 900 extra minutes on Growth cost per month?"}'
```

Interactive API docs: http://localhost:8000/docs

**Tests and eval:** `uv run pytest` (51 offline tests: fake keys, no network) and
`uv run rag/eval.py --min-accuracy=95` (32-question eval; note Gemini Free Tier limits `gemini-3.5-flash-lite`
to 15 requests/minute, so unpaced runs hit HTTP 429).
CI runs the tests on every push and pull request, and the eval gate only on manual runs.

## AWS Infrastructure (Terraform, `infra/`)

```mermaid
flowchart LR
    U[Client] -->|HTTPS| CF[CloudFront]
    CF -->|"HTTP + secret header"| ALB[Application Load Balancer]
    ALB --> ECS["ECS Fargate (ARM64)<br/>calldesk-api container"]
    ECS --> RDS[("RDS PostgreSQL 17 + pgvector<br/>private subnets")]
    ECS --> GEM[Gemini API]
    SM[Secrets Manager] -.->|injected at start| ECS
    ECS -.->|JSON logs| CW[CloudWatch Logs + alarms]
    CW -.-> SNS[SNS email]
```

- **38 resource blocks** (39 instances with default variables; up to 41 with `desired_count > 0` and `alarm_email` set), region `us-west-1`: VPC (public + private subnets, **no NAT gateway**), RDS (private,
  encrypted), ECR (immutable tags, scan on push), ECS Fargate ARM64 (0.5 vCPU / 1 GB), ALB, CloudFront (HTTPS),
  3 Secrets Manager secrets, CloudWatch logs (7 days) and 3 alarms (5xx errors, p95 latency, no healthy host).
- **Layered security:** the ALB only accepts CloudFront's IP ranges **and** a secret header; the app only accepts
  the ALB; the database only accepts the app. Secrets are injected at start-up; the LLM API key is put into
  Secrets Manager by hand, so it never appears in code or Terraform state.
- **Rate limiting:** 30 requests per minute per API key (429 + `Retry-After`).
- **Deployment status:** Terraform configuration is included and configured with Gemini environment variables,
  but the Gemini version has not been deployed to AWS.

Deploy it yourself: see the comments in `infra/` and `infra/terraform.tfvars.example`; the outputs print the
commands for setting the API key secret (output named `set_openai_key_command`), running ingest as a one-off ECS task, and fetching the API key.

## Project layout

| Path | What it is |
|---|---|
| `rag/api.py` | FastAPI: `/ask`, `/agent`, `/health`, API-key auth, validation, startup warm-up |
| `rag/ask.py`, `search.py`, `ingest.py`, `db.py` | The hand-written RAG pipeline (OpenAI SDK pointed at Gemini + psycopg + pgvector) |
| `rag/agent_service.py` | The production LangGraph agent with Postgres-checkpointed memory |
| `rag/billing.py` | Calldesk pricing rules as tested code |
| `rag/eval.py`, `eval_questions.json` | The eval suite and CI gate |
| `rag/mcp_server.py` | The MCP server (read-only tools, a resource and a prompt) for Claude Desktop |
| `rag/lc_*.py`, `graph_*.py`, `agent_scratch.py`, `judge.py`, `compare_models.py` | Learning lessons: LangChain, LangGraph (memory, human approval, multi-agent), agents from scratch, LLM-judge measurement, model comparison (several still use `responses.create` or `gpt-*` models, not updated for Gemini) |
| `tests/` | Unit and API tests (LLM/embeddings API and the database are mocked) |

## Limitations and next steps

- **Relevance threshold needs re-tuning for Gemini:** `MIN_SCORE=0.3` was tuned for OpenAI embeddings; with
  `gemini-embedding-001`, all 7/7 refusal questions score above `0.3` and still invoke the LLM.
- **Embedding token usage unavailable:** Gemini's OpenAI-compatible embeddings endpoint omits `usage`, so
  `/ask` logs `embed_tokens` and `cost_usd` as `null`.
- **The eval set is small and saturated:** it needs more, harder questions, a held-out set, and LLM-as-judge
  scoring instead of substring matching.
- **Rate limiting is in-process**, so with several containers each counts separately; a shared store
  (ElastiCache/Redis) would make it exact.
- **No custom domain:** CloudFront terminates HTTPS, but CloudFront → ALB is plain HTTP (protected by the
  prefix list and secret header). A domain + ACM certificate on the ALB would encrypt that hop too.
- **Single-AZ database and one container:** cheap, but not highly available. Production would use RDS Multi-AZ
  and 2+ tasks across zones (the rate limiter would then need the shared store above).
- **Deploys are manual** (`terraform apply` + `docker push`). Next: GitHub Actions with AWS OIDC.
- **The knowledge base is a manual snapshot**, not synced from the source.
- **Write tools** (book job, SMS, refund) are only demonstrated locally behind human approval
  (`rag/graph_approval.py`); they are not exposed by the API.
- **MCP runs locally over stdio.** A remote MCP endpoint would need OAuth and rate limits first.
- **Privacy:** production use would need retention and deletion policies for logs, conversation
  checkpoints and customer memories.
 - `/agent` can still answer general questions unrelated to Calldesk; unlike `/ask`, it does not refuse them yet.
