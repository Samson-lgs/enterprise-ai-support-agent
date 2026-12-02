# Enterprise AI Support Agent

An installable Python library for building an enterprise AI support agent with Retrieval-Augmented Generation (RAG).

The public `rag_core` package provides a stable integration surface for downstream
services. The existing `enterprise_ai_support_agent` package remains available for
backwards compatibility.

## Enterprise Architecture

The Streamlit client talks only to the Agent API. The agent routes questions to
the knowledge or escalation specialist; the knowledge path retrieves cited
passages from the independent RAG API, while the orchestration service manages
model calls, sessions, caching, feedback, and escalation records.

```mermaid
flowchart LR
    User["Support user"] --> UI["Streamlit UI"]
    UI --> AgentAPI["Agent API · FastAPI + Google ADK"]
    AgentAPI --> Router["Support router"]
    Router --> Knowledge["Knowledge specialist"]
    Router --> Escalation["Escalation specialist"]
    Knowledge --> RAGAPI["RAG API · FastAPI"]
    RAGAPI --> Embeddings["Sentence Transformers"]
    Embeddings --> Chroma[("ChromaDB vector store")]
    Chroma --> RAGAPI
    RAGAPI --> Knowledge
    AgentAPI --> Model["Gemini or local Ollama"]
    AgentAPI --> Cache[("Redis response cache; in-memory fallback")]
    AgentAPI --> Sessions[("SQLite ADK sessions")]
    AgentAPI --> Feedback[("JSONL feedback log")]
    Escalation --> Tickets[("Local JSONL ticket log")]
    Escalation -. optional webhook .-> Slack["Slack Incoming Webhook"]
```

### Evaluation Snapshot

| Metric | Result | Scope |
| --- | ---: | --- |
| Context Recall@3 | 100% (14/14 relevant chunks retrieved) | 14 manually labeled questions against an 8-chunk sample index |
| p95 retrieval latency | 25.12 ms | Local CPU smoke benchmark; includes query embedding and ChromaDB search |
| LLM response cache hit rate | Not measured | Hit/miss telemetry and representative request traffic are not available |
| End-to-end chat p95 latency | Not measured | The retrieval benchmark excludes agent orchestration and model-provider latency |

The retrieval results are a small local smoke benchmark, not production-quality
estimates. See [Retrieval Evaluation](#day-6-7-retrieval-evaluation) for how to
run it and its measurement date.

### Business Impact and Pilot Goals

The system is designed to answer routine support questions with source
citations, decline to answer when the knowledge base is insufficient, and
support human escalation. The repository has no production ticketing
integration, measured ticket-deflection results, or validated service-level
outcomes; escalation records are local, with optional Slack notification.

Suggested pilot goals, **not achieved results or production SLAs**:

- Reduce eligible repeat Tier-1 FAQ tickets by 20%.
- Answer or route at least 95% of eligible requests within 60 seconds.

Validate these targets against a ticket-volume baseline and end-to-end
observability before treating them as commitments.

## Setup

Create and activate the virtual environment, then install the package in editable mode:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Copy `.env.example` to `.env` to configure the default LLM provider and models. Keep
real API keys only in the local `.env` file; it is ignored by Git.

Week 2 and Week 3 services can import the reusable components directly:

```python
from rag_core import chunk_documents, get_rag_prompt, query_vectorstore
from rag_core.llm_router import build_chat_client
from rag_core.vector_store import build_vector_store
```

## Development Workflow

- Active development happens on the `dev` branch.
- Verify the public `rag_core` import and retained legacy package:

```powershell
python -c "import rag_core; print(rag_core.__version__)"
python -c "import enterprise_ai_support_agent; print(enterprise_ai_support_agent.__version__)"
```

## Day 2: Document Loading, Tokenization, and Chunking

Load the sample enterprise documents (`data/sample_docs/`) with LangChain's `PyPDFLoader` and `TextLoader`, inspect `tiktoken` (`cl100k_base`) tokenization, and split into 500-token chunks with 50-token overlap using `RecursiveCharacterTextSplitter.from_tiktoken_encoder`:

```powershell
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.cli
```

## Day 3: Local Embeddings & ChromaDB Indexing

Embed document chunks locally using `sentence-transformers/all-MiniLM-L6-v2` (\$0 API cost) and persist them in ChromaDB (`data/chroma_db/`) with `source_filename`, `section`, and `chunk_id` metadata for filtered retrieval:

```powershell
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.index_cli --reset
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.index_cli --skip-index --filter-file it_support_handbook.pdf --query "How do I reset Okta MFA?"
```

Run tests and linter:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check src tests
```

## Day 4-5: Grounded Prompts and LLM Routing

Answers use the versioned `support-grounded-v1` prompt. The prompt requires source
citations and returns "I don't know." when retrieved context is insufficient.

Use the local Ollama fallback (default):

```powershell
ollama pull llama3.2
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.answer_cli "How do I reset Okta MFA?"
```

Use OpenAI instead with an environment variable:

```powershell
$env:OPENAI_API_KEY = "your-key"
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.answer_cli --provider openai "How do I reset Okta MFA?"
```

## Day 6-7: Retrieval Evaluation

Run the sample retrieval evaluation against the persisted ChromaDB collection:

```powershell
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.eval_cli --k 3
```

The evaluation uses manually labeled relevant chunk IDs, reports micro Context
Recall@k and nearest-rank p95 retrieval latency, and warms up the embedding/search
path before timing. Latency includes query embedding and ChromaDB search.

The evaluation ran on 2026-12-01 against the 8-chunk sample index (support
handbook PDF and product FAQ), using `sentence-transformers/all-MiniLM-L6-v2`
on CPU and 14 manually labeled questions. The results and their limitations
are summarized in the [evaluation snapshot](#evaluation-snapshot); latency
depends on hardware and should be re-measured on the target deployment.

## Week 2 Day 1: Google ADK Agent Scaffold

Google ADK 2.x requires Python 3.11+. Keep the existing Python 3.10 environment for
the RAG package and create a separate environment for the ADK agent:

```powershell
py -3.11 -m venv .venv-adk
.\.venv-adk\Scripts\Activate.ps1
pip install -e ".[dev,adk]"
Copy-Item .env.example .env
```

Set `GOOGLE_API_KEY` in `.env` before sending requests to the Gemini model. To open
the ADK development UI and load the support-agent package from the repository root:

```powershell
.\.venv-adk\Scripts\adk.exe web agents/
```

For a local Ollama-backed session (no Google API key required), install the
optional LiteLLM adapter and set these variables in the current PowerShell session:

```powershell
pip install -e ".[dev,adk,adk-local]"
$env:GOOGLE_ADK_MODEL = "ollama_chat/llama3.2:latest"
$env:OLLAMA_API_BASE = "http://localhost:11434"
.\.venv-adk\Scripts\adk.exe web agents/
```

The `agents/support_agent/` package contains:

- `__init__.py`, which exports the ADK agent module for app discovery.
- `agent.py`, which defines the root router and its `knowledge_agent` and
  `escalation_agent` specialists.
- `tools.py`, which exposes the ChromaDB-backed `search_knowledge_base` tool and
  the local `create_support_ticket` logger.
- `guardrails.py`, which defines grounding instructions and deterministic
  `before_model_callback` / `before_tool_callback` handlers.

The knowledge specialist uses `rag_core` to retrieve grounded passages, cite
source filenames, and give a no-answer response when context is missing. The
escalation specialist's `create_support_ticket` tool records explicitly requested
escalations in the local JSONL file configured by `SUPPORT_TICKET_LOG` (default
`data/support_tickets.jsonl`). This is a local log, not an external ticketing
integration; the generated file is ignored by Git.

Deterministic ADK lifecycle callbacks in `guardrails.py` redact email addresses
and phone numbers before model/tool calls and short-circuit detected
instruction-override attempts. These pattern-based guardrails cover common
jailbreak phrases; they are not a substitute for application-level access control
or a comprehensive prompt-injection detector.

### Week 2 Validation

Run the unit tests and linter in the Python 3.11 ADK environment:

```powershell
.\.venv-adk\Scripts\python.exe -m pytest -q
.\.venv-adk\Scripts\ruff.exe check src agents tests
```

To exercise routing in the browser, start `adk web agents/` using either the
configured Gemini model or the local Ollama setup above, then open the URL printed
by ADK. Start a new session and ask, for example, "Which identity providers does
NovaCloud support?". In the Events or Traces panel, inspect the handoff from
`support_agent` to `knowledge_agent` and the `search_knowledge_base` tool call,
including its retrieved `source_filename`. The answer should be grounded in the
retrieved passage and cite its source.

The automated guardrail tests cover PII redaction and recognized prompt-injection
blocking for both model requests and tool arguments. For a manual escalation test,
ask to escalate an unresolved issue and verify that the tool reports a locally
logged ticket; it does not submit to an external ticketing system.

See [docs/framework_comparison.md](docs/framework_comparison.md) for a concise
mapping of the same workflow to CrewAI and AutoGen.

## Week 3 Day 1: Microservices Scaffold

The Week 3 scaffold separates retrieval, agent orchestration, and the UI:

| Component | Location | Development port | Responsibility |
| --- | --- | ---: | --- |
| RAG API | `services/rag_service/` | 8001 | Owns knowledge retrieval and ChromaDB access |
| Agent API | `services/agent_service/` | 8002 | Owns support-agent orchestration |
| Streamlit UI | `ui/app.py` | 8501 | Provides support chat, source citations, escalation IDs, and feedback |

The RAG API loads the Hugging Face embedding model and persistent ChromaDB
collection once through FastAPI's lifespan handler. It exposes `GET /health`,
`POST /ingest`, and `POST /retrieve`. The Agent API exposes `GET /health` and
`POST /chat` plus `POST /feedback`, runs the ADK root agent with persistent
sessions, and uses the RAG API over HTTP for knowledge search. Install the
optional service dependencies in the Python 3.11 environment:

```powershell
pip install -e ".[dev,adk,services,ui]"
```

Run each command in its own PowerShell window from the repository root:

```powershell
.\.venv-adk\Scripts\python.exe -m uvicorn services.rag_service.main:app --host 127.0.0.1 --port 8001 --reload
```

```powershell
.\.venv-adk\Scripts\python.exe -m uvicorn services.agent_service.main:app --host 127.0.0.1 --port 8002 --reload
```

```powershell
.\.venv-adk\Scripts\streamlit.exe run ui/app.py --server.port 8501
```

Open `http://127.0.0.1:8501` to chat with the support agent. The UI uses
`AGENT_SERVICE_URL`, which defaults to `http://127.0.0.1:8002`, and its sidebar
can check both APIs using `RAG_SERVICE_URL` and `AGENT_SERVICE_URL`. Check each
API directly at `http://127.0.0.1:8001/health` and
`http://127.0.0.1:8002/health`; FastAPI's interactive API docs are available at
each service's `/docs` path.

### Deploy the UI to Streamlit Community Cloud

The UI dependencies are pinned in [`ui/requirements.txt`](ui/requirements.txt).
In Community Cloud, create an app from this public repository, choose the
`feat/week4-dockerfiles` branch, and set the main file to `ui/app.py`. The
frontend can render on its own, but chat and service checks require separately
hosted Agent and RAG APIs. Add their reachable HTTPS URLs in the app's Secrets:

Current public frontend preview: [Orbit on Streamlit Community
Cloud](https://enterprise-ai-support-agent-hbhzker88sr4tfqeyxnyvn.streamlit.app/).
This deployment does not include the Agent or RAG backend, so chat is not
connected yet.

```toml
AGENT_SERVICE_URL = "https://<agent-api-host>"
RAG_SERVICE_URL = "https://<rag-api-host>"
```

No cloud backend is currently deployed, so the Community Cloud frontend alone
will not provide working chat. Do not expose the current APIs publicly until
authentication and durable production storage are configured. Never commit
actual credentials or webhook secrets.

Assistant replies include citations from retrieved passages and any generated
escalation ticket IDs. Thumbs-up/down feedback is posted to `POST /feedback` with
the chat session and response turn IDs. The Agent API appends ratings to
`SUPPORT_FEEDBACK_LOG` (default `data/support_feedback.jsonl`); the generated
file is ignored by Git.

Both APIs return an `X-Process-Time` response header with the request duration.
The Agent API limits its outbound RAG and Slack HTTP requests to five seconds;
timeouts are returned as JSON `504` responses and other upstream HTTP failures as
JSON `502` responses when they propagate to the API. Slack notification failures
are reported in the ticket result without taking down the service.

`POST /ingest` accepts a JSON `documents` array with `source_filename`, `content`,
and optional `section` fields. It chunks the submitted text with the shared
`rag_core` tokenizer and stores chunks with source metadata. `chunk_size` and
`chunk_overlap` are optional request fields. `POST /retrieve` accepts a `query`,
optional `k` (1-20), and optional `source_filename`, `section`, or `doc_type`
filters; its results include each passage, citation metadata, and ChromaDB score.
Both request schemas reject unknown fields and enforce types, lengths, and
numeric bounds.

Example requests from PowerShell:

```powershell
$body = @{
    documents = @(@{
        source_filename = "vpn_policy.md"
        section = "Remote Access"
        content = "Employees connect to the company VPN using the managed client."
    })
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8001/ingest" -ContentType "application/json" -Body $body

$query = @{ query = "How do employees connect to the VPN?"; k = 3 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8001/retrieve" -ContentType "application/json" -Body $query
```

### Week 3 Day 3-4: Agent Orchestrator and Slack Webhook

The Agent API wraps the Week 2 ADK agent tree. Its knowledge tool calls the RAG
API at `RAG_SERVICE_URL` using a shared `httpx.AsyncClient`; the default URL is
`http://127.0.0.1:8001`. Chat sessions persist in the SQLite database configured
by `ADK_SESSION_DB_URL` by default. Set `GOOGLE_API_KEY` for Gemini or use the
existing Ollama model configuration.

To notify Slack for escalations, create an Incoming Webhook in your Slack
workspace and put its URL in the ignored local `.env` file:

```dotenv
SLACK_INCOMING_WEBHOOK_URL=https://hooks.slack.com/services/your/workspace/webhook
```

The Agent API always logs explicitly requested tickets locally. When the Slack
URL is configured, it also posts the ticket ID, title, and priority; the ticket
description is not sent. The tool reports `webhook_status` as `delivered`,
`failed`, or `not_configured`, and the agent must not claim Slack was notified
unless delivery succeeded. No real webhook is sent by tests.

Start the Agent API using the Week 3 command above, then submit a chat request:

```powershell
$chat = @{ message = "Which identity providers does NovaCloud support?" } | ConvertTo-Json
$reply = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8002/chat" -ContentType "application/json" -Body $chat
$reply

$followup = @{ message = "Can you explain the SSO setup?"; session_id = $reply.session_id } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8002/chat" -ContentType "application/json" -Body $followup
```

For an escalation test, configure the Slack webhook only in your local
environment, explicitly request human support, and check the returned ticket
status and Slack channel. The tool's local JSONL record is written regardless
of Slack delivery.

### Week 3 Day 7: Async API Tests

The service tests use `httpx.AsyncClient` with FastAPI's ASGI transport to
exercise RAG health/retrieval, agent health/chat, and the generated Swagger
documentation at `/docs`. Run them in the Python 3.11 environment:

```powershell
.\.venv-adk\Scripts\python.exe -m pytest -q tests/test_services.py
```

### Microservices Design Principles: Interview Notes

| Component | Port | Responsibility | Production rationale |
| --- | ---: | --- | --- |
| RAG service (`rag_service`) | 8001 | Ingest and chunk documents, embed them, and retrieve from ChromaDB | Embedding and vector-search workloads can be scaled independently from chat traffic. The embedding model and collection are initialized once per process through FastAPI lifespan. |
| Agent service (`agent_service`) | 8002 | Apply ADK routing and guardrails, call the RAG API, run the LLM, and handle escalation | Keeps orchestration behind a JSON API. It uses async request handling and a shared HTTPX client with five-second upstream timeouts. |
| Streamlit UI (`ui`) | 8501 | Present chat, citations, ticket IDs, and feedback controls | Separates presentation from business logic; chat and ratings go through the Agent API rather than accessing ChromaDB directly. |
| Health and OpenAPI | Both APIs | Expose `/health` and `/docs` | Supports local readiness checks, QA, and integration with deployment probes. Responses also include `X-Process-Time`. |

The Agent API does not keep conversation state in process memory: ADK sessions
are persisted through `DatabaseSessionService`. The development default is a
local SQLite file, so a multi-replica production deployment should use a shared
database such as PostgreSQL. Likewise, independently scaling the RAG service
requires shared durable vector storage rather than relying on a replica-local
Chroma directory.

Escalations are written to the local JSONL ticket log; Slack notification is
optional and reports delivery status. This repository does not currently
integrate Jira. The health endpoints and local SQLite/Chroma settings demonstrate
the service boundaries, but production deployments still need shared storage,
authentication, observability, and deployment-specific readiness/liveness
probes.

## Week 4 Day 1: Response Caching and Retries

The Agent API caches complete text-only ADK model responses for five minutes by
default. Cache keys are SHA-256 hashes of the complete model request after the
existing PII-redaction callback runs. Responses containing function calls,
partial output, or model errors are not cached, so a cache hit cannot suppress
ticket creation or other tool execution. Redis is used when `REDIS_URL` is set;
without it, the service uses a bounded in-memory cache suitable for local
development and tests. The in-memory cache is per process and is not shared
between replicas.

To run Redis locally, start the container and configure the Agent API in the same
PowerShell session:

```powershell
docker compose up -d redis
$env:REDIS_URL = "redis://127.0.0.1:6379/0"
$env:LLM_CACHE_TTL_SECONDS = "300"
```

The Compose file binds Redis to localhost only. A configured Redis endpoint is
checked during Agent API startup; if it is unavailable, startup fails instead of
silently switching a multi-replica deployment to process-local caching. If Redis
becomes unavailable after startup, cache reads and writes are logged and skipped
while model requests continue.

The Agent API retries transient LLM transport/provider failures up to three
attempts with exponential delays (250 ms, then 500 ms, capped at 2 seconds).
Retries stop if a streaming response has already emitted output. RAG embedding
calls use the same bounded backoff for transient transport failures; invalid
input and other non-transient errors are returned without retrying. No complete
agent turn is replayed, avoiding duplicate tool side effects.

Run the focused resilience tests with:

```powershell
.\.venv-adk\Scripts\python.exe -m pytest -q tests/test_agent_resilience.py tests/test_rag_retries.py
```

## Week 4 Day 2–3: Multi-stage API containers

The RAG and Agent APIs have separate multi-stage Dockerfiles based on
`python:3.12-slim`. Builder stages build wheels and install only the dependencies
needed by each API; runtime stages copy those packages into non-root images.
Their Docker health checks require `/health` to report the service as ready.
Both images use the official CPU-only PyTorch wheel to avoid bundling CUDA
libraries for these CPU-based services.
The root `.dockerignore` excludes local data, virtual environments, tests, and
environment files so they are not sent in the build context.

Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` before sending chat
requests to the Gemini model. Build and start Redis, both APIs, and the Streamlit UI:

```powershell
docker compose up --build -d
docker compose ps
```

The first RAG-service start downloads the embedding model; wait for all four
containers to report `healthy`. Open the UI at `http://127.0.0.1:8501`; check
API readiness and generated documentation at:

- RAG API: `http://127.0.0.1:8001/health` and `http://127.0.0.1:8001/docs`
- Agent API: `http://127.0.0.1:8002/health` and `http://127.0.0.1:8002/docs`

Compose connects the Agent API to Redis and the RAG API over a private Docker
bridge network shared by all four services. The host ports bind to loopback only.
Chroma data, the downloaded embedding model, and agent session/feedback files use
named volumes. The containers run as UID 10001 with a read-only root filesystem,
a temporary filesystem for `/tmp`, dropped Linux capabilities, and
`no-new-privileges`.

To use a host Ollama instance from the Agent container, set
`GOOGLE_ADK_MODEL=ollama_chat/llama3.2:latest` and configure
`OLLAMA_API_BASE_DOCKER=http://host.docker.internal:11434` in `.env`.
