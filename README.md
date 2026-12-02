# Enterprise AI Support Agent

An installable Python library for building an enterprise AI support agent with Retrieval-Augmented Generation (RAG).

The public `rag_core` package provides a stable integration surface for downstream
services. The existing `enterprise_ai_support_agent` package remains available for
backwards compatibility.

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

### Sample benchmark

Run on 2026-12-01 against the 8-chunk sample index (support handbook PDF and product
FAQ), using `sentence-transformers/all-MiniLM-L6-v2` on CPU and 14 labeled questions:

| Metric | Result |
| --- | ---: |
| Context Recall@3 | 100% (14/14 relevant chunks retrieved) |
| p95 retrieval latency | 25.12 ms |

This is a small local smoke benchmark, not a production-quality retrieval estimate;
latency depends on hardware and should be re-measured on the target deployment.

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
