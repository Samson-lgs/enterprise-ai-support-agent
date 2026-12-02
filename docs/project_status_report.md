# Project and Deployment Readiness Report

- **Prepared:** 2026-12-02
- **Repository:** `samson-lgs/enterprise-ai-support-agent`
- **Branch checked:** `feat/week4-dockerfiles`
**Scope:** Repository configuration, tests/lint, GitHub Actions, and local service
health/retrieval. This is not a penetration test or a production load test.

## Executive Summary

The project has a working Python package, RAG and Agent APIs, Streamlit UI,
response caching/retries, Docker Compose configuration, and CI. The full test
suite and Ruff pass, and the current GitHub Actions run passed.

**The main current functional gap is the live local knowledge index:** all four
sample questions sent to the running RAG API returned zero results, even though
its health endpoint reports `vector_store_ready: true`. That readiness flag
confirms a vector-store object was initialized; it does not confirm documents
were indexed.

**Only the frontend is deployed.** The Orbit UI is publicly available on
Streamlit Community Cloud, but the Agent and RAG APIs are not deployed or
connected, so cloud chat is not functional yet. Docker is not installed on this
machine, and prior cloud setup checks found the linked Google Cloud billing
account closed. The locally running services are reachable, but chat was not
exercised because doing so could invoke a chargeable model provider. Do not
expose the current unauthenticated APIs publicly until authentication and
production storage are addressed.

## What Is Implemented

- **Installable Python library:** `pyproject.toml` defines the `rag_core`
  package, Python 3.10+ support, optional service/UI/ADK dependencies, and CLI
  entry points.
- **RAG:** document loading/chunking, Sentence Transformers embeddings,
  ChromaDB persistence, metadata-filtered retrieval, and manually labeled
  recall/latency evaluation.
- **Agent and APIs:** FastAPI RAG and Agent services; Google ADK routing across
  knowledge and escalation specialists; a Streamlit chat UI; citations,
  feedback, local escalation logging, and optional Slack notification.
- **Reliability and guardrails:** Redis or bounded in-memory response caching,
  retries for transient model/embedding failures, PII redaction, pattern-based
  prompt-injection checks, and an explicit no-answer behavior for insufficient
  retrieved context.
- **Containers and CI:** separate multi-stage API Dockerfiles, non-root runtime
  users, health checks, Compose volumes/network, and GitHub Actions lint/test
  and Compose image-build jobs.

The repository's architecture and implementation notes are in
[README.md](../README.md), [docker-compose.yml](../docker-compose.yml), and the
service files under [`services/`](../services/).

## Verification Results

| Check | Result | Notes |
| --- | --- | --- |
| Unit/API test suite | **Passed: 75 tests** | `pytest -q`; one dependency deprecation warning |
| Ruff | **Passed** | `ruff check .` reported all checks passed |
| Local RAG health | **HTTP 200** | `vector_store_ready: true` |
| Local Agent health | **HTTP 200** | `ready: true`; Slack webhook not configured |
| Local Streamlit UI | **HTTP 200** | The page shell is served; a full chat interaction was not tested |
| Secret-file check | **Passed** | No local `.env`; `.env` is ignored by Git and Docker build context |
| Live RAG retrieval | **Failed functional smoke check** | Four sample queries returned zero results |
| Local Compose validation/build | **Not run** | Docker CLI is not installed on this machine |
| GitHub Actions | **Passed** | [Run 46812940201](https://github.com/Samson-lgs/enterprise-ai-support-agent/actions/runs/46812940201), commit `fc1f0a0`; includes lint/tests and Compose image build |
| Cloud deployment | **Frontend only** | [Public Streamlit UI](https://enterprise-ai-support-agent-hbhzker88sr4tfqeyxnyvn.streamlit.app/) responds; Agent/RAG APIs remain undeployed and chat is not connected |

### Live Retrieval Probe

The running RAG API returned zero results for each of these sample questions:

- “How do I reset Okta MFA?”
- “Which regions can an Enterprise workspace use for data residency?”
- “How often must legacy static service-account keys be rotated?”
- “NovaCloud workspace RBAC roles”

The repository contains sample source documents, but the currently running
service does not appear to have them in the Chroma collection it is querying,
or it is using a different persistence directory. The API's health endpoint
does not report collection document count. Tests pass because they exercise
test-controlled data and do not prove that the live local collection is
populated.

The README's existing **100% Context Recall@3** and **25.12 ms p95 retrieval
latency** are from a separate 2026-12-01 smoke benchmark on an 8-chunk index
with 14 manually labeled questions and CPU embeddings. These are valid only for
that benchmark setup; they do not describe the currently running empty/unmatched
index or end-to-end chat latency.

## Metrics and Business-Impact Evidence

| Metric | Current evidence |
| --- | --- |
| Context Recall@3 | 100% (14/14 relevant chunk matches) in the small historical benchmark |
| p95 retrieval latency | 25.12 ms in that local CPU benchmark; includes query embedding and ChromaDB search |
| Cache hit rate | Not measured; the service does not expose hit/miss telemetry |
| End-to-end chat p95 | Not measured; no production or representative chat workload was benchmarked |
| Ticket deflection / SLA attainment | Not measured; no production ticketing integration or baseline exists |

The README's 20% eligible Tier-1 ticket-deflection and 95%-within-60-seconds
figures are **proposed pilot goals**, not measured results or contractual SLAs.
Escalations are currently logged locally, with optional Slack notification;
this is not an external ticketing-system integration.

## Key Findings and Risks

### High priority: Populate and verify the active RAG index

The local API responds, but sample retrieval returned no passages. Ingest or
index the sample documents into the exact persistence location used by the
running service, then repeat the same smoke queries and verify that results
include source filenames and chunk IDs. Consider extending readiness reporting
to include collection/document availability so “healthy” does not imply a
usable knowledge base.

### High priority: Do not expose the APIs publicly as currently configured

The Agent API, RAG API, and Streamlit UI do not implement user authentication.
Docker Compose binds host ports to loopback, which limits local exposure, but a
public deployment would need authentication/authorization and appropriate
request controls. In particular, do not deploy using the supplied Cloud Run
example's `--allow-unauthenticated` setting without first adding an
access-control design.

The supplied Cloud Run command also places `GOOGLE_API_KEY` directly in
command-line arguments. Use the provider's secret-management integration
instead; do not put real keys in shell history, source files, or this report.

### High priority: Production persistence and deployment remain unfinished

The current SQLite sessions and Chroma persistence are local-volume based.
They are suitable for development/single-instance use, but a multi-replica
deployment needs shared durable session and vector storage, backups, and a
deployment-specific persistence plan. The current repository has no production
deployment configuration or live service URL.

Docker was unavailable locally, so the Compose file could not be validated or
built on this machine. The successful GitHub Actions run did build the Compose
images at its recorded commit.

### Medium priority: Add operational measurement

There is no cache hit/miss counter, end-to-end latency histogram, live
retrieval-quality dashboard, or observed deflection/SLA result. Add telemetry
and collect a representative pilot baseline before publishing cache or business
impact percentages as achieved outcomes.

### Low priority: Track dependency deprecation

The test run emits a `DeprecationWarning` that `langchain-community` is being
sunset. It does not fail the suite, but the loader integrations should be
reviewed for migration to maintained standalone packages.

## Review of the Supplied Configuration Snippets

The snippets should not be copied over the repository files as written:

- The existing [`services/agent_service/cache.py`](../services/agent_service/cache.py)
  caches complete, eligible ADK model responses and excludes tool calls,
  partial responses, and errors. The query-only cache example is less safe for
  contextual or multi-user conversations, and its broad exception handling
  suppresses all errors.
- The repository uses separate
  [Agent](../services/agent_service/Dockerfile) and
  [RAG](../services/rag_service/Dockerfile) Dockerfiles. The proposed root
  Dockerfile expects a root `Dockerfile` and `requirements.txt` workflow that
  does not match this `pyproject.toml`-based repository.
- The current [Compose file](../docker-compose.yml) uses
  `RAG_SERVICE_URL` and `AGENT_SERVICE_URL`, which match the services. The
  snippet's `RAG_URL` and `AGENT_URL` do not match those configuration names.
- The current [CI workflow](../.github/workflows/ci.yml) runs PR checks,
  including tests, lint, and Compose image builds. It is not configured for
  push events; add those only if push-triggered runs are desired.
- The Render instructions in the supplied message were cut off after
  “Auto-Deploy on”, so that section could not be assessed completely. Prior
  checks found the free tier unsuitable for this RAG stack's memory and
  persistence requirements.

## Recommended Next Steps

1. **Fix the live knowledge index:** identify the running service's Chroma
   persistence directory, ingest/index the sample documents there, and rerun
   the four retrieval checks.
2. **Verify chat safely:** use a local Ollama model or confirm provider billing
   before testing an LLM-backed chat; check that answers include citations and
   that insufficient context produces the expected no-answer response.
3. **Choose a deployment path:** either keep the local Compose setup for a
   private demo, or resolve billing and deployment prerequisites before cloud
   hosting. Do not treat free quotas as a guarantee of zero cost.
4. **Before public deployment:** add identity/authentication, shared durable
   storage, secret-manager integration, backups, logging/monitoring, and
   deployment readiness probes.
5. **Instrument before impact claims:** expose cache hit/miss and end-to-end
   latency metrics; connect a ticketing system or define a manual pilot
   measurement method for deflection and SLA goals.
6. **Keep the resume evidence-based:** the paste-ready entry is in
   [resume_project_entry.md](resume_project_entry.md). No full resume file was
   available in the repository, and an ATS score cannot be guaranteed.

## Worktree State at Initial Report

At the time of the initial report, the feature branch was aligned with its
remote tracking branch. These documentation changes were local and uncommitted:

- Modified: [README.md](../README.md)
- Added: [resume_project_entry.md](resume_project_entry.md)
- Added by this report: [project_status_report.md](project_status_report.md)

No application source files were changed for the initial report.

## Deployment Follow-up

After the initial report, the Orbit frontend was committed and pushed on
`feat/week4-dockerfiles`. Streamlit Community Cloud serves it at
[enterprise-ai-support-agent-hbhzker88sr4tfqeyxnyvn.streamlit.app](https://enterprise-ai-support-agent-hbhzker88sr4tfqeyxnyvn.streamlit.app/).
The public URL was verified to return HTTP 200 and render the Orbit app. The
backend remains separate and must be deployed before chat, citations, feedback,
or live service checks can work from the cloud app. Configure
`AGENT_SERVICE_URL` and `RAG_SERVICE_URL` in Streamlit app Secrets only after
the corresponding APIs have secure, reachable HTTPS endpoints.
