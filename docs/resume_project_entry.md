# Resume-ready project entry

Use this as a project section in a resume. Tailor the wording and keywords to the
specific job description; no ATS score can be guaranteed. No existing resume was
available in the repository to edit directly.

## Enterprise AI Support Agent | Python, FastAPI, Google ADK, RAG | 2026

- Built a support-agent platform with FastAPI microservices, a Streamlit UI, and
  Google ADK routing across knowledge and escalation specialists.
- Implemented a citation-grounded RAG pipeline with Sentence Transformers and
  ChromaDB; measured 100% Context Recall@3 (14/14 manually labeled relevant
  chunks) and 25.12 ms p95 retrieval latency on an 8-chunk local CPU smoke
  benchmark.
- Added Redis-backed response caching with a bounded in-memory fallback,
  five-minute TTL, and safeguards that exclude tool calls, partial responses,
  and model errors from caching; added bounded retries for transient provider
  and embedding failures.
- Added deterministic PII redaction, prompt-injection pattern checks,
  insufficient-context no-answer behavior, source citations, and explicit
  escalation handling with optional Slack notification.
- Containerized the services with multi-stage Docker builds, Docker Compose,
  health checks, non-root users, and read-only filesystems; configured GitHub
  Actions for linting, tests, and Compose image builds.

### Metrics and claims to keep qualified

- The reported retrieval figures are from a small local smoke benchmark, not a
  production workload or end-to-end chat measurement.
- Cache hit rate, ticket deflection, and SLA attainment have not been measured.
- The README's 20% ticket-deflection and 95%-within-60-seconds figures are
  proposed pilot goals only; do not present them as achieved outcomes.
