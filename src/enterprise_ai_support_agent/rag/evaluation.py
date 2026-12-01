"""Small, reproducible retrieval evaluation for the sample knowledge base."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from langchain_core.documents import Document

from enterprise_ai_support_agent.rag.vectorstore import query_vectorstore


@dataclass(frozen=True)
class RetrievalCase:
    """A question and its manually labeled relevant chunk identifiers."""

    question: str
    relevant_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalCaseResult:
    """Retrieval result and relevance match for one evaluation question."""

    question: str
    relevant_chunk_ids: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    relevant_retrieved: int


@dataclass(frozen=True)
class RetrievalEvaluationReport:
    """Aggregate context recall and retrieval latency measurements."""

    k: int
    context_recall: float
    p95_latency_ms: float
    total_relevant_chunks: int
    relevant_chunks_retrieved: int
    case_results: tuple[RetrievalCaseResult, ...]


class SearchableVectorStore(Protocol):
    """The search interface needed for a retrieval evaluation."""

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: dict[str, object] | None = None,
    ) -> list[tuple[Document, float]]:
        ...


SAMPLE_EVALUATION_CASES: tuple[RetrievalCase, ...] = (
    RetrievalCase(
        "What should support do when an employee loses their YubiKey and needs Okta MFA recovery?",
        ("it_support_handbook.pdf::p0::c0",),
    ),
    RetrievalCase(
        "How often must legacy static service-account keys be rotated?",
        ("it_support_handbook.pdf::p0::c1",),
    ),
    RetrievalCase(
        "What is needed to access internal portals through the WireGuard VPN?",
        ("it_support_handbook.pdf::p1::c2",),
    ),
    RetrievalCase(
        "How many business days before a new hire starts should IT ship a laptop?",
        ("it_support_handbook.pdf::p2::c3",),
    ),
    RetrievalCase(
        "How do employees request review of a new third-party SaaS tool?",
        ("it_support_handbook.pdf::p2::c3",),
    ),
    RetrievalCase(
        "Which regions can an Enterprise workspace use for data residency?",
        ("product_faq.md::c4",),
    ),
    RetrievalCase(
        "What roles are available in NovaCloud workspace RBAC?",
        ("product_faq.md::c4",),
    ),
    RetrievalCase(
        "How many break-glass accounts are permitted during an identity-provider outage?",
        ("product_faq.md::c5",),
    ),
    RetrievalCase(
        "How long do personal access tokens last, and how are service tokens rotated?",
        ("product_faq.md::c5",),
    ),
    RetrievalCase(
        "What is the default requests-per-minute limit for the Query and Retrieval API?",
        ("product_faq.md::c5",),
    ),
    RetrievalCase(
        "How many webhook delivery retries happen, and over what period?",
        ("product_faq.md::c6",),
    ),
    RetrievalCase(
        "How long are audit logs retained and when are deleted documents scrubbed from backups?",
        ("product_faq.md::c6",),
    ),
    RetrievalCase(
        "What is the initial response SLA for a Severity 1 support ticket?",
        ("product_faq.md::c7",),
    ),
    RetrievalCase(
        "What happens if committed usage exceeds the included capacity?",
        ("product_faq.md::c7",),
    ),
)


def _percentile_95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile."""
    if not values:
        raise ValueError("at least one latency sample is required")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def evaluate_retrieval(
    vectorstore: SearchableVectorStore,
    cases: Sequence[RetrievalCase] = SAMPLE_EVALUATION_CASES,
    *,
    k: int = 3,
) -> RetrievalEvaluationReport:
    """Measure exact relevant-chunk recall at k and p95 search latency."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    if not cases:
        raise ValueError("at least one evaluation case is required")
    if any(not case.question.strip() or not case.relevant_chunk_ids for case in cases):
        raise ValueError("each evaluation case needs a question and relevant chunk IDs")

    query_vectorstore(vectorstore, cases[0].question, k=k)

    case_results: list[RetrievalCaseResult] = []
    latencies_ms: list[float] = []
    total_relevant = 0
    total_retrieved = 0
    for case in cases:
        started = time.perf_counter()
        results = query_vectorstore(vectorstore, case.question, k=k)
        latencies_ms.append((time.perf_counter() - started) * 1000)

        retrieved_ids = tuple(
            str(document.metadata.get("chunk_id", ""))
            for document, _score in results
        )
        retrieved_relevant = len(set(retrieved_ids) & set(case.relevant_chunk_ids))
        total_relevant += len(case.relevant_chunk_ids)
        total_retrieved += retrieved_relevant
        case_results.append(
            RetrievalCaseResult(
                question=case.question,
                relevant_chunk_ids=case.relevant_chunk_ids,
                retrieved_chunk_ids=retrieved_ids,
                relevant_retrieved=retrieved_relevant,
            )
        )

    return RetrievalEvaluationReport(
        k=k,
        context_recall=total_retrieved / total_relevant,
        p95_latency_ms=_percentile_95(latencies_ms),
        total_relevant_chunks=total_relevant,
        relevant_chunks_retrieved=total_retrieved,
        case_results=tuple(case_results),
    )
