"""RAG tools exposed to the Google ADK support agent."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from langchain_chroma import Chroma

from rag_core import (
    EmbeddingConfig,
    VectorStoreConfig,
    build_embeddings,
    load_vectorstore,
    query_vectorstore,
)


@lru_cache(maxsize=1)
def _get_vectorstore() -> Chroma:
    embeddings = build_embeddings(EmbeddingConfig())
    return load_vectorstore(embeddings, VectorStoreConfig())


def search_knowledge_base(query: str, k: int = 4) -> dict[str, object]:
    """Search the enterprise support knowledge base.

    Args:
        query: The user's question or search phrase.
        k: Maximum number of relevant document chunks to return.

    Returns:
        Retrieved text and source metadata, or an explicit no-results message.
    """
    if isinstance(k, str):
        try:
            k = int(k.strip())
        except ValueError as exc:
            raise ValueError("k must be a positive integer") from exc
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")

    results = query_vectorstore(_get_vectorstore(), query, k=k)
    if not results:
        return {
            "results": [],
            "message": "No relevant knowledge-base context was found.",
        }

    documents: list[dict[str, str]] = []
    for document, _score in results:
        metadata = document.metadata
        documents.append(
            {
                "content": document.page_content,
                "source_filename": str(
                    metadata.get("source_filename", metadata.get("file_name", "unknown"))
                ),
                "section": str(metadata.get("section", "General")),
                "chunk_id": str(metadata.get("chunk_id", "unknown")),
            }
        )
    return {"results": documents}


def create_support_ticket(
    title: str,
    description: str,
    priority: str = "normal",
) -> dict[str, str]:
    """Log a support escalation request to the local JSONL ticket file.

    Use this tool when the user explicitly requests human support or asks to
    escalate an unresolved issue. This records a local request only; it does not
    submit a ticket to an external ticketing system. Do not include passwords,
    API keys, or other secrets in the title or description.

    Args:
        title: Short, non-sensitive summary of the issue (maximum 200 characters).
        description: Relevant issue details and troubleshooting already attempted
            (maximum 4000 characters; exclude credentials and secrets).
        priority: One of low, normal, high, or urgent.

    Returns:
        The generated ticket ID, local status, and creation timestamp.

    Raises:
        ValueError: If required fields are blank, exceed their limits, or the
            priority is unsupported.
        OSError: If the local ticket file cannot be written.
    """
    normalized_title = title.strip()
    normalized_description = description.strip()
    normalized_priority = priority.strip().lower()

    if not normalized_title:
        raise ValueError("title must be non-empty")
    if len(normalized_title) > 200:
        raise ValueError("title must be 200 characters or fewer")
    if not normalized_description:
        raise ValueError("description must be non-empty")
    if len(normalized_description) > 4000:
        raise ValueError("description must be 4000 characters or fewer")
    if normalized_priority not in {"low", "normal", "high", "urgent"}:
        raise ValueError("priority must be one of: low, normal, high, urgent")

    created_at = datetime.now(timezone.utc).isoformat()
    ticket_id = f"SUP-{uuid4().hex[:12].upper()}"
    record = {
        "ticket_id": ticket_id,
        "created_at": created_at,
        "title": normalized_title,
        "description": normalized_description,
        "priority": normalized_priority,
        "status": "logged_locally",
    }

    log_path = Path(os.getenv("SUPPORT_TICKET_LOG", "data/support_tickets.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as ticket_file:
        ticket_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "ticket_id": ticket_id,
        "status": "logged_locally",
        "created_at": created_at,
        "message": (
            "Escalation logged locally. It has not been submitted to an external "
            "ticketing system."
        ),
    }
