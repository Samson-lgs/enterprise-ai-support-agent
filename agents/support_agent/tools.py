"""RAG tools exposed to the Google ADK support agent."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from langchain_chroma import Chroma

from rag_core import (
    EmbeddingConfig,
    VectorStoreConfig,
    build_embeddings,
    load_vectorstore,
    query_vectorstore,
)

logger = logging.getLogger(__name__)


def _normalize_limit(k: int | str) -> int:
    if isinstance(k, str):
        try:
            k = int(k.strip())
        except ValueError as exc:
            raise ValueError("k must be a positive integer") from exc
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    return k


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
    k = _normalize_limit(k)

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


def make_rag_service_search_tool(
    client: httpx.AsyncClient,
    rag_service_url: str,
) -> Callable[..., Awaitable[dict[str, object]]]:
    """Create an async ADK search tool backed by the independent RAG API."""
    base_url = rag_service_url.rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("rag_service_url must be an HTTP(S) URL")

    async def search_knowledge_base(
        query: str,
        k: int = 4,
    ) -> dict[str, object]:
        """Search the enterprise knowledge base through the RAG service.

        Args:
            query: The user's question or search phrase.
            k: Maximum number of relevant document chunks to return.

        Returns:
            Retrieved text and source metadata, or an explicit no-results message.
        """
        limit = _normalize_limit(k)
        if not query.strip():
            raise ValueError("query must be non-empty")

        response = await client.post(
            f"{base_url}/retrieve",
            headers={"X-Support-Gateway": os.environ["SUPPORT_GATEWAY_KEY"]}
            if "SUPPORT_GATEWAY_KEY" in os.environ else {},
            follow_redirects=False,
            json={"query": query, "k": limit},
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise TypeError("RAG service returned an invalid retrieval response")
        results = payload["results"]
        if not results:
            return {
                "results": [],
                "message": "No relevant knowledge-base context was found.",
            }
        return {"results": results}

    return search_knowledge_base


def _log_support_ticket(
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
        "webhook_status": "not_configured",
        "created_at": created_at,
        "message": (
            "Escalation logged locally. It has not been submitted to an external "
            "ticketing system."
        ),
    }


def create_support_ticket(
    title: str,
    description: str,
    priority: str = "normal",
) -> dict[str, str]:
    """Log an escalation locally without sending an external notification."""
    return _log_support_ticket(title, description, priority)


def make_slack_ticket_tool(
    client: httpx.AsyncClient,
    webhook_url: str | None,
) -> Callable[..., Awaitable[dict[str, str]]]:
    """Create an async escalation tool with optional Slack webhook delivery."""
    if webhook_url:
        parsed_url = urlsplit(webhook_url)
        if (
            parsed_url.scheme != "https"
            or parsed_url.hostname != "hooks.slack.com"
            or parsed_url.port is not None
            or parsed_url.username is not None
            or parsed_url.password is not None
            or not parsed_url.path.startswith("/services/")
        ):
            raise ValueError(
                "SLACK_INCOMING_WEBHOOK_URL must be an HTTPS Slack incoming webhook URL"
            )

    async def create_support_ticket(
        title: str,
        description: str,
        priority: str = "normal",
    ) -> dict[str, str]:
        """Log an escalation and notify the configured Slack incoming webhook.

        Args:
            title: Short, non-sensitive summary of the issue.
            description: Relevant issue details; never sent to Slack.
            priority: One of low, normal, high, or urgent.

        Returns:
            Local ticket details and the Slack webhook delivery status.
        """
        ticket = await asyncio.to_thread(
            _log_support_ticket,
            title,
            description,
            priority,
        )
        if webhook_url is None:
            return {
                **ticket,
                "webhook_status": "not_configured",
                "message": (
                    "Escalation logged locally. Slack notification is not configured."
                ),
            }

        slack_message = (
            f"Support escalation {ticket['ticket_id']}\n"
            f"Title: {title.strip()}\n"
            f"Priority: {priority.strip().lower()}"
        )
        try:
            response = await client.post(webhook_url, json={"text": slack_message})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning(
                "Slack webhook delivery failed for ticket %s (%s)",
                ticket["ticket_id"],
                type(exc).__name__,
            )
            return {
                **ticket,
                "webhook_status": "failed",
                "message": (
                    "Escalation logged locally, but Slack notification failed. "
                    "Contact support to confirm the escalation."
                ),
            }

        return {
            **ticket,
            "webhook_status": "delivered",
            "message": "Escalation logged locally and notification sent to Slack.",
        }

    return create_support_ticket

