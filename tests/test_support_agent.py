"""Smoke tests for the Google ADK support-agent scaffold."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("google.adk")

import httpx
from langchain_core.documents import Document

from agents.support_agent import tools


def test_search_tool_returns_chunk_content_and_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    document = Document(
        page_content="Use the MFA recovery procedure.",
        metadata={
            "source_filename": "it_support_handbook.pdf",
            "section": "Identity",
            "chunk_id": "it_support_handbook.pdf::p0::c0",
        },
    )
    monkeypatch.setattr(tools, "_get_vectorstore", lambda: object())
    monkeypatch.setattr(
        tools,
        "query_vectorstore",
        lambda vectorstore, query, k: [(document, 0.1)],
    )

    result = tools.search_knowledge_base("How do I recover MFA?")

    assert result["results"] == [
        {
            "content": "Use the MFA recovery procedure.",
            "source_filename": "it_support_handbook.pdf",
            "section": "Identity",
            "chunk_id": "it_support_handbook.pdf::p0::c0",
        }
    ]


def test_search_tool_reports_missing_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "_get_vectorstore", lambda: object())
    monkeypatch.setattr(tools, "query_vectorstore", lambda vectorstore, query, k: [])

    result = tools.search_knowledge_base("unanswered question")

    assert result == {
        "results": [],
        "message": "No relevant knowledge-base context was found.",
    }


def test_search_tool_normalizes_string_limit_from_model_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, int] = {}
    monkeypatch.setattr(tools, "_get_vectorstore", lambda: object())

    def fake_query(vectorstore: object, query: str, k: int) -> list[tuple[Document, float]]:
        observed["k"] = k
        return []

    monkeypatch.setattr(tools, "query_vectorstore", fake_query)

    result = tools.search_knowledge_base("support", "3")

    assert result["results"] == []
    assert observed["k"] == 3


@pytest.mark.parametrize("limit", ["invalid", "0", "-1", 0, -1, True])
def test_search_tool_rejects_invalid_limit(limit: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        tools.search_knowledge_base("support", limit)


def test_create_support_ticket_appends_local_jsonl_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "tickets" / "support.jsonl"
    monkeypatch.setenv("SUPPORT_TICKET_LOG", str(log_path))

    result = tools.create_support_ticket(
        title="MFA recovery help",
        description="Employee cannot enroll their replacement security key.",
        priority="HIGH",
    )

    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert result["status"] == "logged_locally"
    assert result["ticket_id"].startswith("SUP-")
    assert result["ticket_id"] == record["ticket_id"]
    assert record["priority"] == "high"
    assert record["title"] == "MFA recovery help"
    assert "not been submitted to an external" in result["message"]


def test_rag_service_tool_uses_async_http_and_returns_passages() -> None:
    requests: list[httpx.Request] = []
    passage = {
        "content": "Use the company identity portal.",
        "source_filename": "identity.md",
        "section": "Identity",
        "chunk_id": "identity.md::c0",
        "score": 0.125,
    }

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"results": [passage]})

    async def run_tool() -> dict[str, object]:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handle_request)
        ) as client:
            search_tool = tools.make_rag_service_search_tool(
                client,
                "http://rag-service:8001/",
            )
            return await search_tool("identity portal", 2)

    result = asyncio.run(run_tool())

    assert result == {"results": [passage]}
    assert requests[0].method == "POST"
    assert str(requests[0].url) == "http://rag-service:8001/retrieve"
    assert json.loads(requests[0].content) == {
        "query": "identity portal",
        "k": 2,
    }


def test_slack_ticket_tool_sends_minimal_payload_and_logs_ticket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_path = tmp_path / "support.jsonl"
    monkeypatch.setenv("SUPPORT_TICKET_LOG", str(log_path))
    requests: list[httpx.Request] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text="ok")

    async def run_tool() -> dict[str, str]:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handle_request)
        ) as client:
            ticket_tool = tools.make_slack_ticket_tool(
                client,
                "https://hooks.slack.com/services/test/webhook",
            )
            return await ticket_tool(
                "MFA recovery help",
                "Private troubleshooting details.",
                "high",
            )

    result = asyncio.run(run_tool())
    payload = json.loads(requests[0].content)
    ticket_record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])

    assert result["webhook_status"] == "delivered"
    assert result["ticket_id"] == ticket_record["ticket_id"]
    assert "MFA recovery help" in payload["text"]
    assert "high" in payload["text"]
    assert "Private troubleshooting details." not in payload["text"]


def test_slack_ticket_tool_reports_delivery_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_path = tmp_path / "support.jsonl"
    monkeypatch.setenv("SUPPORT_TICKET_LOG", str(log_path))

    def handle_request(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="service unavailable")

    async def run_tool() -> dict[str, str]:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handle_request)
        ) as client:
            ticket_tool = tools.make_slack_ticket_tool(
                client,
                "https://hooks.slack.com/services/test/webhook",
            )
            return await ticket_tool("MFA recovery help", "Details.", "normal")

    result = asyncio.run(run_tool())

    assert result["status"] == "logged_locally"
    assert result["webhook_status"] == "failed"
    assert log_path.exists()


def test_slack_ticket_tool_explicitly_reports_unconfigured_webhook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_path = tmp_path / "support.jsonl"
    monkeypatch.setenv("SUPPORT_TICKET_LOG", str(log_path))

    async def run_tool() -> dict[str, str]:
        async with httpx.AsyncClient() as client:
            ticket_tool = tools.make_slack_ticket_tool(client, None)
            return await ticket_tool("MFA recovery help", "Details.", "normal")

    result = asyncio.run(run_tool())

    assert result["status"] == "logged_locally"
    assert result["webhook_status"] == "not_configured"
    assert "not configured" in result["message"]


@pytest.mark.parametrize(
    ("title", "description", "priority", "message"),
    [
        (" ", "Details", "normal", "title must be non-empty"),
        ("Issue", " ", "normal", "description must be non-empty"),
        ("Issue", "Details", "critical", "priority must be one of"),
        ("I" * 201, "Details", "normal", "title must be 200 characters"),
        ("Issue", "D" * 4001, "normal", "description must be 4000 characters"),
    ],
)
def test_create_support_ticket_rejects_invalid_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    title: str,
    description: str,
    priority: str,
    message: str,
) -> None:
    log_path = tmp_path / "support.jsonl"
    monkeypatch.setenv("SUPPORT_TICKET_LOG", str(log_path))

    with pytest.raises(ValueError, match=message):
        tools.create_support_ticket(title, description, priority)

    assert not log_path.exists()


def test_support_agent_has_rag_tool_and_grounding_instructions() -> None:
    from agents.support_agent.agent import root_agent
    from agents.support_agent.guardrails import (
        ESCALATION_AGENT_INSTRUCTION,
        KNOWLEDGE_AGENT_INSTRUCTION,
        SUPPORT_AGENT_INSTRUCTION,
        before_model_callback,
        before_tool_callback,
    )

    assert root_agent.name == "support_agent"
    assert {agent.name for agent in root_agent.sub_agents} == {
        "knowledge_agent",
        "escalation_agent",
        "diagnostic_agent",
        "resolution_agent",
    }
    specialists = {agent.name: agent for agent in root_agent.sub_agents}
    assert [tool.__name__ for tool in specialists["knowledge_agent"].tools] == [
        "search_knowledge_base"
    ]
    assert [tool.__name__ for tool in specialists["escalation_agent"].tools] == [
        "create_support_ticket"
    ]
    assert "Delegate questions" in SUPPORT_AGENT_INSTRUCTION
    assert "answer only from its retrieved results" in KNOWLEDGE_AGENT_INSTRUCTION.lower()
    assert "explicitly requests human support" in ESCALATION_AGENT_INSTRUCTION.lower()
    assert "local jsonl file" in ESCALATION_AGENT_INSTRUCTION.lower()
    assert "webhook_status" in ESCALATION_AGENT_INSTRUCTION
    assert root_agent.before_model_callback is before_model_callback
    assert root_agent.before_tool_callback is before_tool_callback
    assert all(
        agent.before_model_callback is before_model_callback
        and agent.before_tool_callback is before_tool_callback
        for agent in specialists.values()
    )

