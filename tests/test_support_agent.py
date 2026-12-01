"""Smoke tests for the Google ADK support-agent scaffold."""

from __future__ import annotations

import pytest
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


def test_support_agent_has_rag_tool_and_grounding_instructions() -> None:
    pytest.importorskip("google.adk")
    from agents.support_agent.agent import root_agent
    from agents.support_agent.guardrails import SUPPORT_AGENT_INSTRUCTION

    assert root_agent.name == "support_agent"
    assert root_agent.tools
    assert "answer only from the retrieved results" in SUPPORT_AGENT_INSTRUCTION
    assert "search_knowledge_base" in SUPPORT_AGENT_INSTRUCTION
