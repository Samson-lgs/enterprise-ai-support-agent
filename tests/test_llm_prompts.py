"""Tests for grounded prompts and provider routing."""

from __future__ import annotations

from langchain_core.documents import Document

from enterprise_ai_support_agent.rag import (
    PROMPT_TEMPLATE_VERSION,
    LLMConfig,
    build_support_prompt,
    format_context,
)


def test_grounded_prompt_is_versioned_and_requires_citations() -> None:
    documents = [
        (
            Document(
                page_content="Reset MFA only through the identity operations team.",
                metadata={
                    "source_filename": "it_support_handbook.pdf",
                    "chunk_id": "it_support_handbook.pdf::p0::c0",
                    "section": "Identity",
                },
            ),
            0.25,
        )
    ]

    system, user = build_support_prompt("How do I reset MFA?", documents)

    assert PROMPT_TEMPLATE_VERSION == "support-grounded-v1"
    assert "Answer only from the supplied CONTEXT" in system
    assert 'I don\'t know.' in system
    assert "Cite every factual statement" in system
    assert "it_support_handbook.pdf::p0::c0" in format_context(documents)
    assert "How do I reset MFA?" in user


def test_missing_context_prompt_is_explicit() -> None:
    system, user = build_support_prompt("What is the legal penalty?", [])

    assert "NO CONTEXT PROVIDED" in user
    assert 'answer exactly: "I don\'t know."' in system


def test_llm_config_validates_provider() -> None:
    assert LLMConfig(provider="openai").provider == "openai"
    assert LLMConfig(provider="OLLAMA").provider == "ollama"
    try:
        LLMConfig(provider="anthropic")
    except ValueError as exc:
        assert "provider must be" in str(exc)
    else:
        raise AssertionError("invalid provider should raise")
