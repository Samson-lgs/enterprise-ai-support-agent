"""Tests for the public rag_core starter package API."""

from __future__ import annotations

from langchain_core.documents import Document

from rag_core import (
    RAG_PROMPT_VERSION,
    RAG_SYSTEM_PROMPT,
    chunk_documents,
    count_tokens,
    get_rag_prompt,
)
from rag_core.llm_router import LLMConfig, OllamaChatClient, build_chat_client
from rag_core.vector_store import build_vector_store, query_vectorstore


def test_public_chunking_api_uses_configurable_tiktoken_chunks() -> None:
    document = Document(
        page_content="support " * 120,
        metadata={"source": "kb.md", "file_name": "kb.md"},
    )

    chunks = chunk_documents([document], chunk_size=50, chunk_overlap=5)

    assert len(chunks) > 1
    assert all(count_tokens(chunk.page_content) <= 50 for chunk in chunks)


def test_grounded_prompt_template_has_context_and_question_slots() -> None:
    messages = get_rag_prompt().format_messages(
        context="Identity instructions [it_policy.md]",
        question="How do I reset MFA?",
    )

    assert RAG_PROMPT_VERSION == "rag-core-grounded-v1"
    assert "do not have enough information" in RAG_SYSTEM_PROMPT
    assert "Identity instructions [it_policy.md]" in messages[0].content
    assert "How do I reset MFA?" in messages[1].content


def test_router_defaults_to_local_ollama_provider() -> None:
    client = build_chat_client(LLMConfig())

    assert isinstance(client, OllamaChatClient)
    assert callable(build_vector_store)
    assert callable(query_vectorstore)
