"""Grounded prompt templates exposed for downstream agent applications."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

RAG_PROMPT_VERSION = "rag-core-grounded-v1"

RAG_SYSTEM_PROMPT = """You are an enterprise AI support assistant.
Answer only using the retrieved context below.
If the context does not contain the answer, state exactly:
"I do not have enough information in the knowledge base to answer that."
Always cite the source document name in brackets, e.g. [it_policy.md].
Do not invent procedures or rely on information outside the context.

Context:
{context}
"""


def get_rag_prompt() -> ChatPromptTemplate:
    """Return a chat prompt with grounded system instructions and question input."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )


__all__ = ["RAG_PROMPT_VERSION", "RAG_SYSTEM_PROMPT", "get_rag_prompt"]
