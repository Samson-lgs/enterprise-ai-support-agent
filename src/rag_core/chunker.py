"""Public tokenization and chunking API backed by the existing RAG implementation."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document

from enterprise_ai_support_agent.rag.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingConfig,
    ChunkingReport,
    summarize_chunks,
)
from enterprise_ai_support_agent.rag.chunker import (
    chunk_documents as _chunk_documents,
)
from enterprise_ai_support_agent.rag.tokenizer import count_tokens


def chunk_documents(
    docs: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = "cl100k_base",
) -> list[Document]:
    """Split documents into tiktoken-controlled chunks."""
    config = ChunkingConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        encoding_name=encoding_name,
    )
    return _chunk_documents(docs, config=config)


__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "ChunkingConfig",
    "ChunkingReport",
    "chunk_documents",
    "count_tokens",
    "summarize_chunks",
]
