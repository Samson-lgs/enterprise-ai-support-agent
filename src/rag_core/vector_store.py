"""Public Hugging Face embeddings and persistent ChromaDB API."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from enterprise_ai_support_agent.rag.embeddings import (
    EmbeddingConfig,
    build_embeddings,
)
from enterprise_ai_support_agent.rag.tokenizer import count_tokens
from enterprise_ai_support_agent.rag.vectorstore import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    VectorStoreConfig,
    build_metadata_filter,
    index_documents,
    load_vectorstore,
    query_vectorstore,
    sanitize_metadata,
)


def build_vector_store(
    chunks: Sequence[Document],
    persist_dir: str | Path = DEFAULT_PERSIST_DIRECTORY,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Chroma:
    """Embed and persist chunks using the default local ChromaDB collection."""
    embeddings = build_embeddings(EmbeddingConfig(model_name=model_name))
    config = VectorStoreConfig(persist_directory=Path(persist_dir))
    return index_documents(chunks, embedding_function=embeddings, config=config)


__all__ = [
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_PERSIST_DIRECTORY",
    "EmbeddingConfig",
    "Embeddings",
    "VectorStoreConfig",
    "build_embeddings",
    "build_metadata_filter",
    "build_vector_store",
    "count_tokens",
    "index_documents",
    "load_vectorstore",
    "query_vectorstore",
    "sanitize_metadata",
]
