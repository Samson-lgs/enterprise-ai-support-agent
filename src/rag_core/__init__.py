"""Stable public package for RAG, tokenization, and LLM routing."""

from rag_core.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingConfig,
    ChunkingReport,
    chunk_documents,
    count_tokens,
    summarize_chunks,
)
from rag_core.llm_router import (
    ChatClient,
    LLMConfig,
    OllamaChatClient,
    OpenAIChatClient,
    build_chat_client,
)
from rag_core.prompts import (
    RAG_PROMPT_VERSION,
    RAG_SYSTEM_PROMPT,
    get_rag_prompt,
)
from rag_core.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    EmbeddingConfig,
    VectorStoreConfig,
    build_embeddings,
    build_metadata_filter,
    build_vector_store,
    index_documents,
    load_vectorstore,
    query_vectorstore,
    sanitize_metadata,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_PERSIST_DIRECTORY",
    "RAG_PROMPT_VERSION",
    "RAG_SYSTEM_PROMPT",
    "ChatClient",
    "ChunkingConfig",
    "ChunkingReport",
    "EmbeddingConfig",
    "LLMConfig",
    "OllamaChatClient",
    "OpenAIChatClient",
    "VectorStoreConfig",
    "__version__",
    "build_chat_client",
    "build_embeddings",
    "build_metadata_filter",
    "build_vector_store",
    "chunk_documents",
    "count_tokens",
    "get_rag_prompt",
    "index_documents",
    "load_vectorstore",
    "query_vectorstore",
    "sanitize_metadata",
    "summarize_chunks",
]
