"""RAG (Retrieval-Augmented Generation) components for the support agent."""

from enterprise_ai_support_agent.rag.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingConfig,
    ChunkingReport,
    build_text_splitter,
    chunk_documents,
    summarize_chunks,
)
from enterprise_ai_support_agent.rag.loaders import (
    SUPPORTED_EXTENSIONS,
    load_documents,
    load_file,
)
from enterprise_ai_support_agent.rag.tokenizer import (
    DEFAULT_ENCODING_NAME,
    TokenizationSummary,
    count_tokens,
    decode_tokens,
    encode_text,
    get_encoding,
    inspect_tokenization,
)

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_ENCODING_NAME",
    "SUPPORTED_EXTENSIONS",
    "ChunkingConfig",
    "ChunkingReport",
    "TokenizationSummary",
    "build_text_splitter",
    "chunk_documents",
    "count_tokens",
    "decode_tokens",
    "encode_text",
    "get_encoding",
    "inspect_tokenization",
    "load_documents",
    "load_file",
    "summarize_chunks",
]
