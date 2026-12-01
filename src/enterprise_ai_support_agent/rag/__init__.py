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
from enterprise_ai_support_agent.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingConfig,
    build_embeddings,
    embed_texts,
)
from enterprise_ai_support_agent.rag.evaluation import (
    SAMPLE_EVALUATION_CASES,
    RetrievalCase,
    RetrievalEvaluationReport,
    evaluate_retrieval,
)
from enterprise_ai_support_agent.rag.llm import (
    LLMConfig,
    OllamaChatClient,
    OpenAIChatClient,
    build_chat_client,
)
from enterprise_ai_support_agent.rag.loaders import (
    SUPPORTED_EXTENSIONS,
    load_documents,
    load_file,
)
from enterprise_ai_support_agent.rag.prompts import (
    PROMPT_TEMPLATE_VERSION,
    SYSTEM_PROMPT_V1,
    GroundingConfig,
    build_support_prompt,
    format_context,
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

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_ENCODING_NAME",
    "DEFAULT_PERSIST_DIRECTORY",
    "PROMPT_TEMPLATE_VERSION",
    "SAMPLE_EVALUATION_CASES",
    "SUPPORTED_EXTENSIONS",
    "SYSTEM_PROMPT_V1",
    "ChunkingConfig",
    "ChunkingReport",
    "EmbeddingConfig",
    "GroundingConfig",
    "LLMConfig",
    "OllamaChatClient",
    "OpenAIChatClient",
    "RetrievalCase",
    "RetrievalEvaluationReport",
    "TokenizationSummary",
    "VectorStoreConfig",
    "build_chat_client",
    "build_embeddings",
    "build_metadata_filter",
    "build_support_prompt",
    "build_text_splitter",
    "chunk_documents",
    "count_tokens",
    "decode_tokens",
    "embed_texts",
    "encode_text",
    "evaluate_retrieval",
    "format_context",
    "get_encoding",
    "index_documents",
    "inspect_tokenization",
    "load_documents",
    "load_file",
    "load_vectorstore",
    "query_vectorstore",
    "sanitize_metadata",
    "summarize_chunks",
]
