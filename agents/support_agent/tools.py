"""RAG tools exposed to the Google ADK support agent."""

from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma

from rag_core import (
    EmbeddingConfig,
    VectorStoreConfig,
    build_embeddings,
    load_vectorstore,
    query_vectorstore,
)


@lru_cache(maxsize=1)
def _get_vectorstore() -> Chroma:
    embeddings = build_embeddings(EmbeddingConfig())
    return load_vectorstore(embeddings, VectorStoreConfig())


def search_knowledge_base(query: str, k: int = 4) -> dict[str, object]:
    """Search the enterprise support knowledge base.

    Args:
        query: The user's question or search phrase.
        k: Maximum number of relevant document chunks to return.

    Returns:
        Retrieved text and source metadata, or an explicit no-results message.
    """
    results = query_vectorstore(_get_vectorstore(), query, k=k)
    if not results:
        return {
            "results": [],
            "message": "No relevant knowledge-base context was found.",
        }

    documents: list[dict[str, str]] = []
    for document, _score in results:
        metadata = document.metadata
        documents.append(
            {
                "content": document.page_content,
                "source_filename": str(
                    metadata.get("source_filename", metadata.get("file_name", "unknown"))
                ),
                "section": str(metadata.get("section", "General")),
                "chunk_id": str(metadata.get("chunk_id", "unknown")),
            }
        )
    return {"results": documents}
