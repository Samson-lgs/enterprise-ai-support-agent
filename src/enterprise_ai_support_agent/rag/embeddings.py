"""Local Hugging Face embedding helpers for zero-cost vector indexing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for local SentenceTransformers embeddings."""

    model_name: str = DEFAULT_EMBEDDING_MODEL
    device: str = "cpu"
    normalize_embeddings: bool = True
    batch_size: int = 32

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must be non-empty")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")


def build_embeddings(config: EmbeddingConfig | None = None) -> HuggingFaceEmbeddings:
    """Create a local HuggingFaceEmbeddings instance."""
    cfg = config or EmbeddingConfig()
    return HuggingFaceEmbeddings(
        model_name=cfg.model_name,
        model_kwargs={"device": cfg.device},
        encode_kwargs={
            "normalize_embeddings": cfg.normalize_embeddings,
            "batch_size": cfg.batch_size,
        },
    )


def embed_texts(
    texts: Sequence[str],
    config: EmbeddingConfig | None = None,
) -> list[list[float]]:
    """Embed a sequence of text strings locally without external API calls."""
    if not texts:
        return []
    embeddings = build_embeddings(config)
    return embeddings.embed_documents(list(texts))
