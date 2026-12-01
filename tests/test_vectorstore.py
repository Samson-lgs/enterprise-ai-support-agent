"""Tests for chunk metadata, ChromaDB persistence, and filtered retrieval."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from enterprise_ai_support_agent.rag import (
    ChunkingConfig,
    EmbeddingConfig,
    RetrievalCase,
    VectorStoreConfig,
    build_metadata_filter,
    chunk_documents,
    evaluate_retrieval,
    index_documents,
    load_documents,
    load_vectorstore,
    query_vectorstore,
    sanitize_metadata,
)

SAMPLE_DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


class DeterministicHashEmbeddings(Embeddings):
    """Fast local bag-of-words hash embedder for deterministic unit tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in text.lower().split():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_chunk_metadata_includes_section_and_chunk_id() -> None:
    docs = load_documents(SAMPLE_DOCS_DIR)
    chunks = chunk_documents(docs, config=ChunkingConfig())

    assert chunks
    seen_ids: set[str] = set()
    for chunk in chunks:
        chunk_id = chunk.metadata["chunk_id"]
        assert isinstance(chunk_id, str)
        assert chunk_id not in seen_ids
        seen_ids.add(chunk_id)
        assert chunk.metadata["section"]
        assert chunk.metadata["file_name"] in {"it_support_handbook.pdf", "product_faq.md"}


def test_sanitize_metadata_and_filter_builder() -> None:
    clean = sanitize_metadata(
        {"source": Path("/tmp/faq.md"), "empty": None, "page": 2, "section": "Billing"},
        fallback_index=5,
    )
    assert clean["source_filename"] == "faq.md"
    assert clean["file_name"] == "faq.md"
    assert clean["section"] == "Billing"
    assert clean["chunk_id"] == "faq.md::c5"
    assert "empty" not in clean

    assert build_metadata_filter() is None
    assert build_metadata_filter(source_filename="product_faq.md") == {
        "source_filename": "product_faq.md"
    }
    assert build_metadata_filter(
        source_filename="it_support_handbook.pdf",
        section="Page 2",
    ) == {
        "$and": [
            {"source_filename": "it_support_handbook.pdf"},
            {"section": "Page 2"},
        ]
    }


def test_chromadb_persistence_and_filtered_retrieval(tmp_path: Path) -> None:
    docs = load_documents(SAMPLE_DOCS_DIR)
    chunks = chunk_documents(docs, config=ChunkingConfig())
    embeddings = DeterministicHashEmbeddings()
    store_cfg = VectorStoreConfig(
        persist_directory=tmp_path / "chroma_db",
        collection_name="test_support_docs",
    )

    store = index_documents(
        chunks,
        embedding_function=embeddings,
        config=store_cfg,
        reset_collection=True,
    )
    assert store._collection.count() == len(chunks)

    # Re-indexing same chunk IDs should upsert rather than duplicate.
    index_documents(chunks, embedding_function=embeddings, config=store_cfg)
    assert store._collection.count() == len(chunks)

    # Re-open persisted DB from disk and run metadata-filtered queries.
    reopened = load_vectorstore(embedding_function=embeddings, config=store_cfg)
    assert reopened._collection.count() == len(chunks)

    pdf_results = query_vectorstore(
        reopened,
        "Okta MFA YubiKey bypass code reset",
        k=3,
        source_filename="it_support_handbook.pdf",
    )
    assert pdf_results
    assert all(doc.metadata["source_filename"] == "it_support_handbook.pdf" for doc, _ in pdf_results)

    target_chunk = chunks[-1]
    exact_results = query_vectorstore(
        reopened,
        "SLA billing burst quota",
        k=2,
        chunk_id=str(target_chunk.metadata["chunk_id"]),
    )
    assert len(exact_results) == 1
    assert exact_results[0][0].metadata["chunk_id"] == target_chunk.metadata["chunk_id"]


def test_embedding_and_store_config_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        EmbeddingConfig(model_name="  ")
    with pytest.raises(ValueError, match="positive"):
        EmbeddingConfig(batch_size=0)
    with pytest.raises(ValueError, match="non-empty"):
        VectorStoreConfig(collection_name="")


def test_retrieval_evaluation_measures_relevant_chunk_recall(tmp_path: Path) -> None:
    docs = [
        Document(
            page_content="identity recovery",
            metadata={"chunk_id": "identity::c0"},
        ),
        Document(
            page_content="webhook retries",
            metadata={"chunk_id": "webhooks::c1"},
        ),
    ]
    embeddings = DeterministicHashEmbeddings()
    store_cfg = VectorStoreConfig(
        persist_directory=tmp_path / "evaluation-test-chroma",
        collection_name="test_retrieval_evaluation",
    )
    store = index_documents(
        docs,
        embedding_function=embeddings,
        config=store_cfg,
        reset_collection=True,
    )
    report = evaluate_retrieval(
        store,
        cases=(
            RetrievalCase("identity recovery", ("identity::c0",)),
            RetrievalCase("webhook retries", ("webhooks::c1",)),
        ),
        k=2,
    )

    assert report.context_recall == 1.0
    assert report.relevant_chunks_retrieved == 2
    assert report.total_relevant_chunks == 2
    assert report.p95_latency_ms >= 0
