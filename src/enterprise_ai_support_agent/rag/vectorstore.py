"""ChromaDB persistence and metadata-filtered retrieval helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

DEFAULT_COLLECTION_NAME = "enterprise_support_docs"
DEFAULT_PERSIST_DIRECTORY = Path("data/chroma_db")

MetadataValue = str | int | float | bool


@dataclass(frozen=True)
class VectorStoreConfig:
    """Configuration for local persistent ChromaDB storage."""

    persist_directory: Path = DEFAULT_PERSIST_DIRECTORY
    collection_name: str = DEFAULT_COLLECTION_NAME

    def __post_init__(self) -> None:
        if not self.collection_name.strip():
            raise ValueError("collection_name must be non-empty")


def sanitize_metadata(
    metadata: dict[str, object],
    fallback_index: int = 0,
) -> dict[str, MetadataValue]:
    """Normalize metadata to Chroma-compatible primitives with required retrieval keys."""
    clean: dict[str, MetadataValue] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif isinstance(value, Path):
            clean[key] = str(value)
        else:
            clean[key] = str(value)

    raw_source = clean.get("file_name") or clean.get("source") or "unknown"
    source_filename = Path(str(raw_source)).name
    clean["source_filename"] = source_filename
    clean.setdefault("file_name", source_filename)
    clean.setdefault("section", "General")
    clean.setdefault("chunk_id", f"{source_filename}::c{fallback_index}")
    return clean


def build_metadata_filter(
    *,
    source_filename: str | None = None,
    section: str | None = None,
    doc_type: str | None = None,
    chunk_id: str | None = None,
) -> dict[str, object] | None:
    """Construct a ChromaDB metadata `where` filter from optional retrieval criteria."""
    clauses: list[dict[str, MetadataValue]] = []
    if source_filename is not None:
        clauses.append({"source_filename": source_filename})
    if section is not None:
        clauses.append({"section": section})
    if doc_type is not None:
        clauses.append({"doc_type": doc_type})
    if chunk_id is not None:
        clauses.append({"chunk_id": chunk_id})

    if not clauses:
        return None
    if len(clauses) == 1:
        return dict(clauses[0])
    return {"$and": clauses}


def load_vectorstore(
    embedding_function: Embeddings,
    config: VectorStoreConfig | None = None,
) -> Chroma:
    """Open an existing (or initialize a new) persistent ChromaDB collection."""
    cfg = config or VectorStoreConfig()
    persist_dir = Path(cfg.persist_directory)
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=cfg.collection_name,
        embedding_function=embedding_function,
        persist_directory=str(persist_dir),
    )


def index_documents(
    chunks: Sequence[Document],
    embedding_function: Embeddings,
    config: VectorStoreConfig | None = None,
    reset_collection: bool = False,
) -> Chroma:
    """Persist chunked documents and their embeddings into ChromaDB by chunk_id."""
    cfg = config or VectorStoreConfig()
    vectorstore = load_vectorstore(embedding_function=embedding_function, config=cfg)

    if reset_collection:
        vectorstore.reset_collection()

    if not chunks:
        return vectorstore

    prepared_docs: list[Document] = []
    ids: list[str] = []
    for idx, chunk in enumerate(chunks):
        metadata = sanitize_metadata(dict(chunk.metadata), fallback_index=idx)
        chunk_id = str(metadata["chunk_id"])
        ids.append(chunk_id)
        prepared_docs.append(Document(page_content=chunk.page_content, metadata=metadata))

    vectorstore.add_documents(documents=prepared_docs, ids=ids)
    return vectorstore


def query_vectorstore(
    vectorstore: Chroma,
    query: str,
    *,
    k: int = 4,
    source_filename: str | None = None,
    section: str | None = None,
    doc_type: str | None = None,
    chunk_id: str | None = None,
) -> list[tuple[Document, float]]:
    """Run similarity search with optional ChromaDB metadata filtering."""
    if not query.strip():
        raise ValueError("query must be non-empty")
    if k <= 0:
        raise ValueError("k must be a positive integer")

    where_filter = build_metadata_filter(
        source_filename=source_filename,
        section=section,
        doc_type=doc_type,
        chunk_id=chunk_id,
    )
    # Keep the original vector distance on returned passages for API consumers.
    candidates = vectorstore.similarity_search_with_score(
        query=query, k=max(k, min(64, k * 4)), filter=where_filter
    )
    terms = set(re.findall(r"[\w-]+", query.casefold()))
    unique = {}
    for doc, distance in candidates:
        key = (doc.metadata.get("source_filename"), " ".join(doc.page_content.split()))
        unique.setdefault(key, (doc, distance))
    pool = list(unique.values())

    def lexical(index):
        doc = pool[index][0]
        title = str(doc.metadata.get("section", "")).casefold()
        words = set(re.findall(r"[\w-]+", doc.page_content.casefold()))
        return len(terms & words) + 2 * len(terms & set(re.findall(r"[\w-]+", title)))

    ranked = sorted(range(len(pool)), key=lexical, reverse=True)
    boosts = {i: 1 / (20 + rank) for rank, i in enumerate(ranked) if lexical(i)}
    order = sorted(range(len(pool)), key=lambda i: 1 / (20 + i) + boosts.get(i, 0), reverse=True)
    return [pool[i] for i in order[:k]]

