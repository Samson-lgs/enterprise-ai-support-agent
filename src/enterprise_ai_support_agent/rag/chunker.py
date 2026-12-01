"""Token-aware document chunking using LangChain and tiktoken."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from enterprise_ai_support_agent.rag.tokenizer import (
    DEFAULT_ENCODING_NAME,
    count_tokens,
    get_encoding,
)

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50

_MARKDOWN_HEADING_RE = re.compile(r"(?m)^#{1,3}\s+(.+?)\s*$")
_PAGE_HEADING_RE = re.compile(r"(?m)^Page\s+\d+:\s*(.+?)\s*$")
_NUMBERED_HEADING_RE = re.compile(r"(?m)^(\d+(?:\.\d+)?\.\s+[A-Z][^\n]{2,80})\s*$")


def _extract_section(
    text: str,
    metadata: dict[str, object],
    previous_section: str | None = None,
) -> str:
    """Infer a concise section title from chunk headings or prior document context."""
    if "section" in metadata and str(metadata["section"]).strip():
        return str(metadata["section"]).strip()

    for pattern in (_MARKDOWN_HEADING_RE, _PAGE_HEADING_RE, _NUMBERED_HEADING_RE):
        match = pattern.search(text)
        if match:
            return match.group(1).strip()

    if previous_section:
        return previous_section

    page = metadata.get("page")
    if isinstance(page, int):
        return f"Page {page + 1}"
    return "General"


def _build_chunk_id(metadata: dict[str, object], chunk_index: int) -> str:
    """Build a deterministic, human-readable chunk identifier."""
    raw_name = metadata.get("file_name") or metadata.get("source") or "document"
    file_name = Path(str(raw_name)).name
    page = metadata.get("page")
    if isinstance(page, int):
        return f"{file_name}::p{page}::c{chunk_index}"
    return f"{file_name}::c{chunk_index}"


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for tiktoken-controlled recursive text splitting."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    encoding_name: str = DEFAULT_ENCODING_NAME
    model_name: str | None = None
    separators: list[str] | None = None
    add_start_index: bool = True

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")


@dataclass(frozen=True)
class ChunkingReport:
    """Aggregate statistics across a list of chunked Documents."""

    total_chunks: int
    total_tokens: int
    min_tokens: int
    max_tokens: int
    avg_tokens: float
    encoding_name: str
    sources: list[str]


def build_text_splitter(
    config: ChunkingConfig | None = None,
) -> RecursiveCharacterTextSplitter:
    """Construct a RecursiveCharacterTextSplitter configured with tiktoken."""
    cfg = config or ChunkingConfig()
    encoding = get_encoding(encoding_name=cfg.encoding_name, model_name=cfg.model_name)

    kwargs: dict[str, object] = {
        "encoding_name": encoding.name,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "add_start_index": cfg.add_start_index,
    }
    if cfg.separators is not None:
        kwargs["separators"] = cfg.separators

    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(**kwargs)


def chunk_documents(
    documents: Sequence[Document],
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """Split documents into token-bounded chunks and attach token-count metadata."""
    cfg = config or ChunkingConfig()
    if not documents:
        return []

    encoding = get_encoding(encoding_name=cfg.encoding_name, model_name=cfg.model_name)
    splitter = build_text_splitter(cfg)
    raw_chunks = splitter.split_documents(list(documents))

    enriched_chunks: list[Document] = []
    last_section_by_source: dict[str, str] = {}
    for idx, chunk in enumerate(raw_chunks):
        token_count = count_tokens(chunk.page_content, encoding_name=encoding.name)
        metadata = dict(chunk.metadata)
        source_key = str(metadata.get("file_name") or metadata.get("source") or "document")
        section = _extract_section(
            chunk.page_content,
            metadata,
            previous_section=last_section_by_source.get(source_key),
        )
        last_section_by_source[source_key] = section

        metadata["chunk_index"] = idx
        metadata["chunk_id"] = _build_chunk_id(metadata, idx)
        metadata["section"] = section
        metadata["token_count"] = token_count
        metadata["encoding_name"] = encoding.name
        enriched_chunks.append(Document(page_content=chunk.page_content, metadata=metadata))

    return enriched_chunks


def summarize_chunks(
    chunks: Sequence[Document],
    encoding_name: str = DEFAULT_ENCODING_NAME,
    model_name: str | None = None,
) -> ChunkingReport:
    """Compute token distribution statistics across generated chunks."""
    encoding = get_encoding(encoding_name=encoding_name, model_name=model_name)
    if not chunks:
        return ChunkingReport(
            total_chunks=0,
            total_tokens=0,
            min_tokens=0,
            max_tokens=0,
            avg_tokens=0.0,
            encoding_name=encoding.name,
            sources=[],
        )

    token_counts = [
        int(chunk.metadata["token_count"])
        if "token_count" in chunk.metadata
        else count_tokens(chunk.page_content, encoding_name=encoding.name)
        for chunk in chunks
    ]
    sources = sorted(
        {str(chunk.metadata.get("file_name") or chunk.metadata.get("source", "unknown")) for chunk in chunks}
    )

    total_tokens = sum(token_counts)
    return ChunkingReport(
        total_chunks=len(chunks),
        total_tokens=total_tokens,
        min_tokens=min(token_counts),
        max_tokens=max(token_counts),
        avg_tokens=round(total_tokens / len(chunks), 2),
        encoding_name=encoding.name,
        sources=sources,
    )
