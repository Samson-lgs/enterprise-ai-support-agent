"""FastAPI application for RAG ingestion and retrieval endpoints."""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, Request
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rag_core import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EmbeddingConfig,
    VectorStoreConfig,
    build_embeddings,
    chunk_documents,
    load_vectorstore,
    query_vectorstore,
)
from services.rag_service.retries import RetryingEmbeddings

EmbeddingFactory = Callable[[], Embeddings]
VectorStoreFactory = Callable[[Embeddings, VectorStoreConfig], Chroma]


class APIModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )


class IngestDocument(APIModel):
    source_filename: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1, max_length=100_000)
    section: str | None = Field(default=None, max_length=256)

    @field_validator("source_filename")
    @classmethod
    def require_filename_not_path(cls, value: str) -> str:
        if "/" in value or "\\" in value:
            raise ValueError("source_filename must be a file name, not a path")
        return value


class IngestRequest(APIModel):
    documents: list[IngestDocument] = Field(min_length=1, max_length=20)
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, ge=1, le=2000)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=0, le=500)

    @model_validator(mode="after")
    def validate_request(self) -> IngestRequest:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        pages_by_file: dict[str, set[str]] = {}
        for document in self.documents:
            name = document.source_filename.casefold()
            section = document.section or ""
            page = ""
            if name.endswith(".pdf") and re.fullmatch(r"Page [1-9][0-9]*", section):
                page = section
            seen = pages_by_file.setdefault(name, set())
            if seen and (not page or "" in seen or page in seen):
                raise ValueError("Repeated filenames require distinct PDF page numbers")
            seen.add(page)
        return self


class IngestResponse(APIModel):
    status: Literal["ok"]
    documents_ingested: int = Field(ge=1)
    chunks_indexed: int = Field(ge=1)


class RetrieveRequest(APIModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=4, ge=1, le=20)
    source_filename: str | None = Field(default=None, min_length=1, max_length=255)
    section: str | None = Field(default=None, min_length=1, max_length=256)
    doc_type: str | None = Field(default=None, min_length=1, max_length=32)


class RetrievalResult(APIModel):
    content: str
    source_filename: str
    section: str
    chunk_id: str
    score: float


class RetrieveResponse(APIModel):
    results: list[RetrievalResult]


class HealthResponse(APIModel):
    service: Literal["rag_service"]
    status: Literal["ok"]
    vector_store_ready: bool


def create_app(
    *,
    embedding_factory: EmbeddingFactory | None = None,
    vectorstore_factory: VectorStoreFactory | None = None,
) -> FastAPI:
    create_embeddings = embedding_factory or (
        lambda: RetryingEmbeddings(build_embeddings(EmbeddingConfig()))
    )
    create_vectorstore = vectorstore_factory or (
        lambda embeddings, config: load_vectorstore(embeddings, config)
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        embeddings = create_embeddings()
        application.state.embeddings = embeddings
        application.state.vectorstore = create_vectorstore(
            embeddings,
            VectorStoreConfig(),
        )
        try:
            yield
        finally:
            application.state.vectorstore = None
            application.state.embeddings = None

    service = FastAPI(
        title="Enterprise Support RAG Service",
        description="Independent HTTP service for knowledge-base ingestion and retrieval.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @service.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        started_at = perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time"] = f"{perf_counter() - started_at:.6f}"
        return response

    @service.get("/health", response_model=HealthResponse, tags=["health"])
    def health(request: Request) -> HealthResponse:
        """Return readiness status for the RAG service."""
        return HealthResponse(
            service="rag_service",
            status="ok",
            vector_store_ready=request.app.state.vectorstore is not None,
        )

    @service.post("/ingest", response_model=IngestResponse, tags=["documents"])
    def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
        """Chunk and persist text documents in the configured ChromaDB collection."""
        documents: list[Document] = []
        for item in payload.documents:
            metadata: dict[str, str] = {
                "source": item.source_filename,
                "file_name": item.source_filename,
                "source_filename": item.source_filename,
                "doc_type": Path(item.source_filename).suffix.lstrip(".").lower()
                or "text",
            }
            if item.section is not None:
                metadata["section"] = item.section
            documents.append(Document(page_content=item.content, metadata=metadata))
        chunks = chunk_documents(
            documents,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
        vectorstore: Chroma = request.app.state.vectorstore
        vectorstore.add_documents(
            documents=chunks,
            ids=[str(chunk.metadata["chunk_id"]) for chunk in chunks],
        )
        return IngestResponse(
            status="ok",
            documents_ingested=len(documents),
            chunks_indexed=len(chunks),
        )

    @service.post("/retrieve", response_model=RetrieveResponse, tags=["retrieval"])
    def retrieve(payload: RetrieveRequest, request: Request) -> RetrieveResponse:
        """Return relevant chunks, optionally filtered by stored metadata."""
        vectorstore: Chroma = request.app.state.vectorstore
        matches = query_vectorstore(
            vectorstore,
            payload.query,
            k=payload.k,
            source_filename=payload.source_filename,
            section=payload.section,
            doc_type=payload.doc_type,
        )
        results = [
            RetrievalResult(
                content=document.page_content,
                source_filename=str(
                    document.metadata.get("source_filename", "unknown")
                ),
                section=str(document.metadata.get("section", "General")),
                chunk_id=str(document.metadata.get("chunk_id", "unknown")),
                score=float(score),
            )
            for document, score in matches
        ]
        return RetrieveResponse(results=results)

    from services.access import install_access
    install_access(service, rag=True)
    return service


app = create_app()


