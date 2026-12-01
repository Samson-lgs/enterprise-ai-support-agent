"""Document loading utilities backed by LangChain loaders."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

LoaderFactory = Callable[[Path], list[Document]]


def _load_pdf(path: Path) -> list[Document]:
    return PyPDFLoader(str(path)).load()


def _load_markdown(path: Path) -> list[Document]:
    return TextLoader(str(path), encoding="utf-8").load()


LOADER_BY_SUFFIX: dict[str, LoaderFactory] = {
    ".pdf": _load_pdf,
    ".md": _load_markdown,
    ".markdown": _load_markdown,
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(LOADER_BY_SUFFIX)


def _enrich_metadata(doc: Document, path: Path) -> Document:
    """Normalize source metadata so downstream chunk inspection is consistent."""
    metadata = dict(doc.metadata)
    metadata["source"] = str(path)
    metadata["file_name"] = path.name
    metadata["doc_type"] = path.suffix.lstrip(".").lower()
    return Document(page_content=doc.page_content, metadata=metadata)


def load_file(path: Path | str) -> list[Document]:
    """Load a single supported PDF or Markdown file into LangChain Documents."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Document file not found: {file_path}")

    suffix = file_path.suffix.lower()
    loader = LOADER_BY_SUFFIX.get(suffix)
    if loader is None:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file extension '{suffix}' for {file_path}. "
            f"Supported extensions: {supported}"
        )

    docs = loader(file_path)
    return [_enrich_metadata(doc, file_path) for doc in docs]


def load_documents(
    source: Path | str,
    extensions: frozenset[str] = SUPPORTED_EXTENSIONS,
) -> list[Document]:
    """Load all supported enterprise documents from a file or directory."""
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"Source path not found: {source_path}")

    if source_path.is_file():
        return load_file(source_path)

    normalized_exts = {ext.lower() for ext in extensions}
    unknown_exts = normalized_exts - SUPPORTED_EXTENSIONS
    if unknown_exts:
        raise ValueError(f"Unsupported extensions requested: {sorted(unknown_exts)}")

    candidate_files = sorted(
        path
        for path in source_path.rglob("*")
        if path.is_file() and path.suffix.lower() in normalized_exts
    )
    if not candidate_files:
        raise FileNotFoundError(
            f"No supported documents ({', '.join(sorted(normalized_exts))}) found under {source_path}"
        )

    documents: list[Document] = []
    for file_path in candidate_files:
        documents.extend(load_file(file_path))
    return documents
