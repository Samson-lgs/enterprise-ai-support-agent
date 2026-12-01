"""Tests for LangChain document loading, tiktoken tokenization, and chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from enterprise_ai_support_agent.rag import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingConfig,
    chunk_documents,
    count_tokens,
    decode_tokens,
    encode_text,
    inspect_tokenization,
    load_documents,
    load_file,
    summarize_chunks,
)
from enterprise_ai_support_agent.rag.cli import main as cli_main

SAMPLE_DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def test_tokenization_round_trip_and_inspection() -> None:
    sample = "Enterprise SSO relies on SAML 2.0 and hardware FIDO2 keys."
    tokens = encode_text(sample)
    assert len(tokens) == count_tokens(sample)
    assert decode_tokens(tokens) == sample

    summary = inspect_tokenization(sample, preview_limit=5)
    assert summary.encoding_name == "cl100k_base"
    assert summary.token_count == len(tokens)
    assert summary.char_count == len(sample)
    assert len(summary.sample_tokens) == 5


def test_chunking_config_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        ChunkingConfig(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="non-negative"):
        ChunkingConfig(chunk_size=500, chunk_overlap=-1)

    with pytest.raises(ValueError, match="strictly smaller"):
        ChunkingConfig(chunk_size=100, chunk_overlap=100)


def test_load_sample_pdf_and_markdown() -> None:
    pdf_docs = load_file(SAMPLE_DOCS_DIR / "it_support_handbook.pdf")
    assert len(pdf_docs) == 3
    assert all(doc.metadata["doc_type"] == "pdf" for doc in pdf_docs)
    assert "Okta" in pdf_docs[0].page_content

    md_docs = load_file(SAMPLE_DOCS_DIR / "product_faq.md")
    assert len(md_docs) == 1
    assert md_docs[0].metadata["doc_type"] == "md"
    assert "NovaCloud" in md_docs[0].page_content

    all_docs = load_documents(SAMPLE_DOCS_DIR)
    assert len(all_docs) == 4


def test_chunk_sample_documents_respects_500_token_budget() -> None:
    docs = load_documents(SAMPLE_DOCS_DIR)
    config = ChunkingConfig(
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )
    chunks = chunk_documents(docs, config=config)

    assert len(chunks) > len(docs)
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["encoding_name"] == "cl100k_base"
        assert 1 <= chunk.metadata["token_count"] <= DEFAULT_CHUNK_SIZE
        assert count_tokens(chunk.page_content) <= DEFAULT_CHUNK_SIZE

    report = summarize_chunks(chunks)
    assert report.total_chunks == len(chunks)
    assert report.max_tokens <= DEFAULT_CHUNK_SIZE
    assert set(report.sources) == {"it_support_handbook.pdf", "product_faq.md"}


def test_chunk_overlap_preserves_context_between_adjacent_chunks() -> None:
    # Build a single multi-sentence document exceeding 500 tokens to observe overlap cleanly.
    sentences = [
        f"Policy rule {i}: All enterprise support tickets must log diagnostic telemetry and escalation state."
        for i in range(1, 90)
    ]
    md_text = "\n\n".join(sentences)
    from langchain_core.documents import Document

    doc = Document(page_content=md_text, metadata={"source": "synthetic.md", "file_name": "synthetic.md"})
    chunks = chunk_documents([doc], config=ChunkingConfig(chunk_size=500, chunk_overlap=50))

    assert len(chunks) >= 3
    tail = chunks[0].page_content
    head = chunks[1].page_content
    # RecursiveCharacterTextSplitter carries over trailing sentences/paragraphs
    # up to chunk_overlap tokens (50); verify shared boundary text and token budget.
    max_char_overlap = max(
        (k for k in range(1, min(len(tail), len(head)) + 1) if tail[-k:] == head[:k]),
        default=0,
    )
    assert max_char_overlap > 0
    overlap_tokens = count_tokens(head[:max_char_overlap])
    assert 20 <= overlap_tokens <= DEFAULT_CHUNK_OVERLAP


def test_unsupported_file_extension_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.csv"
    bad_file.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_file(bad_file)


def test_cli_demo_runs_on_sample_docs(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli_main(["--source", str(SAMPLE_DOCS_DIR), "--preview", "2"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Chunking summary (cl100k_base)" in captured.out
    assert "it_support_handbook.pdf" in captured.out
    assert "product_faq.md" in captured.out
