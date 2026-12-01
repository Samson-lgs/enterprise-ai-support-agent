"""CLI demo for inspecting enterprise document loading, tokenization, and chunking."""

from __future__ import annotations

import argparse
from pathlib import Path

from enterprise_ai_support_agent.rag.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingConfig,
    chunk_documents,
    summarize_chunks,
)
from enterprise_ai_support_agent.rag.loaders import load_documents
from enterprise_ai_support_agent.rag.tokenizer import (
    DEFAULT_ENCODING_NAME,
    encode_text,
    inspect_tokenization,
)


def _find_overlap_tokens(
    first_text: str,
    second_text: str,
    encoding_name: str,
    max_chars: int = 1200,
) -> int:
    """Measure the overlapping suffix/prefix text in tokens between two chunks."""
    tail = first_text[-max_chars:]
    head = second_text[:max_chars]
    limit = min(len(tail), len(head))
    for char_len in range(limit, 0, -1):
        if tail[-char_len:] == head[:char_len]:
            return len(encode_text(head[:char_len], encoding_name=encoding_name))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load enterprise docs, inspect tiktoken tokenization, and chunk them."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/sample_docs"),
        help="Path to a document file or directory (default: data/sample_docs).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Target max tokens per chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Token overlap between adjacent chunks (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--encoding",
        default=DEFAULT_ENCODING_NAME,
        help=f"tiktoken encoding name (default: {DEFAULT_ENCODING_NAME}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name to resolve tiktoken encoding (overrides --encoding).",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=4,
        help="Number of chunks to preview in output (default: 4).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ChunkingConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        encoding_name=args.encoding,
        model_name=args.model,
    )

    documents = load_documents(args.source)
    print(f"Loaded {len(documents)} document section(s) from {args.source}")

    if documents:
        tok_summary = inspect_tokenization(
            documents[0].page_content,
            encoding_name=config.encoding_name,
            model_name=config.model_name,
            preview_limit=8,
        )
        print(
            f"Sample tokenization ({tok_summary.encoding_name}): "
            f"{tok_summary.char_count} chars -> {tok_summary.token_count} tokens "
            f"({tok_summary.chars_per_token} chars/token)"
        )
        print(f"First tokens: {tok_summary.sample_tokens}")

    chunks = chunk_documents(documents, config=config)
    report = summarize_chunks(
        chunks,
        encoding_name=config.encoding_name,
        model_name=config.model_name,
    )
    print(
        f"\nChunking summary ({report.encoding_name}): "
        f"chunks={report.total_chunks}, total_tokens={report.total_tokens}, "
        f"min={report.min_tokens}, max={report.max_tokens}, avg={report.avg_tokens}"
    )
    print(f"Sources: {', '.join(report.sources)}")

    for chunk in chunks[: max(args.preview, 0)]:
        idx = chunk.metadata["chunk_index"]
        file_name = chunk.metadata.get("file_name", "unknown")
        page = chunk.metadata.get("page")
        page_label = f" page={page}" if page is not None else ""
        tokens = chunk.metadata["token_count"]
        snippet = chunk.page_content.replace("\n", " ")[:110]
        print(f"\n[Chunk {idx}] {file_name}{page_label} | tokens={tokens}")
        print(f"  {snippet}...")

    if len(chunks) >= 2:
        for i in range(len(chunks) - 1):
            curr, nxt = chunks[i], chunks[i + 1]
            same_doc = (
                curr.metadata.get("source") == nxt.metadata.get("source")
                and curr.metadata.get("page") == nxt.metadata.get("page")
            )
            if same_doc:
                overlap = _find_overlap_tokens(
                    curr.page_content,
                    nxt.page_content,
                    encoding_name=report.encoding_name,
                )
                print(
                    f"\nObserved token overlap between chunk {i} and chunk {i + 1} "
                    f"({curr.metadata.get('file_name')}): {overlap} tokens"
                )
                break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
