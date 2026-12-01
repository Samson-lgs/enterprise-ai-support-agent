"""CLI for indexing document chunks into ChromaDB and running filtered retrieval."""

from __future__ import annotations

import argparse
from pathlib import Path

from enterprise_ai_support_agent.rag.chunker import ChunkingConfig, chunk_documents
from enterprise_ai_support_agent.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingConfig,
    build_embeddings,
)
from enterprise_ai_support_agent.rag.loaders import load_documents
from enterprise_ai_support_agent.rag.vectorstore import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    VectorStoreConfig,
    index_documents,
    load_vectorstore,
    query_vectorstore,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Embed enterprise chunks locally with Hugging Face and persist/query in ChromaDB."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/sample_docs"),
        help="Document file or directory to index (default: data/sample_docs).",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=DEFAULT_PERSIST_DIRECTORY,
        help=f"ChromaDB persistence directory (default: {DEFAULT_PERSIST_DIRECTORY}).",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION_NAME,
        help=f"ChromaDB collection name (default: {DEFAULT_COLLECTION_NAME}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"Hugging Face embedding model (default: {DEFAULT_EMBEDDING_MODEL}).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for SentenceTransformers inference (default: cpu).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset the ChromaDB collection before indexing.",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip indexing and query an existing persisted ChromaDB collection.",
    )
    parser.add_argument(
        "--query",
        default="How do I reset Okta MFA if an employee loses their YubiKey?",
        help="Query string to test retrieval against the persisted collection.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of top matching chunks to return (default: 3).",
    )
    parser.add_argument(
        "--filter-file",
        default=None,
        help="Optional source_filename filter (e.g. it_support_handbook.pdf).",
    )
    parser.add_argument(
        "--filter-section",
        default=None,
        help="Optional exact section metadata filter.",
    )
    parser.add_argument(
        "--filter-chunk-id",
        default=None,
        help="Optional exact chunk_id metadata filter.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    embed_cfg = EmbeddingConfig(model_name=args.model, device=args.device)
    store_cfg = VectorStoreConfig(
        persist_directory=args.persist_dir,
        collection_name=args.collection,
    )
    embeddings = build_embeddings(embed_cfg)

    if args.skip_index:
        vectorstore = load_vectorstore(embeddings, config=store_cfg)
    else:
        docs = load_documents(args.source)
        chunks = chunk_documents(docs, config=ChunkingConfig())
        vectorstore = index_documents(
            chunks,
            embedding_function=embeddings,
            config=store_cfg,
            reset_collection=args.reset,
        )
        print(
            f"Indexed {len(chunks)} chunks into ChromaDB collection '{store_cfg.collection_name}' "
            f"at {store_cfg.persist_directory} using {embed_cfg.model_name}"
        )

    total_count = vectorstore._collection.count()
    print(f"Collection '{store_cfg.collection_name}' total stored vectors: {total_count}")

    if args.query:
        results = query_vectorstore(
            vectorstore,
            args.query,
            k=args.k,
            source_filename=args.filter_file,
            section=args.filter_section,
            chunk_id=args.filter_chunk_id,
        )
        print(f"\nQuery: {args.query}")
        if args.filter_file or args.filter_section or args.filter_chunk_id:
            print(
                f"Filters: source_filename={args.filter_file}, "
                f"section={args.filter_section}, chunk_id={args.filter_chunk_id}"
            )
        for rank, (doc, score) in enumerate(results, start=1):
            snippet = doc.page_content.replace("\n", " ")[:110]
            print(
                f"  {rank}. score={score:.4f} | chunk_id={doc.metadata.get('chunk_id')} | "
                f"file={doc.metadata.get('source_filename')} | section={doc.metadata.get('section')}"
            )
            print(f"     {snippet}...")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
