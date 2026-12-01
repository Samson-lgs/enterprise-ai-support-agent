"""CLI for evaluating context recall and retrieval latency."""

from __future__ import annotations

import argparse
from pathlib import Path

from enterprise_ai_support_agent.rag.embeddings import EmbeddingConfig, build_embeddings
from enterprise_ai_support_agent.rag.evaluation import evaluate_retrieval
from enterprise_ai_support_agent.rag.vectorstore import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    VectorStoreConfig,
    load_vectorstore,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate sample retrieval questions against the persisted ChromaDB index."
    )
    parser.add_argument("--persist-dir", type=Path, default=DEFAULT_PERSIST_DIRECTORY)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--k", type=int, default=3, help="Number of chunks retrieved per question.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    embeddings = build_embeddings(EmbeddingConfig())
    store = load_vectorstore(
        embeddings,
        VectorStoreConfig(
            persist_directory=args.persist_dir,
            collection_name=args.collection,
        ),
    )
    report = evaluate_retrieval(store, k=args.k)

    print(
        f"Context Recall@{report.k}: {report.context_recall:.1%} "
        f"({report.relevant_chunks_retrieved}/{report.total_relevant_chunks})"
    )
    print(f"p95 retrieval latency: {report.p95_latency_ms:.2f} ms")
    for result in report.case_results:
        hit = set(result.relevant_chunk_ids).issubset(result.retrieved_chunk_ids)
        status = "HIT" if hit else "MISS"
        print(
            f"{status} | expected={','.join(result.relevant_chunk_ids)} | "
            f"retrieved={','.join(result.retrieved_chunk_ids)} | {result.question}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
