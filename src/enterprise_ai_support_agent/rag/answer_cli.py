"""CLI for retrieving context and generating grounded support answers."""

from __future__ import annotations

import argparse
from pathlib import Path

from enterprise_ai_support_agent.rag.embeddings import EmbeddingConfig, build_embeddings
from enterprise_ai_support_agent.rag.llm import LLMConfig, build_chat_client
from enterprise_ai_support_agent.rag.prompts import build_support_prompt
from enterprise_ai_support_agent.rag.vectorstore import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    VectorStoreConfig,
    load_vectorstore,
    query_vectorstore,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Answer enterprise support questions with RAG grounding.")
    parser.add_argument("question", help="Support question to answer")
    parser.add_argument("--provider", choices=["openai", "ollama"], default="ollama")
    parser.add_argument("--openai-model", default="gpt-4o-mini")
    parser.add_argument("--ollama-model", default="llama3.2")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--persist-dir", type=Path, default=DEFAULT_PERSIST_DIRECTORY)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--filter-file", default=None)
    parser.add_argument("--filter-section", default=None)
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
    results = query_vectorstore(
        store,
        args.question,
        k=args.k,
        source_filename=args.filter_file,
        section=args.filter_section,
    )
    system_prompt, user_prompt = build_support_prompt(args.question, results)
    llm = build_chat_client(
        LLMConfig(
            provider=args.provider,
            openai_model=args.openai_model,
            ollama_model=args.ollama_model,
            ollama_url=args.ollama_url,
        )
    )
    print(llm.generate(system_prompt, user_prompt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
