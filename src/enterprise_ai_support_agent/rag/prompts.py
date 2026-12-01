"""Versioned prompts for grounded enterprise support answers."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

PROMPT_TEMPLATE_VERSION = "support-grounded-v1"


@dataclass(frozen=True)
class GroundingConfig:
    """Controls the strictness of source-grounded responses."""

    require_citations: bool = True
    unknown_answer: str = "I don't know."


SYSTEM_PROMPT_V1 = """You are an enterprise IT support assistant.

Rules:
1. Answer only from the supplied CONTEXT.
2. Cite every factual statement using [source_filename, chunk_id, section] matching the context.
3. If the context does not contain enough evidence, answer exactly: "I don't know."
4. Do not infer policy, invent procedures, or use prior knowledge.
5. Keep the answer concise and include the relevant source citations.
"""


def format_context(documents: list[tuple[Document, float]]) -> str:
    """Format retrieved documents and metadata into a bounded prompt context."""
    if not documents:
        return "NO CONTEXT PROVIDED"

    entries: list[str] = []
    for index, (document, _score) in enumerate(documents, start=1):
        metadata = document.metadata
        source = metadata.get("source_filename", metadata.get("file_name", "unknown"))
        section = metadata.get("section", "General")
        chunk_id = metadata.get("chunk_id", f"unknown-{index}")
        entries.append(
            f"[source_filename={source}, chunk_id={chunk_id}, section={section}]\n"
            f"{document.page_content}"
        )
    return "\n\n".join(entries)


def build_support_prompt(
    question: str,
    documents: list[tuple[Document, float]],
    *,
    version: str = PROMPT_TEMPLATE_VERSION,
    config: GroundingConfig | None = None,
) -> tuple[str, str]:
    """Build a versioned system/user prompt pair for grounded generation."""
    if not question.strip():
        raise ValueError("question must be non-empty")
    cfg = config or GroundingConfig()
    if version != PROMPT_TEMPLATE_VERSION:
        raise ValueError(f"Unsupported prompt template version: {version}")

    citation_rule = (
        "Cite every factual statement."
        if cfg.require_citations
        else "Citations are optional."
    )
    system = f"{SYSTEM_PROMPT_V1}\nAdditional rule: {citation_rule}\n"
    system += f'When evidence is missing, answer exactly: "{cfg.unknown_answer}"'
    user = f"CONTEXT:\n{format_context(documents)}\n\nQUESTION:\n{question.strip()}"
    return system, user
