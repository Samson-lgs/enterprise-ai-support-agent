"""Tokenization helpers built on tiktoken for explicit token budget control."""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

DEFAULT_ENCODING_NAME = "cl100k_base"


@dataclass(frozen=True)
class TokenizationSummary:
    """Summary of how a text sample is tokenized."""

    encoding_name: str
    char_count: int
    token_count: int
    chars_per_token: float
    sample_tokens: list[tuple[int, str]]


def get_encoding(
    encoding_name: str = DEFAULT_ENCODING_NAME,
    model_name: str | None = None,
) -> tiktoken.Encoding:
    """Return a tiktoken Encoding by model name or explicit encoding name."""
    if model_name is not None:
        return tiktoken.encoding_for_model(model_name)
    return tiktoken.get_encoding(encoding_name)


def encode_text(
    text: str,
    encoding_name: str = DEFAULT_ENCODING_NAME,
    model_name: str | None = None,
) -> list[int]:
    """Encode text into integer token IDs."""
    encoding = get_encoding(encoding_name=encoding_name, model_name=model_name)
    return encoding.encode(text)


def decode_tokens(
    tokens: list[int],
    encoding_name: str = DEFAULT_ENCODING_NAME,
    model_name: str | None = None,
) -> str:
    """Decode integer token IDs back into text."""
    encoding = get_encoding(encoding_name=encoding_name, model_name=model_name)
    return encoding.decode(tokens)


def count_tokens(
    text: str,
    encoding_name: str = DEFAULT_ENCODING_NAME,
    model_name: str | None = None,
) -> int:
    """Count the exact number of tokens in a string."""
    return len(encode_text(text, encoding_name=encoding_name, model_name=model_name))


def inspect_tokenization(
    text: str,
    encoding_name: str = DEFAULT_ENCODING_NAME,
    model_name: str | None = None,
    preview_limit: int = 12,
) -> TokenizationSummary:
    """Inspect character-to-token ratio and the first N token ID/text pairs."""
    if preview_limit < 0:
        raise ValueError("preview_limit must be non-negative")

    encoding = get_encoding(encoding_name=encoding_name, model_name=model_name)
    token_ids = encoding.encode(text)
    token_count = len(token_ids)
    char_count = len(text)
    chars_per_token = round(char_count / token_count, 2) if token_count else 0.0

    sample_tokens = [
        (tid, encoding.decode_single_token_bytes(tid).decode("utf-8", errors="replace"))
        for tid in token_ids[:preview_limit]
    ]
    return TokenizationSummary(
        encoding_name=encoding.name,
        char_count=char_count,
        token_count=token_count,
        chars_per_token=chars_per_token,
        sample_tokens=sample_tokens,
    )
