"""Transient-failure retries for RAG embedding calls."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from langchain_core.embeddings import Embeddings

from services.retry_utils import (
    RETRYABLE_TRANSPORT_ERRORS,
    exponential_backoff_seconds,
)

T = TypeVar("T")


class RetryingEmbeddings(Embeddings):
    """Retry transient embedding transport failures with capped backoff."""

    def __init__(
        self,
        delegate: Embeddings,
        *,
        max_attempts: int = 3,
        initial_delay_seconds: float = 0.25,
        maximum_delay_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least one")
        self.delegate = delegate
        self.max_attempts = max_attempts
        self.initial_delay_seconds = initial_delay_seconds
        self.maximum_delay_seconds = maximum_delay_seconds
        self._sleep = sleep

    def _retry(self, operation: Callable[[], T]) -> T:
        for attempt in range(self.max_attempts):
            try:
                return operation()
            except RETRYABLE_TRANSPORT_ERRORS:
                if attempt + 1 >= self.max_attempts:
                    raise
                self._sleep(
                    exponential_backoff_seconds(
                        attempt,
                        initial_delay=self.initial_delay_seconds,
                        maximum_delay=self.maximum_delay_seconds,
                    )
                )
        raise RuntimeError("Embedding retry loop exited unexpectedly")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._retry(lambda: self.delegate.embed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._retry(lambda: self.delegate.embed_query(text))
