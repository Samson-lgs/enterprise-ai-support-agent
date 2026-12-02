"""Tests for transient-failure retries around embedding calls."""

from __future__ import annotations

import httpx
import pytest
from langchain_core.embeddings import Embeddings

from services.rag_service.retries import RetryingEmbeddings


class FlakyEmbeddings(Embeddings):
    def __init__(
        self,
        failure: Exception | None = None,
        *,
        failures: int = 1,
    ) -> None:
        self.failure = failure
        self.failures = failures
        self.calls = 0

    def _result(self) -> list[list[float]]:
        self.calls += 1
        if self.failure is not None and self.calls <= self.failures:
            raise self.failure
        return [[0.1, 0.2]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        del texts
        return self._result()

    def embed_query(self, text: str) -> list[float]:
        del text
        return self._result()[0]


def test_embedding_calls_retry_transient_transport_errors() -> None:
    delegate = FlakyEmbeddings(
        httpx.ConnectError(
            "temporarily unavailable",
            request=httpx.Request("POST", "https://embeddings.example"),
        )
    )
    delays: list[float] = []

    def record_sleep(delay: float) -> None:
        delays.append(delay)

    embeddings = RetryingEmbeddings(delegate, sleep=record_sleep)

    assert embeddings.embed_documents(["support question"]) == [[0.1, 0.2]]
    assert delegate.calls == 2
    assert delays == [0.25]


def test_embedding_calls_do_not_retry_permanent_errors() -> None:
    delegate = FlakyEmbeddings(RuntimeError("invalid input"))
    delays: list[float] = []

    def record_sleep(delay: float) -> None:
        delays.append(delay)

    embeddings = RetryingEmbeddings(delegate, sleep=record_sleep)

    with pytest.raises(RuntimeError, match="invalid input"):
        embeddings.embed_query("support question")

    assert delegate.calls == 1
    assert delays == []
