"""Tests for ADK model-response caching and transient LLM retries."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import cast

import httpx
import pytest

pytest.importorskip("google.adk")
pytest.importorskip("redis")

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from google.genai.errors import ServerError
from redis.exceptions import RedisError

import services.agent_service.cache as response_cache
import services.agent_service.retries as llm_retries


def _request(text: str = "How do I reset my password?") -> LlmRequest:
    return LlmRequest(
        model="test-model",
        contents=[
            types.Content(role="user", parts=[types.Part(text=text)]),
        ],
    )


def _context() -> CallbackContext:
    return cast(CallbackContext, SimpleNamespace(state={}))


def test_in_memory_cache_expires_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr(response_cache, "monotonic", lambda: now)
    cache = response_cache.InMemoryResponseCache(ttl_seconds=5)

    asyncio.run(cache.set("key", {"answer": "cached"}))
    assert asyncio.run(cache.get("key")) == {"answer": "cached"}

    now += 5
    assert asyncio.run(cache.get("key")) is None


def test_cache_factory_uses_memory_when_redis_is_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REDIS_URL", raising=False)
    cache = asyncio.run(response_cache.create_response_cache())

    assert isinstance(cache, response_cache.InMemoryResponseCache)


def test_cache_callbacks_hit_only_complete_text_responses() -> None:
    cache = response_cache.InMemoryResponseCache(ttl_seconds=30)
    before_model, after_model = response_cache.create_model_cache_callbacks(cache)
    first_context = _context()
    request = _request()
    response = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(text="Reset your password from account settings.")],
        ),
        turn_complete=True,
    )

    async def run_callbacks() -> LlmResponse | None:
        assert await before_model(first_context, request) is None
        await after_model(first_context, response)
        return await before_model(_context(), _request())

    cached = asyncio.run(run_callbacks())
    assert cached is not None
    assert cached.content is not None
    assert cached.content.parts[0].text == "Reset your password from account settings."


def test_cache_callbacks_do_not_cache_tool_calls() -> None:
    cache = response_cache.InMemoryResponseCache(ttl_seconds=30)
    before_model, after_model = response_cache.create_model_cache_callbacks(cache)
    tool_call = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="create_support_ticket",
                        args={"summary": "Cannot sign in"},
                    )
                )
            ],
        ),
        turn_complete=True,
    )

    async def run_callbacks() -> LlmResponse | None:
        context = _context()
        assert await before_model(context, _request()) is None
        await after_model(context, tool_call)
        return await before_model(_context(), _request())

    assert asyncio.run(run_callbacks()) is None


def test_cache_callbacks_do_not_cache_function_responses() -> None:
    cache = response_cache.InMemoryResponseCache(ttl_seconds=30)
    before_model, after_model = response_cache.create_model_cache_callbacks(cache)
    tool_result = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(text="The ticket was created."),
                types.Part(
                    function_response=types.FunctionResponse(
                        name="create_support_ticket",
                        response={"ticket_id": "SUP-123"},
                    )
                ),
            ],
        ),
        turn_complete=True,
    )

    async def run_callbacks() -> LlmResponse | None:
        context = _context()
        assert await before_model(context, _request()) is None
        await after_model(context, tool_result)
        return await before_model(_context(), _request())

    assert asyncio.run(run_callbacks()) is None


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.expiry: dict[str, int] = {}
        self.closed = False

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def set(self, key: str, value: str, *, ex: int) -> None:
        self.values[key] = value
        self.expiry[key] = ex

    async def aclose(self) -> None:
        self.closed = True


def test_redis_cache_serializes_values_and_applies_ttl() -> None:
    client = FakeRedis()
    cache = response_cache.RedisResponseCache(
        cast(response_cache.Redis, client),
        ttl_seconds=17,
    )

    async def round_trip() -> dict | None:
        await cache.set("key", {"answer": "cached"})
        return await cache.get("key")

    assert asyncio.run(round_trip()) == {"answer": "cached"}
    assert client.expiry["key"] == 17


def test_redis_errors_degrade_to_cache_misses(caplog: pytest.LogCaptureFixture) -> None:
    class UnavailableRedis(FakeRedis):
        async def get(self, _key: str) -> str | None:
            raise RedisError("offline")

        async def set(self, _key: str, _value: str, *, ex: int) -> None:
            raise RedisError("offline")

    cache = response_cache.RedisResponseCache(
        cast(response_cache.Redis, UnavailableRedis()),
        ttl_seconds=17,
    )

    async def exercise_cache() -> dict | None:
        await cache.set("key", {"answer": "cached"})
        return await cache.get("key")

    assert asyncio.run(exercise_cache()) is None
    assert "Redis cache lookup failed" in caplog.text
    assert "Redis cache write failed" in caplog.text


class FlakyLlm(BaseLlm):
    calls: int = 0
    failures_before_success: int = 1

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ):
        del llm_request, stream
        self.calls += 1
        if self.calls <= self.failures_before_success:
            raise httpx.ConnectError(
                "temporarily unavailable",
                request=httpx.Request("POST", "https://model.example"),
            )
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="OK")]),
            turn_complete=True,
        )


def test_llm_retries_transient_failures_with_exponential_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delegate = FlakyLlm(model="test-model")
    model = llm_retries.RetryingLlm(
        model=delegate.model,
        delegate=delegate,
        max_attempts=3,
    )
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(llm_retries.asyncio, "sleep", record_sleep)

    async def collect() -> list[LlmResponse]:
        return [
            response
            async for response in model.generate_content_async(LlmRequest())
        ]

    responses = asyncio.run(collect())

    assert delegate.calls == 2
    assert delays == [0.25]
    assert responses[0].content.parts[0].text == "OK"


@pytest.mark.parametrize(("status_code", "expected_calls"), [(503, 2), (400, 1)])
def test_llm_retries_only_retryable_provider_statuses(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_calls: int,
) -> None:
    class ProviderErrorLlm(BaseLlm):
        calls: int = 0

        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ):
            del llm_request, stream
            self.calls += 1
            if self.calls == 1:
                raise ServerError(status_code, {})
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part(text="OK")]),
                turn_complete=True,
            )

    delegate = ProviderErrorLlm(model="test-model")
    model = llm_retries.RetryingLlm(
        model=delegate.model,
        delegate=delegate,
        max_attempts=3,
    )

    async def no_wait(_delay: float) -> None:
        return None

    monkeypatch.setattr(llm_retries.asyncio, "sleep", no_wait)

    async def collect() -> list[LlmResponse]:
        return [
            response
            async for response in model.generate_content_async(LlmRequest())
        ]

    if status_code == 400:
        with pytest.raises(ServerError):
            asyncio.run(collect())
    else:
        assert asyncio.run(collect())[0].content.parts[0].text == "OK"
    assert delegate.calls == expected_calls


def test_llm_does_not_retry_after_stream_output() -> None:
    class PartialThenFailureLlm(FlakyLlm):
        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ):
            del llm_request, stream
            self.calls += 1
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="partial")],
                ),
                partial=True,
            )
            raise httpx.ConnectError(
                "stream interrupted",
                request=httpx.Request("POST", "https://model.example"),
            )

    delegate = PartialThenFailureLlm(model="test-model")
    model = llm_retries.RetryingLlm(
        model=delegate.model,
        delegate=delegate,
        max_attempts=3,
    )

    async def collect() -> list[LlmResponse]:
        responses = []
        with pytest.raises(httpx.ConnectError):
            async for response in model.generate_content_async(LlmRequest()):
                responses.append(response)
        return responses

    responses = asyncio.run(collect())
    assert delegate.calls == 1
    assert responses[0].content.parts[0].text == "partial"
