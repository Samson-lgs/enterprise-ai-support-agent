"""TTL caches and safe ADK model-response caching callbacks."""

from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from copy import deepcopy
from hashlib import sha256
from time import monotonic
from typing import Any, Protocol

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from agents.support_agent.guardrails import before_model_callback

logger = logging.getLogger(__name__)
DEFAULT_CACHE_TTL_SECONDS = 300
MAX_MEMORY_CACHE_ENTRIES = 512
_CACHE_KEY_STATE = "temp:llm_response_cache_key"


class ResponseCache(Protocol):
    async def get(self, key: str) -> dict[str, Any] | None: ...

    async def set(self, key: str, value: dict[str, Any]) -> None: ...

    async def close(self) -> None: ...


class InMemoryResponseCache:
    """Bounded, process-local TTL cache used when Redis is not configured."""

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        max_entries: int = MAX_MEMORY_CACHE_ENTRIES,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    async def get(self, key: str) -> dict[str, Any] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None

        expires_at, value = entry
        if expires_at <= monotonic():
            del self._entries[key]
            return None

        self._entries.move_to_end(key)
        return deepcopy(value)

    async def set(self, key: str, value: dict[str, Any]) -> None:
        self._entries[key] = (monotonic() + self.ttl_seconds, deepcopy(value))
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    async def close(self) -> None:
        self._entries.clear()


class RedisResponseCache:
    """Redis-backed TTL response cache."""

    def __init__(self, client: Redis, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._client = client
        self.ttl_seconds = ttl_seconds

    async def get(self, key: str) -> dict[str, Any] | None:
        try:
            serialized = await self._client.get(key)
        except RedisError:
            logger.warning("Redis cache lookup failed; skipping cached response", exc_info=True)
            return None
        if serialized is None:
            return None

        try:
            value = json.loads(serialized)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            logger.warning("Ignoring invalid JSON in Redis response cache")
            return None
        if not isinstance(value, dict):
            logger.warning("Ignoring non-object value in Redis response cache")
            return None
        return value

    async def set(self, key: str, value: dict[str, Any]) -> None:
        try:
            await self._client.set(
                key,
                json.dumps(value, separators=(",", ":"), ensure_ascii=False),
                ex=self.ttl_seconds,
            )
        except RedisError:
            logger.warning("Redis cache write failed; continuing without caching", exc_info=True)

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except RedisError:
            logger.warning("Failed to close Redis response cache cleanly", exc_info=True)


def _read_cache_ttl() -> int:
    raw_ttl = os.getenv("LLM_CACHE_TTL_SECONDS", str(DEFAULT_CACHE_TTL_SECONDS))
    try:
        ttl_seconds = int(raw_ttl)
    except ValueError as exc:
        raise ValueError("LLM_CACHE_TTL_SECONDS must be a positive integer") from exc
    if ttl_seconds <= 0:
        raise ValueError("LLM_CACHE_TTL_SECONDS must be a positive integer")
    return ttl_seconds


async def create_response_cache() -> ResponseCache:
    """Create Redis cache when configured, otherwise use bounded in-memory storage."""
    ttl_seconds = _read_cache_ttl()
    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url:
        return InMemoryResponseCache(ttl_seconds=ttl_seconds)

    client = Redis.from_url(redis_url, decode_responses=True)
    try:
        await client.ping()
    except RedisError:
        await client.aclose()
        raise
    return RedisResponseCache(client, ttl_seconds=ttl_seconds)


def _request_cache_key(llm_request: LlmRequest) -> str:
    request_data = llm_request.model_dump(
        mode="json",
        exclude={"tools_dict"},
        exclude_none=True,
    )
    serialized = json.dumps(
        request_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = sha256(serialized.encode("utf-8")).hexdigest()
    return f"adk-response:v1:{digest}"


def _is_cacheable_response(response: LlmResponse) -> bool:
    if (
        response.turn_complete is not True
        or response.partial is True
        or response.error_code is not None
        or response.content is None
    ):
        return False

    parts = response.content.parts or []
    return bool(parts) and any(part.text for part in parts) and all(
        part.text is not None
        and part.function_call is None
        and part.function_response is None
        and part.inline_data is None
        for part in parts
    )


def create_model_cache_callbacks(
    cache: ResponseCache,
) -> tuple[
    Callable[
        [CallbackContext, LlmRequest],
        Awaitable[LlmResponse | None],
    ],
    Callable[
        [CallbackContext, LlmResponse],
        Awaitable[LlmResponse | None],
    ],
]:
    """Compose the existing guardrail with cache lookup and safe response storage."""

    async def before_model(
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        callback_context.state[_CACHE_KEY_STATE] = None
        guarded_response = before_model_callback(callback_context, llm_request)
        if guarded_response is not None:
            return guarded_response

        cache_key = _request_cache_key(llm_request)
        cached_value = await cache.get(cache_key)
        callback_context.state[_CACHE_KEY_STATE] = cache_key
        if cached_value is None:
            return None
        try:
            return LlmResponse.model_validate(cached_value)
        except ValidationError:
            logger.warning("Ignoring invalid ADK response in cache")
            return None

    async def after_model(
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        cache_key = callback_context.state.get(_CACHE_KEY_STATE)
        callback_context.state[_CACHE_KEY_STATE] = None
        if not isinstance(cache_key, str) or not _is_cacheable_response(llm_response):
            return None

        await cache.set(
            cache_key,
            llm_response.model_dump(mode="json", exclude_none=True),
        )
        return None

    return before_model, after_model
