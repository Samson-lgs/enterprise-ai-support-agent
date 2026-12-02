"""Transient-failure retries for ADK model calls."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai.errors import APIError

from services.retry_utils import (
    RETRYABLE_STATUS_CODES,
    RETRYABLE_TRANSPORT_ERRORS,
    exponential_backoff_seconds,
    has_retryable_status,
)

try:
    from litellm.exceptions import (
        APIConnectionError,
        InternalServerError,
        RateLimitError,
        ServiceUnavailableError,
        Timeout,
    )
except ImportError:
    _LITELLM_TRANSIENT_ERRORS: tuple[type[Exception], ...] = ()
else:
    _LITELLM_TRANSIENT_ERRORS = (
        APIConnectionError,
        InternalServerError,
        RateLimitError,
        ServiceUnavailableError,
        Timeout,
    )

_RETRYABLE_MODEL_ERRORS = (
    RETRYABLE_TRANSPORT_ERRORS + (APIError,) + _LITELLM_TRANSIENT_ERRORS
)


def _is_retryable_model_error(error: Exception) -> bool:
    if isinstance(error, RETRYABLE_TRANSPORT_ERRORS):
        return True
    if isinstance(error, APIError):
        return error.code in RETRYABLE_STATUS_CODES
    if _LITELLM_TRANSIENT_ERRORS and isinstance(error, _LITELLM_TRANSIENT_ERRORS):
        return True
    return has_retryable_status(error)


class RetryingLlm(BaseLlm):
    """Retry transient model failures before any response has been emitted."""

    delegate: BaseLlm
    max_attempts: int = 3
    initial_delay_seconds: float = 0.25
    maximum_delay_seconds: float = 2.0

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        for attempt in range(self.max_attempts):
            emitted_response = False
            try:
                async for response in self.delegate.generate_content_async(
                    llm_request,
                    stream=stream,
                ):
                    emitted_response = True
                    yield response
                return
            except _RETRYABLE_MODEL_ERRORS as exc:
                if (
                    emitted_response
                    or attempt + 1 >= self.max_attempts
                    or not _is_retryable_model_error(exc)
                ):
                    raise
                await asyncio.sleep(
                    exponential_backoff_seconds(
                        attempt,
                        initial_delay=self.initial_delay_seconds,
                        maximum_delay=self.maximum_delay_seconds,
                    )
                )


def build_retrying_model(model_name: str) -> BaseLlm:
    """Build the configured ADK provider model with transient retries enabled."""
    if model_name.startswith("ollama_chat/"):
        from google.adk.models.lite_llm import LiteLlm

        delegate = LiteLlm(model=model_name)
    else:
        from google.adk.models.google_llm import Gemini

        delegate = Gemini(model=model_name)
    return RetryingLlm(model=delegate.model, delegate=delegate)
