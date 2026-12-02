"""Shared retry helpers for transient upstream failures."""

from __future__ import annotations

from httpx import TransportError

RETRYABLE_TRANSPORT_ERRORS = (
    TimeoutError,
    ConnectionError,
    TransportError,
)
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def has_retryable_status(error: Exception) -> bool:
    """Return whether an upstream error carries a retryable HTTP status."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)
    return status in RETRYABLE_STATUS_CODES


def exponential_backoff_seconds(
    attempt: int,
    *,
    initial_delay: float = 0.25,
    maximum_delay: float = 2.0,
) -> float:
    """Return a capped exponential delay for a zero-based retry attempt."""
    return min(initial_delay * (2**attempt), maximum_delay)
