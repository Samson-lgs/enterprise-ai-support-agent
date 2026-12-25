"""Bounded execution of read-only troubleshooting plans."""
import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    tool: str
    query: str


async def execute_plan(
    steps: list[Step],
    search: Callable[[str], Awaitable[dict]],
    *,
    timeout: float = 5.0,
) -> dict:
    """Execute only approved read-only searches; never mutate devices."""
    if not 1 <= len(steps) <= 5:
        raise ValueError("Plan must contain one to five steps")
    if any(s.tool != "search_knowledge_base" or not s.query.strip()
           or len(s.query) > 1000 for s in steps):
        raise ValueError("Unsupported tool or invalid query")
    evidence = []
    for step in steps:
        try:
            result = await asyncio.wait_for(search(step.query), timeout)
        except (TimeoutError, OSError):
            return {"status": "incomplete", "evidence": evidence}
        if not isinstance(result, dict) or not result.get("results"):
            return {"status": "insufficient_evidence", "evidence": evidence}
        evidence.append(result)
    return {"status": "evidence_collected", "evidence": evidence}

