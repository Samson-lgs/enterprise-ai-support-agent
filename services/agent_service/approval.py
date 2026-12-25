"""In-memory approval primitives; callers must authenticate session ownership."""
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import monotonic


@dataclass(frozen=True)
class TicketProposal:
    title: str
    description: str
    priority: str


class ApprovalStore:
    """Bind immutable proposals to a session and consume decisions once."""

    def __init__(self, ttl_seconds: float = 300, capacity: int = 1000):
        if ttl_seconds <= 0 or capacity <= 0:
            raise ValueError("Invalid approval store limits")
        self._ttl = ttl_seconds
        self._capacity = capacity
        self._pending = {}
        self._lock = Lock()

    def propose(self, session_id: str, proposal: TicketProposal) -> str:
        if not session_id or not proposal.title.strip() or not proposal.description.strip():
            raise ValueError("Missing proposal fields")
        if len(proposal.title) > 200 or len(proposal.description) > 4000:
            raise ValueError("Proposal too long")
        if proposal.priority not in {"low", "normal", "high", "urgent"}:
            raise ValueError("Invalid priority")
        with self._lock:
            now = monotonic()
            self._pending = {k: v for k, v in self._pending.items() if v[2] > now}
            if len(self._pending) >= self._capacity:
                raise RuntimeError("Approval capacity reached")
            token = token_urlsafe(32)
            self._pending[token] = (session_id, proposal, now + self._ttl)
            return token

    def decide(self, session_id: str, token: str, approved: bool) -> TicketProposal | None:
        if type(approved) is not bool:
            raise ValueError("Decision must be a boolean")
        with self._lock:
            item = self._pending.get(token)
            if item is None or item[0] != session_id:
                raise KeyError("Approval not found")
            del self._pending[token]
            if item[2] <= monotonic():
                raise KeyError("Approval expired")
            return item[1] if approved else None
