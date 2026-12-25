"""SQLite approval primitives; callers must authenticate session ownership."""
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import time
import sqlite3
from hashlib import sha256


@dataclass(frozen=True)
class TicketProposal:
    title: str
    description: str
    priority: str


class ApprovalStore:
    """Bind immutable proposals to a session and consume decisions once."""

    def __init__(self, ttl_seconds: float = 300, capacity: int = 1000, database: str = ":memory:"):
        if ttl_seconds <= 0 or capacity <= 0:
            raise ValueError("Invalid approval store limits")
        self._ttl = ttl_seconds
        self._capacity = capacity
        self._db = sqlite3.connect(database, check_same_thread=False)
        self._db.execute("""CREATE TABLE IF NOT EXISTS pending (
            digest TEXT PRIMARY KEY, owner TEXT, title TEXT, description TEXT,
            priority TEXT, expires REAL)""")
        self._lock = Lock()

    def propose(self, session_id: str, proposal: TicketProposal) -> str:
        if not session_id or not proposal.title.strip() or not proposal.description.strip():
            raise ValueError("Missing proposal fields")
        if len(proposal.title) > 200 or len(proposal.description) > 4000:
            raise ValueError("Proposal too long")
        if proposal.priority not in {"low", "normal", "high", "urgent"}:
            raise ValueError("Invalid priority")
        token = token_urlsafe(32)
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            now = time()
            self._db.execute("DELETE FROM pending WHERE expires <= ?", (now,))
            if self._db.execute("SELECT COUNT(*) FROM pending").fetchone()[0] >= self._capacity:
                raise RuntimeError("Approval capacity reached")
            self._db.execute("INSERT INTO pending VALUES (?, ?, ?, ?, ?, ?)", (
                sha256(token.encode()).hexdigest(), session_id, proposal.title,
                proposal.description, proposal.priority, now + self._ttl,
            ))
        return token

    def decide(self, session_id: str, token: str, approved: bool) -> TicketProposal | None:
        if type(approved) is not bool:
            raise ValueError("Decision must be a boolean")
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            digest = sha256(token.encode()).hexdigest()
            row = self._db.execute(
                "SELECT title, description, priority, expires FROM pending WHERE digest=? AND owner=?",
                (digest, session_id),
            ).fetchone()
            if row is None:
                raise KeyError("Approval not found")
            self._db.execute("DELETE FROM pending WHERE digest=?", (digest,))
        if row[3] <= time():
            raise KeyError("Approval expired")
        return TicketProposal(*row[:3]) if approved else None

    def close(self):
        self._db.close()
