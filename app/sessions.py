from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

from .config import Settings


@dataclass
class Turn:
    question: str
    summary: str = ""
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


@dataclass
class Session:
    id: str
    turns: list[Turn] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


class SessionStore:
    """Small in-process TTL store for follow-up context.

    A single-process deployment is the v1 target. For horizontal scaling,
    replace this with Redis while preserving the same interface.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()

    def new_id(self) -> str:
        return f"sess_{uuid.uuid4().hex[:24]}"

    async def history(self, session_id: str | None) -> list[str]:
        if not session_id:
            return []
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return []
            if self._expired(session):
                self._sessions.pop(session_id, None)
                return []
            lines: list[str] = []
            for turn in session.turns[-self.settings.session_max_turns :]:
                line = f"- Question: {turn.question}"
                if turn.sql:
                    line += f"\n  SQL: {turn.sql}"
                if turn.summary:
                    line += f"\n  Result: {turn.summary}"
                lines.append(line)
            return lines

    async def add_turn(self, session_id: str, turn: Turn) -> None:
        async with self._lock:
            self._prune_locked()
            session = self._sessions.get(session_id)
            if not session:
                session = Session(id=session_id)
                self._sessions[session_id] = session
            session.turns.append(turn)
            session.turns = session.turns[-self.settings.session_max_turns :]
            session.updated_at = time.time()

    async def clear(self, session_id: str) -> None:
        async with self._lock:
            self._sessions.pop(session_id, None)

    def _expired(self, session: Session) -> bool:
        return time.time() - session.updated_at > self.settings.session_ttl_seconds

    def _prune_locked(self) -> None:
        expired = [key for key, session in self._sessions.items() if self._expired(session)]
        for key in expired:
            self._sessions.pop(key, None)
