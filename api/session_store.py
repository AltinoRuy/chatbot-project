"""Thread-safe storage for independent chatbot sessions."""

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator
from uuid import UUID, uuid4

from services.memory import Memory


class SessionCapacityError(RuntimeError):
    """Raised when no inactive session can be evicted."""


@dataclass
class ChatSession:
    """Represents an isolated chatbot session."""

    session_id: str
    memory: Memory = field(default_factory=Memory)
    provider_choice: str = "automatic"
    lock: Any = field(default_factory=threading.Lock, repr=False)
    last_accessed: float = field(default_factory=time.monotonic)
    active_requests: int = 0


class SessionStore:
    """Manage isolated sessions with expiration and capacity limits."""

    def __init__(
        self,
        max_sessions: int = 1000,
        ttl_seconds: int = 1800,
    ) -> None:
        """Initialize the session store.

        Args:
            max_sessions: Maximum number of stored sessions.
            ttl_seconds: Maximum inactive time before expiration.

        Raises:
            ValueError: If configuration values are invalid.
        """
        if max_sessions < 1:
            raise ValueError("max_sessions must be greater than zero.")

        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be greater than zero.")

        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds
        self._sessions: dict[str, ChatSession] = {}
        self._lock = threading.RLock()

    @contextmanager
    def session_context(
        self,
        session_id: str | None = None,
    ) -> Iterator[ChatSession]:
        """Retrieve or create a session and acquire its processing lock.

        Args:
            session_id: Existing session identifier, if available.

        Yields:
            The isolated chatbot session.

        Raises:
            ValueError: If the supplied session identifier is invalid.
            SessionCapacityError: If every stored session is active.
        """
        normalized_id = self._normalize_session_id(session_id)

        with self._lock:
            now = time.monotonic()
            self._remove_expired_sessions(now)

            session = self._sessions.get(normalized_id)

            if session is None:
                self._ensure_capacity()

                session = ChatSession(session_id=normalized_id)
                self._sessions[normalized_id] = session

            session.active_requests += 1
            session.last_accessed = now

        acquired = False

        try:
            session.lock.acquire()
            acquired = True

            with self._lock:
                session.last_accessed = time.monotonic()

            yield session

        finally:
            if acquired:
                session.lock.release()

            with self._lock:
                session.active_requests -= 1
                session.last_accessed = time.monotonic()

    def _normalize_session_id(
        self,
        session_id: str | None,
    ) -> str:
        """Generate or validate a session identifier."""
        if session_id is None:
            return str(uuid4())

        try:
            return str(UUID(session_id))
        except (ValueError, AttributeError, TypeError) as error:
            raise ValueError("Invalid session identifier.") from error

    def _remove_expired_sessions(self, now: float) -> None:
        """Remove inactive sessions that exceeded their expiration time."""
        expired_ids = [
            session_id
            for session_id, session in self._sessions.items()
            if (
                session.active_requests == 0
                and now - session.last_accessed >= self._ttl_seconds
            )
        ]

        for session_id in expired_ids:
            del self._sessions[session_id]

    def _ensure_capacity(self) -> None:
        """Make room by evicting the least recently used inactive session.

        Raises:
            SessionCapacityError: If all sessions are currently active.
        """
        if len(self._sessions) < self._max_sessions:
            return

        inactive_sessions = [
            session
            for session in self._sessions.values()
            if session.active_requests == 0
        ]

        if not inactive_sessions:
            raise SessionCapacityError("Session capacity reached. Try again later.")

        oldest_session = min(
            inactive_sessions,
            key=lambda session: session.last_accessed,
        )

        del self._sessions[oldest_session.session_id]
