"""Thread-safe sliding-window conversation memory keyed by conversation ID."""

from __future__ import annotations

from collections import deque
from threading import Lock


class ConversationMemoryStore:
    """Stores recent user/assistant turns per conversation for multi-turn RAG."""

    def __init__(self, max_turns: int = 6) -> None:
        self._max_messages = max(2, max_turns * 2)
        self._lock = Lock()
        self._sessions: dict[str, deque[dict[str, str]]] = {}

    def get_history(self, conversation_id: str) -> list[dict[str, str]]:
        with self._lock:
            buf = self._sessions.get(conversation_id)
            return list(buf) if buf else []

    def append_exchange(self, conversation_id: str, question: str, answer: str) -> None:
        with self._lock:
            if conversation_id not in self._sessions:
                self._sessions[conversation_id] = deque(maxlen=self._max_messages)
            self._sessions[conversation_id].append({"role": "user", "content": question})
            self._sessions[conversation_id].append({"role": "assistant", "content": answer})

    def clear(self, conversation_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(conversation_id, None) is not None

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)
