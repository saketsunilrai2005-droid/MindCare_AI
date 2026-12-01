"""In-memory chat sessions (privacy: nothing is written to disk)."""
from __future__ import annotations

import threading
import time
import uuid
from typing import Dict, Optional

from src.chatbot.conversation_manager import Conversation


class SessionManager:
    def __init__(self, max_turns: int = 12, short_message_words: int = 4, ttl_seconds: int = 3600, max_sessions: int = 500) -> None:
        self.max_turns, self.short_message_words = max_turns, short_message_words
        self.ttl, self.max_sessions = ttl_seconds, max_sessions
        self._sessions: Dict[str, tuple] = {}
        self._lock = threading.Lock()

    def get(self, session_id: Optional[str] = None) -> tuple:
        """Return ``(session_id, Conversation)``; creates one when missing/expired."""
        now = time.time()
        with self._lock:
            for sid in [s for s, (_, t) in self._sessions.items() if now - t > self.ttl]:
                del self._sessions[sid]
            if len(self._sessions) >= self.max_sessions:
                oldest = min(self._sessions, key=lambda s: self._sessions[s][1]); del self._sessions[oldest]
            if not session_id or session_id not in self._sessions:
                session_id = uuid.uuid4().hex
                self._sessions[session_id] = (Conversation(self.max_turns, self.short_message_words), now)
            conv, _ = self._sessions[session_id]
            self._sessions[session_id] = (conv, now)
            return session_id, conv

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
