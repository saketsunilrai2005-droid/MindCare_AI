"""Short-term conversational context (Module E).

Keeps the last few turns IN MEMORY ONLY (never written to disk or logs). Provides:
* contextual query building: a very short follow-up ("why?", "it keeps happening") is
  combined with the previous user message before retrieval;
* reply rotation: the same intent returns a different reply variant each time;
* a record of recent emotions for the wellness recommender.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class Turn:
    role: str            # "user" | "assistant"
    text: str
    emotion: str = "neutral"
    category: str = ""


@dataclass
class Conversation:
    max_turns: int = 12
    short_message_words: int = 4
    turns: Deque[Turn] = field(default_factory=deque)
    used_responses: Dict[str, int] = field(default_factory=dict)
    fallback_streak: int = 0
    generic_counter: int = 0

    def add_user(self, text: str, emotion: str = "neutral") -> None:
        self._add(Turn("user", text, emotion))

    def add_assistant(self, text: str, category: str = "") -> None:
        self._add(Turn("assistant", text, category=category))

    def _add(self, turn: Turn) -> None:
        self.turns.append(turn)
        while len(self.turns) > self.max_turns:
            self.turns.popleft()

    def last_user_text(self, before_current: bool = True) -> Optional[str]:
        users = [t.text for t in self.turns if t.role == "user"]
        idx = -2 if before_current else -1
        return users[idx] if len(users) >= abs(idx) else None

    def contextual_query(self, message: str) -> str:
        """Return ``message``, prefixed by the previous user message when it is very short."""
        if len(message.split()) <= self.short_message_words:
            prev = self.last_user_text(before_current=True)
            if prev:
                return f"{prev} {message}"
        return message

    def recent_emotions(self, n: int = 5) -> List[str]:
        return [t.emotion for t in list(self.turns) if t.role == "user" and t.emotion != "neutral"][-n:]

    def mark_used(self, intent_id: str) -> None:
        self.used_responses[intent_id] = self.used_responses.get(intent_id, 0) + 1

    def clear(self) -> None:
        self.turns.clear(); self.used_responses.clear(); self.fallback_streak = 0; self.generic_counter = 0
