"""Approved conversational knowledge base (Module E).

The assistant never generates free text: every supportive reply is retrieved from this
reviewed, authored knowledge base (``datasets/conversational/knowledge_base.json``).
This is why retrieval is suitable for a student project: no uncontrolled generation, every
possible reply can be read and reviewed in advance, and failures degrade to a fixed fallback.

The data is AUTHORED by the project team. It is not real user data and not clinical advice.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")


class KnowledgeBaseError(ValueError):
    """Raised when the knowledge base file is missing or malformed."""


@dataclass(frozen=True)
class Intent:
    id: str
    domain: str                 # "mental_health" | "general_emotional"
    emotion: str
    wellness: Tuple[str, ...]
    prompts: Dict[str, Tuple[str, ...]]
    responses: Tuple[str, ...]


class KnowledgeBase:
    def __init__(self, intents: Sequence[Intent], emotions: Sequence[str], wellness_categories: Sequence[str]) -> None:
        self.intents: Dict[str, Intent] = {i.id: i for i in intents}
        self.emotions = tuple(emotions)
        self.wellness_categories = tuple(wellness_categories)

    @classmethod
    def load(cls, path: Path) -> "KnowledgeBase":
        path = Path(path)
        if not path.is_file():
            raise KnowledgeBaseError(f"Knowledge base not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise KnowledgeBaseError(f"Invalid JSON in {path}: {exc}") from exc
        emotions, wellness = raw.get("emotions", []), raw.get("wellness_categories", [])
        intents: List[Intent] = []
        seen = set()
        for item in raw.get("intents", []):
            iid = item.get("id")
            if not iid or iid in seen:
                raise KnowledgeBaseError(f"Missing or duplicate intent id: {iid!r}")
            seen.add(iid)
            if item.get("emotion") not in emotions:
                raise KnowledgeBaseError(f"Intent {iid}: unknown emotion {item.get('emotion')!r}")
            bad_w = [w for w in item.get("wellness", []) if w not in wellness]
            if bad_w:
                raise KnowledgeBaseError(f"Intent {iid}: unknown wellness categories {bad_w}")
            if not item.get("responses"):
                raise KnowledgeBaseError(f"Intent {iid} has no responses")
            prompts = {s: tuple(item["prompts"].get(s, [])) for s in SPLITS}
            if not prompts["train"]:
                raise KnowledgeBaseError(f"Intent {iid} has no training prompts")
            intents.append(Intent(iid, item["domain"], item["emotion"], tuple(item.get("wellness", [])),
                                  prompts, tuple(item["responses"])))
        if not intents:
            raise KnowledgeBaseError("Knowledge base contains no intents")
        logger.info("Loaded knowledge base: %d intents", len(intents))
        return cls(intents, emotions, wellness)

    # ---- access helpers
    def prompt_pairs(self, split: str) -> List[Tuple[str, str]]:
        """``[(prompt_text, intent_id)]`` for one split."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        return [(p, i.id) for i in self.intents.values() for p in i.prompts[split]]

    def responses(self, intent_id: str) -> Tuple[str, ...]:
        return self.intents[intent_id].responses

    def emotion_of(self, intent_id: str) -> str:
        return self.intents[intent_id].emotion

    def domain_of(self, intent_id: str) -> str:
        return self.intents[intent_id].domain

    def wellness_of(self, intent_id: str) -> Tuple[str, ...]:
        return self.intents[intent_id].wellness

    def __len__(self) -> int:
        return len(self.intents)


def load_out_of_domain(path: Path) -> Dict[str, List[str]]:
    """Authored out-of-domain messages (train/validation/test) used to tune the threshold."""
    path = Path(path)
    if not path.is_file():
        raise KnowledgeBaseError(f"Out-of-domain file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {s: list(raw.get(s, [])) for s in SPLITS}
