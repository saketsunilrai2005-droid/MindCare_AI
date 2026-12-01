"""Semantic response retrieval with a validated relevance threshold (Modules E/F).

Pipeline for one message:
  encode(query) -> rank intents by cosine -> optional small emotion bonus for ranking ->
  accept only if the RAW cosine of the best intent >= threshold -> pick an unused reply variant.
The threshold is tuned on the validation set (src/evaluation/threshold_analysis.py), never copied
from the reference paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.chatbot.embedding_generator import BaseEncoder
from src.chatbot.knowledge_base import KnowledgeBase
from src.chatbot.similarity_engine import RankedIntent, SimilarityIndex


@dataclass
class RetrievalResult:
    accepted: bool
    intent_id: Optional[str]
    score: float                      # raw cosine of the best candidate
    adjusted_score: float             # after emotion bonus (ranking only)
    response: Optional[str]
    candidates: List[RankedIntent] = field(default_factory=list)


class ResponseRetriever:
    def __init__(self, kb: KnowledgeBase, encoder: BaseEncoder, threshold: float,
                 emotion_bonus: float = 0.05, top_k: int = 3,
                 splits: Sequence[str] = ("train",)) -> None:
        self.kb, self.encoder = kb, encoder
        self.threshold, self.emotion_bonus, self.top_k = float(threshold), float(emotion_bonus), int(top_k)
        pairs = [pair for s in splits for pair in kb.prompt_pairs(s)]   # evaluation uses train only; the app uses all splits
        texts = [p for p, _ in pairs]
        self.index = SimilarityIndex(encoder.encode(texts), [i for _, i in pairs])

    def rank(self, query: str, emotion: Optional[str] = None) -> List[RankedIntent]:
        vec = self.encoder.encode([query])
        ranked = self.index.rank(vec, top_k=len(self.kb))
        if emotion and emotion != "neutral" and self.emotion_bonus:
            ranked = sorted(
                ranked, key=lambda r: r.score + (self.emotion_bonus if self.kb.emotion_of(r.intent_id) == emotion else 0.0),
                reverse=True)
        return ranked[:self.top_k]

    def retrieve(self, query: str, emotion: Optional[str] = None,
                 used_responses: Optional[Dict[str, int]] = None) -> RetrievalResult:
        if not isinstance(query, str) or not query.strip():
            return RetrievalResult(False, None, 0.0, 0.0, None)
        ranked = self.rank(query, emotion)
        best = ranked[0]
        bonus = self.emotion_bonus if (emotion and emotion != "neutral" and self.kb.emotion_of(best.intent_id) == emotion) else 0.0
        accepted = best.score >= self.threshold
        response = None
        if accepted:
            variants = self.kb.responses(best.intent_id)
            n_used = (used_responses or {}).get(best.intent_id, 0)
            response = variants[n_used % len(variants)]
        return RetrievalResult(accepted, best.intent_id, best.score, best.score + bonus, response, ranked)
