"""Semantic similarity and ranking (Module F). Pure NumPy - fully unit-testable.

Cosine similarity of L2-normalised vectors is their dot product:  cos(a, b) = a . b / (|a||b|).
Prompts of the same intent are aggregated: an intent's score is the MAX cosine over its prompts
(optionally blended with the mean of its top-2) so one well-matching paraphrase is enough.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


def cosine_matrix(queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Cosine similarity between every query and every key (vectors are re-normalised for safety)."""
    q = np.atleast_2d(np.asarray(queries, dtype=np.float32))
    k = np.atleast_2d(np.asarray(keys, dtype=np.float32))
    qn = np.linalg.norm(q, axis=1, keepdims=True); kn = np.linalg.norm(k, axis=1, keepdims=True)
    q = q / np.maximum(qn, 1e-12); k = k / np.maximum(kn, 1e-12)
    return q @ k.T


@dataclass(frozen=True)
class RankedIntent:
    intent_id: str
    score: float          # raw cosine similarity of the best-matching prompt
    best_prompt_index: int


class SimilarityIndex:
    """Stores prompt embeddings with their intent ids and ranks intents for a query vector."""

    def __init__(self, prompt_embeddings: np.ndarray, intent_ids: Sequence[str]) -> None:
        emb = np.asarray(prompt_embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(intent_ids) or emb.shape[0] == 0:
            raise ValueError("prompt_embeddings must be a non-empty (n, d) array matching intent_ids")
        self.embeddings = emb
        self.intent_ids = list(intent_ids)
        self._groups: Dict[str, List[int]] = {}
        for idx, iid in enumerate(self.intent_ids):
            self._groups.setdefault(iid, []).append(idx)

    def rank(self, query_embedding: np.ndarray, top_k: int = 3) -> List[RankedIntent]:
        """Intents ordered by best prompt similarity (descending)."""
        sims = cosine_matrix(query_embedding, self.embeddings)[0]
        ranked = []
        for iid, idxs in self._groups.items():
            j = idxs[int(np.argmax(sims[idxs]))]
            ranked.append(RankedIntent(iid, float(sims[j]), j))
        ranked.sort(key=lambda r: r.score, reverse=True)
        return ranked[:max(1, top_k)]
