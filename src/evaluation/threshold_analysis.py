"""Relevance-threshold selection for the retrieval chatbot (Module F).

The reference paper's 0.5 threshold was picked "from observed examples". Here the threshold is
chosen on the VALIDATION set. A reply is only *useful* when the message is in-domain AND the
top-ranked intent is the correct one. The accept/reject decision is therefore scored like a
classifier: positive = (in-domain and top-1 correct), negative = (out-of-domain or wrong intent).
The F-beta score with beta < 1 favours precision: showing a fallback is safer than a wrong reply.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.chatbot.emotion_analyzer import EmotionAnalyzer

from src.chatbot.knowledge_base import KnowledgeBase
from src.chatbot.response_retriever import ResponseRetriever


def collect_scores(retriever: ResponseRetriever, kb: KnowledgeBase, split: str, ood_texts: Sequence[str]) -> Dict[str, np.ndarray]:
    """Top-1 score and correctness for in-domain prompts, and top-1 score for OOD texts."""
    analyzer = EmotionAnalyzer()
    in_scores, in_correct = [], []
    for text, intent in kb.prompt_pairs(split):
        res = retriever.retrieve(text, analyzer.analyze(text).label)
        in_scores.append(res.score); in_correct.append(res.intent_id == intent)
    ood_scores = [retriever.retrieve(t, analyzer.analyze(t).label).score for t in ood_texts]
    return {"in_scores": np.array(in_scores), "in_correct": np.array(in_correct, dtype=bool), "ood_scores": np.array(ood_scores)}


def sweep_thresholds(scores: Dict[str, np.ndarray], beta: float = 0.5,
                     grid: Sequence[float] = tuple(np.round(np.arange(0.05, 0.96, 0.01), 2))) -> List[Dict[str, float]]:
    s_in, ok, s_ood = scores["in_scores"], scores["in_correct"], scores["ood_scores"]
    rows = []
    for th in grid:
        accepted_in = s_in >= th
        tp = int((accepted_in & ok).sum())                      # accepted and correct
        fp = int((accepted_in & ~ok).sum()) + int((s_ood >= th).sum())   # accepted but wrong / out-of-domain
        fn = int((~accepted_in & ok).sum())                     # useful reply withheld
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        fb = (1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec) if prec + rec else 0.0
        rows.append({"threshold": float(th), "precision": prec, "recall": rec, f"f{beta}": fb,
                     "in_domain_accept_rate": float(accepted_in.mean()),
                     "ood_false_accept_rate": float((s_ood >= th).mean()) if len(s_ood) else 0.0})
    return rows


def select_threshold(rows: List[Dict[str, float]], beta: float = 0.5) -> Dict[str, float]:
    """Best F-beta; ties resolved towards the HIGHER threshold (more cautious)."""
    key = f"f{beta}"
    best = max(rows, key=lambda r: (round(r[key], 6), r["threshold"]))
    return dict(best)
