"""Quantitative evaluation of the retrieval chatbot (Module E/F).

Reports (all computed from real retrieval runs on held-out authored data):
* top-1 / top-3 intent accuracy on in-domain test prompts
* accept rate and precision of accepted replies at the chosen threshold
* out-of-domain false-accept rate (the chatbot answered something it should have refused)
* breakdown by domain (mental_health vs general_emotional)
Qualitative demonstrations are produced separately and clearly labelled as such.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Sequence

import numpy as np

from src.chatbot.emotion_analyzer import EmotionAnalyzer

from src.chatbot.knowledge_base import KnowledgeBase
from src.chatbot.response_retriever import ResponseRetriever


def evaluate_retriever(retriever: ResponseRetriever, kb: KnowledgeBase, split: str,
                       ood_texts: Sequence[str], threshold: float) -> Dict[str, Any]:
    analyzer = EmotionAnalyzer()
    pairs = kb.prompt_pairs(split)
    top1 = top3 = accepted = accepted_correct = 0
    per_domain: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "top1": 0, "accepted": 0, "accepted_correct": 0})
    for text, intent in pairs:
        res = retriever.retrieve(text, analyzer.analyze(text).label)
        ids = [c.intent_id for c in res.candidates]
        ok1 = res.intent_id == intent
        top1 += ok1; top3 += intent in ids[:3]
        acc = res.score >= threshold
        accepted += acc; accepted_correct += acc and ok1
        d = per_domain[kb.domain_of(intent)]
        d["n"] += 1; d["top1"] += ok1; d["accepted"] += acc; d["accepted_correct"] += acc and ok1
    n = len(pairs)
    ood_scores = np.array([retriever.retrieve(t, analyzer.analyze(t).label).score for t in ood_texts]) if ood_texts else np.array([])
    return {
        "split": split, "threshold": float(threshold), "n_in_domain": n, "n_out_of_domain": int(len(ood_texts)),
        "top1_accuracy": top1 / n, "top3_accuracy": top3 / n,
        "accept_rate_in_domain": accepted / n,
        "precision_of_accepted": accepted_correct / accepted if accepted else None,
        "ood_false_accept_rate": float((ood_scores >= threshold).mean()) if len(ood_scores) else None,
        "ood_correct_rejection_rate": float((ood_scores < threshold).mean()) if len(ood_scores) else None,
        "by_domain": {k: {**v, "top1_accuracy": v["top1"] / v["n"],
                          "accept_rate": v["accepted"] / v["n"]} for k, v in per_domain.items()},
    }
