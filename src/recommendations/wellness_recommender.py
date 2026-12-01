"""Wellness recommendation engine (Module G).

Chooses non-clinical self-care ideas from screening severity and recent conversation emotions.
It never changes a screening score and never recommends medication or claims a cure.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from src.recommendations.recommendation_rules import (
    BY_EMOTION, BY_SUBSCALE, CATALOG, DEFAULT_CATEGORIES, Recommendation,
)

_SEVERITY_RANK = {"normal": 0, "mild": 1, "moderate": 2, "severe": 3, "extremely severe": 4}


def recommend(screening_report: Optional[Dict[str, Any]] = None,
              emotions: Iterable[str] = (), max_items: int = 5) -> List[Recommendation]:
    """Return up to ``max_items`` recommendations, most relevant first, without duplicates."""
    ordered: List[str] = []

    def add(cats: Iterable[str]) -> None:
        for c in cats:
            if c in CATALOG and c not in ordered:
                ordered.append(c)

    if screening_report:
        subs = screening_report.get("subscales", {})
        ranked = sorted(subs.items(), key=lambda kv: _SEVERITY_RANK.get(kv[1].get("severity", "normal"), 0), reverse=True)
        for name, info in ranked:
            sev = info.get("severity", "normal")
            if sev != "normal" and name in BY_SUBSCALE:
                add(BY_SUBSCALE[name].get(sev, []))
        if screening_report.get("professional_support_suggested"):
            add(["trusted_support", "professional_help"])
    for emotion in emotions:
        add(BY_EMOTION.get(emotion, []))
    add(DEFAULT_CATEGORIES)

    # professional-help ideas stay visible when the screening suggests them, even beyond max_items
    keep = ordered[:max_items]
    if screening_report and screening_report.get("professional_support_suggested") and "professional_help" not in keep:
        keep = keep[:max_items - 1] + ["professional_help"]
    return [CATALOG[c] for c in keep]


def tip_for_categories(categories: Iterable[str], counter: int = 0) -> Optional[Recommendation]:
    """One small suggestion to append to a supportive chat reply."""
    cats = [c for c in categories if c in CATALOG and c != "professional_help"]
    return CATALOG[cats[counter % len(cats)]] if cats else None


def format_recommendation(rec: Recommendation, include_steps: bool = True) -> str:
    text = f"**{rec.title}**"
    if include_steps:
        text += "\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(rec.steps, 1))
    return text
