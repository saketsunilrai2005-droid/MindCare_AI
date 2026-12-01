"""Lexicon-based emotion and sentiment analysis with negation handling (Module E).

Deliberately transparent and dependency-free: a reviewed lexicon, a 3-token negation
window and intensity modifiers. It returns the dominant emotion, a valence in [-1, 1] and
an intensity in [0, 1]. It is NOT used for safety decisions (see ``src/safety``); it only
helps ranking, generic empathetic replies and wellness suggestions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

EMOTION_LEXICON: Dict[str, List[str]] = {
    "sadness": ["sad", "down", "depressed", "unhappy", "miserable", "crying", "cry", "cried", "tearful", "empty", "hopeless",
                "heartbroken", "blue", "low", "gloomy", "numb", "hurt", "hurting", "upset", "disappointed", "worthless"],
    "anxiety": ["anxious", "anxiety", "worried", "worry", "worrying", "nervous", "panic", "panicking", "scared", "afraid",
                "fear", "terrified", "uneasy", "restless", "dread", "overthinking", "tense", "racing", "freaking"],
    "stress": ["stressed", "stress", "overwhelmed", "pressure", "burnout", "burned", "exhausted", "swamped", "deadline",
               "deadlines", "overloaded", "frazzled", "stretched", "overworked", "exam", "exams", "workload"],
    "anger": ["angry", "anger", "furious", "mad", "irritated", "annoyed", "frustrated", "frustrating", "rage", "resentful",
              "fed", "livid", "hate"],
    "loneliness": ["lonely", "alone", "isolated", "ignored", "left", "friendless", "nobody", "excluded", "disconnected"],
    "grief": ["grief", "grieving", "mourning", "passed", "died", "death", "lost", "loss", "miss", "missing", "funeral"],
    "low_self_worth": ["failure", "useless", "stupid", "ugly", "inadequate", "pathetic", "burden", "loser", "ashamed",
                       "shame", "insecure", "unworthy", "incompetent", "not good enough"],
    "fatigue": ["tired", "sleepy", "fatigue", "fatigued", "drained", "insomnia", "sleepless", "lethargic", "unmotivated",
                "burnt", "worn", "sleep", "awake"],
    "joy": ["happy", "glad", "great", "good", "wonderful", "excited", "cheerful", "joy", "proud", "relieved", "better",
            "fantastic", "amazing", "calm", "peaceful", "hopeful"],
    "gratitude": ["thanks", "thank", "grateful", "appreciate", "appreciated", "thankful"],
}
NEGATIVE_EMOTIONS = {"sadness", "anxiety", "stress", "anger", "loneliness", "grief", "low_self_worth", "fatigue"}
POSITIVE_EMOTIONS = {"joy", "gratitude"}

_NEGATORS = {"not", "no", "never", "dont", "doesnt", "didnt", "isnt", "wasnt", "cant", "cannot", "wont", "aint", "barely", "hardly", "without"}
_INTENSIFIERS = {"very", "so", "really", "extremely", "totally", "completely", "incredibly", "super", "too", "constantly", "always", "terribly"}
_TOKEN_RE = re.compile(r"[a-z']+")


@dataclass(frozen=True)
class EmotionResult:
    label: str                       # dominant emotion or "neutral"
    scores: Dict[str, float] = field(default_factory=dict)
    valence: float = 0.0             # -1 (negative) .. +1 (positive)
    intensity: float = 0.0           # 0 .. 1


class EmotionAnalyzer:
    def __init__(self, lexicon: Dict[str, List[str]] = EMOTION_LEXICON) -> None:
        self._index: Dict[str, str] = {}
        for emotion, words in lexicon.items():
            for w in words:
                self._index.setdefault(w, emotion)
        self._phrases = {w: e for w, e in self._index.items() if " " in w}

    def analyze(self, text: str) -> EmotionResult:
        if not isinstance(text, str) or not text.strip():
            return EmotionResult("neutral")
        lowered = text.lower().replace("’", "'").replace("'", "")
        tokens = _TOKEN_RE.findall(lowered)
        scores: Dict[str, float] = {}
        for i, tok in enumerate(tokens):
            emotion = self._index.get(tok)
            if emotion is None:
                continue
            window = tokens[max(0, i - 3):i]
            if any(w in _NEGATORS for w in window):
                continue                                   # "not sad" is not sadness
            weight = 1.0
            if any(w in _INTENSIFIERS for w in window):
                weight = 1.5
            scores[emotion] = scores.get(emotion, 0.0) + weight
        for phrase, emotion in self._phrases.items():
            if phrase in lowered:
                scores[emotion] = scores.get(emotion, 0.0) + 1.0
        if not scores:
            return EmotionResult("neutral")
        label = max(scores, key=lambda k: (scores[k], k in NEGATIVE_EMOTIONS))
        total = sum(scores.values())
        neg = sum(v for k, v in scores.items() if k in NEGATIVE_EMOTIONS)
        pos = sum(v for k, v in scores.items() if k in POSITIVE_EMOTIONS)
        valence = (pos - neg) / total if total else 0.0
        intensity = min(1.0, total / 4.0)
        return EmotionResult(label, {k: round(v, 2) for k, v in scores.items()}, round(valence, 3), round(intensity, 3))
