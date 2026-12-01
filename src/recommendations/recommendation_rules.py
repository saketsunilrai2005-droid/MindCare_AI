"""Non-clinical wellness suggestions and the rules that choose them (Module G).

Rules for this content: ideas, never prescriptions. No medication, no diagnosis, no claim
that any activity treats or cures a condition. Wording uses "may help some people".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Recommendation:
    category: str
    title: str
    steps: Tuple[str, ...]
    note: str = "This is a self-care idea that may help some people. It is not treatment."


CATALOG: Dict[str, Recommendation] = {
    "grounding": Recommendation("grounding", "5-4-3-2-1 grounding", (
        "Look around and name 5 things you can see.", "Notice 4 things you can touch.",
        "Listen for 3 things you can hear.", "Find 2 things you can smell.", "Name 1 thing you can taste.")),
    "breathing": Recommendation("breathing", "Slow breathing", (
        "Sit comfortably and relax your shoulders.", "Breathe in gently through your nose for about 4 counts.",
        "Breathe out slowly through your mouth for about 6 counts.", "Repeat for 2-3 minutes, at a pace that feels comfortable.")),
    "journaling": Recommendation("journaling", "Write it out", (
        "Set a timer for 5 minutes.", "Write whatever is on your mind without editing.",
        "Underline one thing that is within your control today.")),
    "sleep": Recommendation("sleep", "Gentle sleep routine", (
        "Try to keep a regular bedtime and wake time.", "Put screens away 30-60 minutes before bed.",
        "Keep the room dark and cool, and avoid heavy meals late at night.")),
    "physical_activity": Recommendation("physical_activity", "A short walk", (
        "Step outside for 10-15 minutes, at an easy pace.", "Notice what you see and hear around you.",
        "Stretching or any movement you enjoy counts too.")),
    "mindfulness": Recommendation("mindfulness", "One-minute mindful pause", (
        "Pause and notice your feet on the floor.", "Follow your breath for one minute.",
        "When your mind wanders, gently return to your breath without judging yourself.")),
    "trusted_support": Recommendation("trusted_support", "Reach out to someone you trust", (
        "Think of one person who usually makes you feel heard.", "Send them a short message such as 'I've had a hard week, can we talk?'",
        "You don't need the perfect words, just a start.")),
    "professional_help": Recommendation("professional_help", "Consider speaking with a professional", (
        "A doctor, counsellor or licensed mental health professional can talk through what you are experiencing.",
        "Your college or workplace may offer free counselling.", "Writing down what you've noticed can help you start the conversation.")),
}

# severity (DASS band) -> ordered categories, per subscale
BY_SUBSCALE: Dict[str, Dict[str, List[str]]] = {
    "stress":     {"mild": ["breathing", "physical_activity"], "moderate": ["breathing", "grounding", "physical_activity", "sleep"],
                   "severe": ["breathing", "grounding", "trusted_support", "professional_help"],
                   "extremely severe": ["breathing", "trusted_support", "professional_help"]},
    "anxiety":    {"mild": ["breathing", "mindfulness"], "moderate": ["grounding", "breathing", "mindfulness", "sleep"],
                   "severe": ["grounding", "breathing", "trusted_support", "professional_help"],
                   "extremely severe": ["grounding", "trusted_support", "professional_help"]},
    "depression": {"mild": ["physical_activity", "journaling"], "moderate": ["physical_activity", "journaling", "trusted_support", "sleep"],
                   "severe": ["trusted_support", "professional_help", "physical_activity", "journaling"],
                   "extremely severe": ["trusted_support", "professional_help"]},
}

BY_EMOTION: Dict[str, List[str]] = {
    "sadness": ["journaling", "trusted_support", "physical_activity"],
    "anxiety": ["grounding", "breathing", "mindfulness"],
    "stress": ["breathing", "physical_activity", "journaling"],
    "anger": ["breathing", "physical_activity", "journaling"],
    "loneliness": ["trusted_support", "physical_activity"],
    "grief": ["journaling", "trusted_support"],
    "low_self_worth": ["journaling", "trusted_support", "mindfulness"],
    "fatigue": ["sleep", "physical_activity", "mindfulness"],
    "joy": ["mindfulness", "journaling"],
}

DEFAULT_CATEGORIES: List[str] = ["breathing", "mindfulness", "physical_activity", "sleep"]
