"""DASS-21 scoring (Module C).

Pure arithmetic: no neural network, chatbot or UI code is imported here, and no
other component may modify these scores.

Procedure (UNSW DASS FAQ 8 / 30):
1. every one of the 21 items must be answered with an integer 0-3;
2. sum the 7 items of each subscale;
3. multiply each subscale sum by 2 (to be comparable with the full DASS-42);
4. map the doubled score to a severity band (``severity_mapping``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping

from src.screening.dass21_questions import (
    ITEM_NUMBERS, MAX_RESPONSE, MIN_RESPONSE, SUBSCALES, items_for,
)
from src.screening.severity_mapping import Severity, map_severity

SCORE_MULTIPLIER = 2


class ScreeningInputError(ValueError):
    """Raised when questionnaire responses are incomplete or invalid.

    ``problems`` lists every issue found, so a UI can show them all at once.
    """

    def __init__(self, problems: List[str]) -> None:
        self.problems = problems
        super().__init__("Invalid DASS-21 responses: " + "; ".join(problems))


@dataclass(frozen=True)
class SubscaleResult:
    subscale: str
    raw_sum: int          # 0-21
    scaled_score: int     # raw_sum x 2, 0-42
    severity: Severity


@dataclass(frozen=True)
class ScreeningResult:
    responses: Dict[int, int]
    subscales: Dict[str, SubscaleResult]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "responses": dict(self.responses),
            "subscales": {
                name: {"raw_sum": r.raw_sum, "scaled_score": r.scaled_score,
                       "severity": r.severity.value}
                for name, r in self.subscales.items()
            },
        }


def validate_responses(responses: Any) -> Dict[int, int]:
    """Check ``responses`` and return a clean ``{item_number: value}`` dict.

    Rejects: non-mappings, missing items, unknown item numbers, non-integer
    values (including bool, float and numeric strings) and values outside 0-3.
    """
    if not isinstance(responses, Mapping):
        raise ScreeningInputError([f"responses must be a mapping, got {type(responses).__name__}"])

    problems: List[str] = []
    expected = set(ITEM_NUMBERS)
    present = set()
    for key in responses:
        if isinstance(key, bool) or not isinstance(key, int):
            problems.append(f"item key {key!r} is not an integer item number")
        elif key not in expected:
            problems.append(f"unknown item number {key}")
        else:
            present.add(key)

    missing = sorted(expected - present)
    if missing:
        problems.append(f"missing answers for items {missing}")

    clean: Dict[int, int] = {}
    for number in sorted(present):
        value = responses[number]
        if isinstance(value, bool) or not isinstance(value, int):
            problems.append(f"item {number}: value {value!r} is not an integer {MIN_RESPONSE}-{MAX_RESPONSE}")
        elif not MIN_RESPONSE <= value <= MAX_RESPONSE:
            problems.append(f"item {number}: value {value} outside {MIN_RESPONSE}-{MAX_RESPONSE}")
        else:
            clean[number] = value

    if problems:
        raise ScreeningInputError(problems)
    return clean


def score_responses(responses: Mapping[int, int]) -> ScreeningResult:
    """Score a complete DASS-21 response set."""
    clean = validate_responses(responses)
    results: Dict[str, SubscaleResult] = {}
    for subscale in SUBSCALES:
        raw = sum(clean[item.number] for item in items_for(subscale))
        scaled = raw * SCORE_MULTIPLIER
        results[subscale] = SubscaleResult(subscale, raw, scaled, map_severity(subscale, scaled))
    return ScreeningResult(responses=clean, subscales=results)
