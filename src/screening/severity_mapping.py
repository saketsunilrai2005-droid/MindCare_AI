"""DASS-21 severity bands (Module C).

Bands apply to the DOUBLED subscale score (sum of 7 items x 2, range 0-42).

Provenance: the official UNSW FAQ says the cut-offs are published only in the
(paid) DASS manual, which was not consulted. The values below are those given in
the project's reference paper (Paper 2, Table 1) and independently match two
public copies: a health-service scoring sheet (doubled scores) and a council
scoring guide that lists the same bands halved for the 21-item raw sums. Cite
Lovibond & Lovibond (1995) for the bands. These are descriptive labels for
screening, never diagnoses.

Each tuple is the INCLUSIVE upper bound of
(normal, mild, moderate, severe); anything above is "extremely severe".
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, Tuple

from src.screening.dass21_questions import ANXIETY, DEPRESSION, STRESS, SUBSCALES

MAX_SCALED_SCORE = 42  # 7 items x max response 3 x multiplier 2


class Severity(str, Enum):
    NORMAL = "normal"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    EXTREMELY_SEVERE = "extremely severe"


_ORDER = (Severity.NORMAL, Severity.MILD, Severity.MODERATE, Severity.SEVERE)

UPPER_BOUNDS: Dict[str, Tuple[int, int, int, int]] = {
    DEPRESSION: (9, 13, 20, 27),    # 0-9, 10-13, 14-20, 21-27, 28+
    ANXIETY: (7, 9, 14, 19),        # 0-7, 8-9, 10-14, 15-19, 20+
    STRESS: (14, 18, 25, 33),       # 0-14, 15-18, 19-25, 26-33, 34+
}


def map_severity(subscale: str, scaled_score: int) -> Severity:
    """Return the severity band for a doubled subscale score."""
    if subscale not in SUBSCALES:
        raise ValueError(f"Unknown subscale '{subscale}'. Expected one of {SUBSCALES}")
    if isinstance(scaled_score, bool) or not isinstance(scaled_score, int):
        raise TypeError(f"scaled_score must be an int, got {type(scaled_score).__name__}")
    if not 0 <= scaled_score <= MAX_SCALED_SCORE:
        raise ValueError(f"scaled_score must be in 0..{MAX_SCALED_SCORE}, got {scaled_score}")
    for bound, label in zip(UPPER_BOUNDS[subscale], _ORDER):
        if scaled_score <= bound:
            return label
    return Severity.EXTREMELY_SEVERE
