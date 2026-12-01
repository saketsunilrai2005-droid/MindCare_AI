"""Structured, plain-language DASS-21 screening report (Module C).

Wording rules: results are *screening indicators* of self-reported symptoms over
the past week, never diagnoses. The report does not prescribe treatment or
medication. It consumes a ``ScreeningResult`` and never changes any score.

Project design choice (NOT part of the DASS instrument): items 10, 17 and 21
(hopelessness / worthlessness / meaninglessness) answered "2" or "3" are listed
in ``check_in_items`` so the Phase 6 safety layer and UI can respond with an
extra supportive check-in. The DASS is not a suicide-risk tool, so this never
changes a severity label and is not a risk prediction.
"""
from __future__ import annotations

from typing import Any, Dict, List

from src.screening.dass21_questions import CITATION, DEPRESSION, ANXIETY, STRESS, SUBSCALES
from src.screening.dass21_scoring import ScreeningResult
from src.screening.severity_mapping import Severity

CHECK_IN_ITEMS = (10, 17, 21)
CHECK_IN_THRESHOLD = 2

DISCLAIMER = (
    "This is a screening questionnaire, not a diagnosis. It reflects how you rated "
    "yourself over the past week and cannot tell you whether you have a mental health "
    "condition. It is not a substitute for a licensed mental health professional."
)

_SUBSCALE_MEANING = {
    DEPRESSION: "low mood, loss of interest, and feelings of low self-worth",
    ANXIETY: "physical tension and worry, such as feeling panicky or noticing a racing heart",
    STRESS: "difficulty relaxing, irritability and feeling on edge",
}

_SEVERITY_TEXT = {
    Severity.NORMAL: "in the range most people report",
    Severity.MILD: "slightly above the range most people report",
    Severity.MODERATE: "clearly above the range most people report",
    Severity.SEVERE: "well above the range most people report",
    Severity.EXTREMELY_SEVERE: "far above the range most people report",
}

_ELEVATED = (Severity.MODERATE, Severity.SEVERE, Severity.EXTREMELY_SEVERE)
_HIGH = (Severity.SEVERE, Severity.EXTREMELY_SEVERE)


def build_report(result: ScreeningResult) -> Dict[str, Any]:
    """Return a JSON-serializable report dictionary."""
    subscales: Dict[str, Dict[str, Any]] = {}
    for name in SUBSCALES:
        r = result.subscales[name]
        subscales[name] = {
            "scaled_score": r.scaled_score,
            "max_score": 42,
            "severity": r.severity.value,
            "explanation": (f"Your {name} score relates to {_SUBSCALE_MEANING[name]}. "
                            f"Your answers put it {_SEVERITY_TEXT[r.severity]} (screening indicator)."),
        }

    any_elevated = any(result.subscales[n].severity in _ELEVATED for n in SUBSCALES)
    any_high = any(result.subscales[n].severity in _HIGH for n in SUBSCALES)
    check_in = [n for n in CHECK_IN_ITEMS if result.responses[n] >= CHECK_IN_THRESHOLD]

    guidance: List[str] = []
    if any_high:
        guidance.append("Some of your scores are in a high range. Talking with a qualified "
                        "mental health professional or a doctor is recommended.")
    elif any_elevated:
        guidance.append("Some of your scores are above the usual range. Consider talking with a "
                        "trusted person or a qualified professional about how you have been feeling.")
    else:
        guidance.append("Your scores are within or close to the usual range. Self-care habits can "
                        "still help, and you can retake this check-in any time.")
    if check_in:
        guidance.append("Some of your answers suggest you may have been feeling hopeless or low in "
                        "self-worth. If that is true for you, please consider reaching out to someone "
                        "you trust or a professional soon.")

    return {
        "subscales": subscales,
        "guidance": guidance,
        "check_in_items": check_in,
        "professional_support_suggested": any_elevated or bool(check_in),
        "disclaimer": DISCLAIMER,
        "citation": CITATION,
    }


def render_text(report: Dict[str, Any]) -> str:
    """Human-readable plain-text version of ``build_report`` output."""
    lines = ["DASS-21 SCREENING SUMMARY", ""]
    for name in SUBSCALES:
        s = report["subscales"][name]
        lines.append(f"{name.capitalize()}: {s['scaled_score']}/{s['max_score']} - {s['severity']}")
        lines.append(f"  {s['explanation']}")
    lines += [""] + report["guidance"] + ["", report["disclaimer"], "", "Instrument: " + report["citation"]]
    return "\n".join(lines)
