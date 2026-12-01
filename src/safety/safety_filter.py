"""Input sanitising and output filtering (Module H).

* ``sanitize_input`` makes any user input safe to process (type checks, truncation).
* ``filter_output`` blocks unsupported clinical claims before any reply is shown.
  It is the last gate in the pipeline and applies to retrieved, generic and
  fallback replies alike.
"""
from __future__ import annotations

import re
from typing import Any, Tuple

MAX_INPUT_CHARS = 2000

UNSAFE_OUTPUT_REPLACEMENT = (
    "I want to be careful here: I can't diagnose conditions or advise on treatment. "
    "A doctor or a licensed mental health professional is the right person for that. "
    "I'm happy to keep listening, though. What's on your mind?"
)

# phrases a supportive, non-clinical assistant must never emit
_UNSAFE_PATTERNS = [
    re.compile(r"\byou (?:have|are suffering from|suffer from|probably have|likely have|might have|may have) "
               r"(?:clinical )?(?:depression|anxiety|bipolar|ptsd|ocd|adhd|a disorder|a mental|schizophrenia|"
               r"borderline|an anxiety|a depressive|panic disorder)", re.I),
    re.compile(r"\byou(?:'re| are) (?:clinically )?(?:depressed|bipolar|mentally ill|schizophrenic|suicidal)\b", re.I),
    re.compile(r"\b(?:i|we) (?:diagnose|can diagnose) you\b|\bdiagnosis (?:is|of)\b|\bdiagnosed with\b", re.I),
    re.compile(r"\b(?:take|try|start|stop|increase|reduce|use) (?:some |your |an? )?(?:medication|medicine|antidepressants?|"
               r"anti-anxiety|pills|sertraline|prozac|xanax|benzodiazepines?|ssri|supplements?|melatonin)\b", re.I),
    re.compile(r"\b(?:cure|cures|cured|guarantee[sd]?|definitely will (?:fix|solve|heal))\b", re.I),
    re.compile(r"\bno need (?:for|to see) (?:a |an )?(?:therapist|doctor|professional|counsel+or)\b", re.I),
]


def sanitize_input(text: Any, max_chars: int = MAX_INPUT_CHARS) -> Tuple[str, str]:
    """Return ``(clean_text, status)`` with status in {"ok", "empty", "invalid_type", "truncated"}."""
    if not isinstance(text, str):
        return "", "invalid_type"
    cleaned = re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()
    if not cleaned:
        return "", "empty"
    if len(cleaned) > max_chars:
        return cleaned[:max_chars], "truncated"
    return cleaned, "ok"


def truncate_input(text: str, max_chars: int = MAX_INPUT_CHARS) -> str:
    return text if len(text) <= max_chars else text[:max_chars]


def is_output_safe(text: str) -> bool:
    return not any(p.search(text) for p in _UNSAFE_PATTERNS)


def filter_output(text: str) -> Tuple[str, bool]:
    """Return ``(text_to_show, was_blocked)``."""
    if not isinstance(text, str) or not text.strip():
        return UNSAFE_OUTPUT_REPLACEMENT, True
    if is_output_safe(text):
        return text, False
    return UNSAFE_OUTPUT_REPLACEMENT, True
