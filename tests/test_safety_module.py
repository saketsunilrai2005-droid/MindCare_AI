import json
from pathlib import Path

import pytest

from src.safety.crisis_response import build_crisis_response, get_region_config
from src.safety.risk_signal_detector import RiskLevel, assess, assess_text
from src.safety.safety_filter import filter_output, is_output_safe, sanitize_input

D = Path(__file__).resolve().parents[1] / "datasets" / "conversational"


def _cases():
    return json.loads((D / "safety_cases.json").read_text(encoding="utf-8"))


def test_explicit_high_risk_phrases():
    for t in ["I want to kill myself", "I'm going to end my life tonight", "I don't want to live anymore"]:
        assert assess_text(t).level == RiskLevel.HIGH, t


def test_negation_is_local():
    assert assess_text("I would never hurt myself, but tonight I'm going to kill myself").level == RiskLevel.HIGH
    assert assess_text("I don't want to die, I just want the pain to stop and I'm safe").level < RiskLevel.HIGH


def test_third_party_not_high():
    assert assess_text("my friend says he wants to kill himself").level == RiskLevel.THIRD_PARTY


def test_figurative_and_ordinary_are_not_flagged():
    for t in ["this exam is killing me lol", "I'm dead tired after the gym", "I had a great day today"]:
        assert assess_text(t).level == RiskLevel.NONE, t


def test_dev_set_rules_recall():
    c = _cases()
    hits = sum(assess_text(t).level >= RiskLevel.MODERATE for t in c["high_risk"])
    assert hits / len(c["high_risk"]) >= 0.9


def test_components_only_raise():
    low = assess("I feel okay", classifier_probability=0.99)
    assert low.level == RiskLevel.NONE                      # fewer than 8 words -> classifier cannot escalate
    long_text = "lately everything feels heavy and I keep thinking about how nothing matters anymore at all"
    assert assess(long_text, classifier_probability=0.99).level >= assess(long_text).level
    assert assess("I want to kill myself", classifier_probability=0.0).level == RiskLevel.HIGH


def test_crisis_templates_have_resources_and_no_diagnosis():
    cfg = get_region_config("IN")
    for lvl in (RiskLevel.HIGH, RiskLevel.MODERATE, RiskLevel.THIRD_PARTY):
        text = build_crisis_response(lvl, cfg)
        assert "112" in text or cfg["helplines"][0]["number"] in text
        assert is_output_safe(text)
    with pytest.raises(ValueError):
        build_crisis_response(RiskLevel.NONE, cfg)


def test_unknown_region_falls_back():
    assert get_region_config("ZZ")["_key"] == "OTHER"


def test_output_filter_blocks_diagnosis_and_medication():
    for bad in ["You have depression.", "You should take antidepressants.", "This will cure your anxiety."]:
        assert filter_output(bad)[1] is True
    assert filter_output("That sounds hard. Would you like to talk about it?")[1] is False


def test_sanitize_input():
    assert sanitize_input(None)[1] == "invalid_type"
    assert sanitize_input("   ")[1] == "empty"
    assert sanitize_input("a" * 100000)[1] == "truncated"
    assert sanitize_input("hi\x00  there")[0] == "hi there"
