"""Tests for the DASS-21 engine. Expected values are hand-computed literals, not
derived from the module's own tables, so a mistake in the tables is detected."""
import pytest

from src.screening.dass21_questions import (
    ITEMS, RESPONSE_OPTIONS, SUBSCALES, items_for, subscale_item_numbers,
)
from src.screening.dass21_scoring import ScreeningInputError, score_responses
from src.screening.screening_report import build_report, render_text
from src.screening.severity_mapping import Severity, map_severity

# Verified against two independent public copies of the DASS-21 (see questions module)
DEP, ANX, STR = (3, 5, 10, 13, 16, 17, 21), (2, 4, 7, 9, 15, 19, 20), (1, 6, 8, 11, 12, 14, 18)


def full(value=0, **overrides):
    """All 21 items set to ``value``; ``overrides`` like i5=3 patch single items."""
    r = {n: value for n in range(1, 22)}
    r.update({int(k[1:]): v for k, v in overrides.items()})
    return r


# ---------- instrument structure ----------
def test_21_items_numbered_1_to_21_with_7_per_subscale():
    assert [i.number for i in ITEMS] == list(range(1, 22))
    for s in SUBSCALES:
        assert len(items_for(s)) == 7


def test_subscale_membership_matches_verified_mapping():
    got = subscale_item_numbers()
    assert got == {"depression": DEP, "anxiety": ANX, "stress": STR}


def test_item_text_is_present_and_unique():
    texts = [i.text for i in ITEMS]
    assert all(t.strip() for t in texts) and len(set(texts)) == 21


def test_response_scale_is_0_to_3_with_official_labels():
    assert [v for v, _ in RESPONSE_OPTIONS] == [0, 1, 2, 3]
    assert RESPONSE_OPTIONS[0][1] == "Did not apply to me at all"
    assert RESPONSE_OPTIONS[3][1] == "Applied to me very much, or most of the time"


# ---------- scoring (hand-computed) ----------
def test_all_zero_gives_zero_and_normal():
    res = score_responses(full(0))
    for s in SUBSCALES:
        assert res.subscales[s].raw_sum == 0 and res.subscales[s].scaled_score == 0
        assert res.subscales[s].severity is Severity.NORMAL


def test_all_three_gives_maximum_42_and_extremely_severe():
    res = score_responses(full(3))
    for s in SUBSCALES:
        assert res.subscales[s].raw_sum == 21 and res.subscales[s].scaled_score == 42
        assert res.subscales[s].severity is Severity.EXTREMELY_SEVERE


def test_doubling_depression_all_ones():
    # 7 items x 1 = 7 -> x2 = 14 -> moderate (14-20)
    res = score_responses({**full(0), **{n: 1 for n in DEP}})
    d = res.subscales["depression"]
    assert (d.raw_sum, d.scaled_score, d.severity) == (7, 14, Severity.MODERATE)
    assert res.subscales["anxiety"].scaled_score == 0 and res.subscales["stress"].scaled_score == 0


def test_anxiety_all_twos():
    # 7 x 2 = 14 -> x2 = 28 -> extremely severe (20+)
    res = score_responses({**full(0), **{n: 2 for n in ANX}})
    a = res.subscales["anxiety"]
    assert (a.raw_sum, a.scaled_score, a.severity) == (14, 28, Severity.EXTREMELY_SEVERE)


def test_stress_three_items():
    # 3 items x 1 = 3 -> 6 -> normal
    res = score_responses({**full(0), 1: 1, 6: 1, 8: 1})
    s = res.subscales["stress"]
    assert (s.raw_sum, s.scaled_score, s.severity) == (3, 6, Severity.NORMAL)


def test_mixed_profile():
    # depression raw 4 -> 8 normal; anxiety raw 5 -> 10 moderate; stress raw 10 -> 20 moderate
    r = full(0)
    r.update({3: 2, 5: 2})                    # depression 4
    r.update({2: 3, 4: 2})                    # anxiety 5
    r.update({1: 3, 6: 3, 8: 2, 11: 2})       # stress 10
    res = score_responses(r)
    assert [res.subscales[s].scaled_score for s in SUBSCALES] == [8, 10, 20]
    assert [res.subscales[s].severity for s in SUBSCALES] == [Severity.NORMAL, Severity.MODERATE, Severity.MODERATE]


def test_each_item_affects_only_its_own_subscale():
    for n in range(1, 22):
        res = score_responses({**full(0), n: 3})
        owner = next(i.subscale for i in ITEMS if i.number == n)
        for s in SUBSCALES:
            assert res.subscales[s].scaled_score == (6 if s == owner else 0)


# ---------- severity boundaries (hand-written from the published table) ----------
@pytest.mark.parametrize("scale,score,expected", [
    ("depression", 9, "normal"), ("depression", 10, "mild"), ("depression", 13, "mild"),
    ("depression", 14, "moderate"), ("depression", 20, "moderate"), ("depression", 21, "severe"),
    ("depression", 27, "severe"), ("depression", 28, "extremely severe"),
    ("anxiety", 7, "normal"), ("anxiety", 8, "mild"), ("anxiety", 9, "mild"),
    ("anxiety", 10, "moderate"), ("anxiety", 14, "moderate"), ("anxiety", 15, "severe"),
    ("anxiety", 19, "severe"), ("anxiety", 20, "extremely severe"),
    ("stress", 14, "normal"), ("stress", 15, "mild"), ("stress", 18, "mild"),
    ("stress", 19, "moderate"), ("stress", 25, "moderate"), ("stress", 26, "severe"),
    ("stress", 33, "severe"), ("stress", 34, "extremely severe"),
    ("depression", 0, "normal"), ("depression", 42, "extremely severe"),
])
def test_severity_boundaries(scale, score, expected):
    assert map_severity(scale, score).value == expected


@pytest.mark.parametrize("bad", [-1, 43, 100])
def test_severity_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        map_severity("stress", bad)


@pytest.mark.parametrize("bad", [1.5, "10", None, True])
def test_severity_rejects_non_int(bad):
    with pytest.raises(TypeError):
        map_severity("stress", bad)


def test_severity_rejects_unknown_subscale():
    with pytest.raises(ValueError):
        map_severity("mania", 5)


# ---------- invalid input ----------
def test_missing_answers_are_all_reported():
    r = full(1)
    del r[4], r[19]
    with pytest.raises(ScreeningInputError) as exc:
        score_responses(r)
    assert any("[4, 19]" in p for p in exc.value.problems)


@pytest.mark.parametrize("bad_value", [4, -1, 1.5, "2", None, True, [1]])
def test_invalid_values_rejected(bad_value):
    with pytest.raises(ScreeningInputError):
        score_responses(full(1, i7=bad_value))


def test_unknown_and_non_integer_keys_rejected():
    for extra in ({22: 1}, {0: 1}, {"1": 1}, {True: 1}):
        r = full(1)
        r.pop(1, None)
        r.update(extra)
        with pytest.raises(ScreeningInputError):
            score_responses(r)


@pytest.mark.parametrize("bad", [None, [], "abc", 42, {}, [1] * 21])
def test_non_mapping_or_empty_input_rejected(bad):
    with pytest.raises(ScreeningInputError):
        score_responses(bad)


def test_input_not_mutated_and_result_is_copy():
    r = full(1)
    snapshot = dict(r)
    res = score_responses(r)
    assert r == snapshot
    res.responses[1] = 3
    assert r[1] == 1


# ---------- report ----------
def test_report_never_claims_diagnosis_and_has_disclaimer():
    text = render_text(build_report(score_responses(full(3)))).lower()
    assert "not a diagnosis" in text
    for banned in ("you have depression", "you are depressed", "diagnosed with", "medication"):
        assert banned not in text


def test_report_low_scores_no_professional_suggestion():
    rep = build_report(score_responses(full(0)))
    assert rep["professional_support_suggested"] is False and rep["check_in_items"] == []


def test_report_high_scores_suggest_professional_support():
    rep = build_report(score_responses(full(3)))
    assert rep["professional_support_suggested"] is True
    assert rep["subscales"]["depression"]["severity"] == "extremely severe"


def test_check_in_items_flag_hopelessness_answers_without_changing_severity():
    base = score_responses(full(0))
    flagged = score_responses({**full(0), 21: 2})
    rep_base, rep = build_report(base), build_report(flagged)
    assert rep["check_in_items"] == [21] and rep_base["check_in_items"] == []
    assert rep["professional_support_suggested"] is True
    assert flagged.subscales["depression"].severity is Severity.NORMAL    # item 21 x2 -> 4 -> still normal


def test_report_is_json_serializable():
    import json
    json.dumps(build_report(score_responses(full(2))))
    json.dumps(score_responses(full(2)).to_dict())
