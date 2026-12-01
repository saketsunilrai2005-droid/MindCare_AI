from src.recommendations.wellness_recommender import format_recommendation, recommend
from src.screening.dass21_scoring import score_responses
from src.screening.screening_report import build_report


def test_recommendations_for_high_stress_include_professional_help():
    rep = build_report(score_responses({i: 3 for i in range(1, 22)}))
    cats = [r.category for r in recommend(rep, ["stress"])]
    assert "professional_help" in cats and len(cats) <= 5


def test_recommendations_default_for_normal_scores():
    rep = build_report(score_responses({i: 0 for i in range(1, 22)}))
    recs = recommend(rep, [])
    assert recs and all("not treatment" in r.note for r in recs)
    assert "1." in format_recommendation(recs[0])


def test_recommendations_never_medical():
    from src.safety.safety_filter import is_output_safe
    rep = build_report(score_responses({i: 3 for i in range(1, 22)}))
    for r in recommend(rep, ["sadness", "anxiety"], max_items=8):
        assert is_output_safe(format_recommendation(r))
