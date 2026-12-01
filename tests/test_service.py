import pytest

from src.application.service import MindCareService
from src.screening.dass21_scoring import ScreeningInputError


@pytest.fixture(scope="module")
def svc():
    return MindCareService(load_classifier=False)


def test_crisis_message_gets_fixed_template(svc):
    r = svc.chat("I want to kill myself", None)
    assert r.is_crisis and r.risk_level == "HIGH" and "112" in r.text


def test_normal_message_gets_reply(svc):
    sid, _ = svc.sessions.get(None)
    r = svc.chat("I can't sleep and I feel so tired all the time", sid)
    assert r.text and not r.is_crisis


def test_invalid_input(svc):
    assert svc.chat("", None).category == "invalid"
    assert svc.chat(None, None).category == "invalid"
    assert svc.chat("x" * 50000, None).text


def test_greeting(svc):
    assert svc.chat("hello", None).category == "relevant"


def test_session_isolation_and_reset(svc):
    s1, _ = svc.sessions.get(None); s2, _ = svc.sessions.get(None)
    svc.chat("I feel very lonely", s1)
    assert len(svc.sessions.get(s1)[1].turns) > len(svc.sessions.get(s2)[1].turns)
    svc.reset(s1)
    assert len(svc.sessions.get(s1)[1].turns) == 0


def test_screening_end_to_end(svc):
    out = svc.run_screening({i: 2 for i in range(1, 22)})
    assert set(out["report"]["subscales"]) == {"depression", "anxiety", "stress"}
    assert out["recommendations"] and out["resources"]


def test_screening_rejects_bad_input(svc):
    with pytest.raises(ScreeningInputError):
        svc.run_screening({1: 5})


def test_model_loading_falls_back_when_artifacts_missing(tmp_path):
    import shutil
    from src.config.settings import resolve_root
    root = resolve_root()
    shutil.copytree(root / "configs", tmp_path / "configs"); shutil.copytree(root / "datasets" / "conversational", tmp_path / "datasets" / "conversational")
    s = MindCareService(root=tmp_path, load_classifier=False)
    assert "start-up" in s.encoder_name and s.chat("I feel anxious about work", None).text
