import numpy as np
import pytest

from src.chatbot.conversation_manager import Conversation
from src.chatbot.embedding_generator import TfidfEncoder
from src.chatbot.emotion_analyzer import EmotionAnalyzer
from src.chatbot.fallback_handler import is_backchannel
from src.chatbot.knowledge_base import KnowledgeBase
from src.chatbot.response_retriever import ResponseRetriever
from src.chatbot.similarity_engine import cosine_matrix
from src.config.settings import resolve_root


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase.load(resolve_root() / "datasets" / "conversational" / "knowledge_base.json")


@pytest.fixture(scope="module")
def retriever(kb):
    enc = TfidfEncoder().fit([p for p, _ in kb.prompt_pairs("train")])
    return ResponseRetriever(kb, enc, threshold=0.35, emotion_bonus=0.2)


def test_kb_structure(kb):
    assert len(kb) >= 20
    for iid in kb.intents:
        assert len(kb.responses(iid)) >= 1
        assert len(kb.prompt_pairs("train")) > 100


def test_no_prompt_leaks_between_splits(kb):
    sets = {s: {p.lower().strip() for p, _ in kb.prompt_pairs(s)} for s in ("train", "validation", "test")}
    assert not sets["train"] & sets["test"]
    assert not sets["train"] & sets["validation"]


def test_cosine_identity_and_range():
    a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    m = cosine_matrix(a, a)
    assert np.allclose(np.diag(m), 1.0) and m.max() <= 1.0001


def test_encoder_unit_norm(kb):
    enc = TfidfEncoder().fit([p for p, _ in kb.prompt_pairs("train")])
    v = enc.encode(["I feel very anxious", "hello"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)


def test_retriever_exact_prompt_is_accepted(kb, retriever):
    text, intent = kb.prompt_pairs("train")[0]
    r = retriever.retrieve(text)
    assert r.accepted and r.intent_id == intent and r.response


def test_retriever_empty_and_gibberish(retriever):
    assert retriever.retrieve("").accepted is False
    assert retriever.retrieve("zxqv wkjh qqq").accepted is False


def test_emotion_analyzer():
    a = EmotionAnalyzer()
    assert a.analyze("I am so anxious and worried").label == "anxiety"
    assert a.analyze("the table is brown").label == "neutral"
    assert a.analyze("I am not sad at all").label != "sadness"
    assert a.analyze("").label == "neutral"


def test_conversation_context_and_memory_limit():
    c = Conversation(max_turns=4)
    c.add_user("I have exams and feel stressed"); c.add_assistant("ok"); c.add_user("yes it is")
    assert "exams" in c.contextual_query("yes it is")
    for i in range(10):
        c.add_user(f"m{i}")
    assert len(c.turns) == 4
    c.clear(); assert len(c.turns) == 0


def test_backchannel():
    assert is_backchannel("ok") and not is_backchannel("I feel terrible today")
