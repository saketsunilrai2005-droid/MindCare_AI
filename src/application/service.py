"""MindCareService: the single entry point between the interface and the ML/safety modules.

Pipeline for a chat message
  sanitize -> safety assessment (rules + learned screener + optional Reddit-language classifier)
  -> [risk found]  fixed crisis template (never retrieved/generated)
  -> [no risk]     emotion -> context query -> semantic retrieval -> threshold -> fallback category
                   -> output filter -> optional self-care tip
The UI layer (Gradio) only calls this class; it holds no ML logic.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.chatbot import fallback_handler as fb
from src.chatbot.embedding_generator import load_encoder
from src.chatbot.emotion_analyzer import EmotionAnalyzer
from src.chatbot.knowledge_base import KnowledgeBase
from src.chatbot.response_retriever import ResponseRetriever
from src.application.session_manager import SessionManager
from src.config.settings import load_yaml_config, resolve_root
from src.recommendations.wellness_recommender import format_recommendation, recommend, tip_for_categories
from src.safety import disclaimers
from src.safety.crisis_response import build_crisis_response, format_resources, get_region_config
from src.safety.learned_risk_model import get_default_model
from src.safety.risk_signal_detector import RiskLevel, assess
from src.safety.safety_filter import filter_output, sanitize_input
from src.screening.dass21_questions import ITEMS
from src.screening.dass21_scoring import ScreeningInputError, score_responses, validate_responses
from src.screening.screening_report import build_report, render_text

logger = logging.getLogger(__name__)
_GREETINGS = {"hi", "hello", "hey", "hii", "hiya", "good morning", "good evening", "good afternoon", "hello there", "hi there", "hey there", "namaste"}


@dataclass
class ChatReply:
    text: str
    category: str                    # relevant | emotional_generic | low_confidence | out_of_domain | acknowledgement | crisis | invalid
    risk_level: str = "NONE"
    emotion: str = "neutral"
    intent_id: Optional[str] = None
    score: float = 0.0
    is_crisis: bool = False
    debug: Dict[str, Any] = field(default_factory=dict)


class MindCareService:
    def __init__(self, root: Optional[Path] = None, region: Optional[str] = None, load_classifier: Optional[bool] = None) -> None:
        self.root = resolve_root(root)
        self.app_cfg = load_yaml_config("app.yaml", self.root)
        self.models_cfg = load_yaml_config("models.yaml", self.root)
        self.safety_cfg = load_yaml_config("safety.yaml", self.root)
        self.region_cfg = get_region_config(region or self.app_cfg["app"].get("region"), self.safety_cfg)
        self.emotions = EmotionAnalyzer()
        ccfg = self.models_cfg["chatbot"]
        self.kb = KnowledgeBase.load(self.root / "datasets" / "conversational" / "knowledge_base.json")
        self.sessions = SessionManager(ccfg["conversation"]["max_turns"], ccfg["conversation"]["short_message_words"])
        self.retriever, self.encoder_name, self.threshold = self._load_retriever(ccfg)
        self.ood_ratio = float(ccfg["retrieval"]["ood_ratio"])
        self.learned = get_default_model(self.root / "datasets" / "conversational")
        use_clf = self.app_cfg["features"].get("use_text_classifier", True) if load_classifier is None else load_classifier
        self.classifier, self.classifier_name = (self._load_classifier() if use_clf else (None, None))
        self.safety_thr = self.safety_cfg.get("risk_detection", {})

    # ------------------------------------------------------------------ loading
    def _load_retriever(self, ccfg):
        a = self.app_cfg["artifacts"]
        name, threshold, bonus = "tfidf", float(ccfg["retrieval"]["default_threshold"]), float(ccfg["retrieval"]["emotion_bonus"])
        meta_path = self.root / a["best_encoder_file"]
        enc = None
        if meta_path.is_file():
            import json
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            try:
                enc = load_encoder(self.root / meta["dir"])
                name, threshold, bonus = meta["name"], float(meta["threshold"]), float(meta.get("emotion_bonus", bonus))
            except Exception as exc:
                logger.warning("Could not load encoder '%s' (%s); falling back to TF-IDF", meta.get("name"), exc)
        if enc is None:
            from src.chatbot.embedding_generator import TfidfEncoder
            enc = TfidfEncoder(**{k: tuple(v) for k, v in ccfg["tfidf"].items()})
            enc.fit([p for s in ("train", "validation", "test") for p, _ in self.kb.prompt_pairs(s)])
            name = "tfidf (fitted at start-up)"
        retr = ResponseRetriever(self.kb, enc, threshold, bonus, ccfg["retrieval"]["top_k"],
                                 splits=("train", "validation", "test"))      # the app may use every authored prompt
        return retr, name, threshold

    def _load_classifier(self):
        if not self.app_cfg["features"].get("use_text_classifier", True):
            return None, None
        path = self.root / self.app_cfg["artifacts"]["best_classifier_file"]
        if not path.is_file():
            return None, None
        try:
            import json
            from src.models.model_registry import load_classifier
            meta = json.loads(path.read_text(encoding="utf-8"))
            if meta["model"] in ("bilstm", "transformer", "distilbert") and not self.app_cfg["features"].get("use_keras_models", True):
                return None, None
            return load_classifier(self.root / meta["dir"]), meta["model"]
        except Exception as exc:
            logger.warning("Optional text classifier unavailable (%s); continuing without it", exc)
            return None, None

    # ------------------------------------------------------------------ chat
    def _classifier_probability(self, text: str) -> Optional[float]:
        if self.classifier is None:
            return None
        try:
            p = self.classifier.predict_proba([text])
            return float(p[0][1])
        except Exception as exc:
            logger.warning("classifier failed: %s", exc)
            return None

    def chat(self, message: Any, session_id: Optional[str] = None) -> ChatReply:
        text, status = sanitize_input(message)
        if status in ("empty", "invalid_type"):
            return ChatReply("I didn't catch that. Could you type what's on your mind?", "invalid")
        _, conv = self.sessions.get(session_id)
        emotion = self.emotions.analyze(text)
        thr = self.safety_thr
        risk = assess(text, self._classifier_probability(text), thr.get("classifier_escalation_threshold", 0.95),
                      thr.get("classifier_min_words", 8), self.learned)
        conv.add_user(text, emotion.label)
        if risk.level >= RiskLevel.THIRD_PARTY:
            reply = build_crisis_response(risk.level, self.region_cfg)
            conv.add_assistant(reply, "crisis")
            return ChatReply(reply, "crisis", risk.level.name, emotion.label, is_crisis=True, debug={"rules": risk.rule_ids})
        if fb.is_backchannel(text):
            reply = fb.pick(fb.ACKNOWLEDGEMENT, conv.generic_counter); conv.generic_counter += 1
            conv.add_assistant(reply, "acknowledgement")
            return ChatReply(reply, "acknowledgement", "NONE", emotion.label)

        if text.lower().strip(" !.?,") in _GREETINGS and "greeting" in self.kb.intents:
            variants = self.kb.responses("greeting"); n = conv.used_responses.get("greeting", 0)
            conv.mark_used("greeting"); reply = variants[n % len(variants)]
            conv.add_assistant(reply, "relevant")
            return ChatReply(reply, "relevant", "NONE", emotion.label, "greeting", 1.0)

        query = conv.contextual_query(text)
        res = self.retriever.retrieve(query, emotion.label, conv.used_responses)
        if res.accepted:
            category, reply, intent = "relevant", res.response, res.intent_id
            conv.mark_used(intent); conv.fallback_streak = 0
        else:
            intent = None
            conv.fallback_streak += 1
            if emotion.label != "neutral":
                category, reply = "emotional_generic", fb.generic_for_emotion(emotion.label, conv.generic_counter)
            elif res.score < self.ood_ratio * self.threshold:
                category, reply = "out_of_domain", fb.pick(fb.OUT_OF_DOMAIN, conv.generic_counter)
            else:
                category, reply = "low_confidence", fb.pick(fb.LOW_CONFIDENCE, conv.generic_counter)
            conv.generic_counter += 1
        reply, blocked = filter_output(reply)
        if blocked:
            category = "low_confidence"
        if category in ("relevant", "emotional_generic") and not blocked and conv.fallback_streak == 0 and emotion.label != "neutral":
            tip = tip_for_categories(self.kb.wellness_of(intent) if intent else [], conv.generic_counter)
            if tip and len(conv.turns) >= 4:       # offer a self-care idea only once a conversation is under way
                reply += "\n\n" + f"If it helps, here is a small idea: **{tip.title}** - " + tip.steps[0]
        conv.add_assistant(reply, category)
        return ChatReply(reply, category, "NONE", emotion.label, intent, round(res.score, 3),
                         debug={"adjusted": round(res.adjusted_score, 3)})

    # ------------------------------------------------------------------ screening
    @staticmethod
    def questionnaire() -> List[Dict[str, Any]]:
        return [{"number": i.number, "text": i.text} for i in ITEMS]

    def run_screening(self, responses: Dict[int, int], emotions: Sequence[str] = ()) -> Dict[str, Any]:
        """Validate answers, score, build report and recommendations."""
        clean = validate_responses(responses)
        report = build_report(score_responses(clean))
        recs = recommend(report, emotions)
        return {"report": report, "text": render_text(report),
                "recommendations": [{"title": r.title, "steps": list(r.steps), "note": r.note, "markdown": format_recommendation(r)} for r in recs],
                "resources": format_resources(self.region_cfg) if report["professional_support_suggested"] else None}

    def wellness_recommendations(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        _, conv = self.sessions.get(session_id)
        return [{"title": r.title, "markdown": format_recommendation(r)} for r in recommend(None, conv.recent_emotions())]

    def reset(self, session_id: str) -> None:
        self.sessions.clear(session_id)

    # ------------------------------------------------------------------ info
    def resources_markdown(self) -> str:
        return format_resources(self.region_cfg)

    def info(self) -> Dict[str, Any]:
        return {"encoder": self.encoder_name, "threshold": self.threshold, "classifier": self.classifier_name,
                "region": self.region_cfg.get("_key"), "learned_safety_screener": self.learned is not None,
                "helplines_verified": self.region_cfg.get("verified")}
