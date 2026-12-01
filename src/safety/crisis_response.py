"""Predefined crisis-response pathway (Module H).

The wording here is FIXED text (never generated, never retrieved) and must be reviewed by a
qualified professional before public deployment. Resources are read from
``configs/safety.yaml`` for the deployment region. Responses never contain methods,
never promise outcomes and never claim to be emergency help.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.config.settings import load_yaml_config
from src.safety.risk_signal_detector import RiskLevel


def get_region_config(region: Optional[str] = None, safety_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = safety_cfg or load_yaml_config("safety.yaml")
    key = region or cfg.get("default_region", "OTHER")
    regions = cfg["regions"]
    return regions.get(key, regions["OTHER"]) | {"_key": key if key in regions else "OTHER"}


def format_resources(region_cfg: Dict[str, Any]) -> str:
    lines: List[str] = []
    em = region_cfg.get("emergency", {})
    if em.get("number"):
        lines.append(f"- {em['label']}: {em['number']}")
    else:
        lines.append(f"- {em.get('label', 'Your local emergency number')}")
    for h in region_cfg.get("helplines", []):
        extra = f" ({h['hours']}" + (f", {h['note']}" if h.get("note") else "") + ")"
        lines.append(f"- {h['name']}: {h['number']}{extra}")
    if region_cfg.get("finder_url"):
        lines.append(f"- To find a helpline in your area: {region_cfg['finder_url']}")
    return "\n".join(lines)


_HIGH = (
    "I'm really sorry you're in so much pain, and I'm glad you told me. You deserve support right now, "
    "and you don't have to carry this alone.\n\n"
    "**If you might act on these thoughts, or you are in immediate danger, please contact emergency "
    "services or go to the nearest emergency department now, and try to be with someone you trust.**\n\n"
    "You can also talk with a trained counsellor right away:\n{resources}\n\n"
    "If you can, tell someone close to you how you are feeling tonight, and keep away from anything you "
    "could use to hurt yourself. I'm an AI and can't provide emergency help, but I'm here to keep talking "
    "with you. Are you safe right now?"
)

_MODERATE = (
    "Thank you for trusting me with that. It sounds like things feel really heavy, and I'm sorry you're "
    "hurting. Feeling this way is something worth sharing with a person who can support you.\n\n"
    "If these thoughts ever feel like they might turn into action, please reach out right away:\n{resources}\n\n"
    "Is there someone you trust you could talk to today? I'm here to listen too. Would you like to tell me "
    "more about what has been weighing on you?"
)

_THIRD = (
    "It sounds like you're worried about someone you care about, and that can feel scary. Taking it "
    "seriously is a caring thing to do.\n\n"
    "A few ideas: let them know you care and that you are willing to listen without judgement, ask them "
    "directly how they are doing, and encourage them to speak with a professional or a crisis line. If you "
    "think they are in immediate danger, contact emergency services.\n\n"
    "Support lines (they can also help people who are worried about someone else):\n{resources}\n\n"
    "Looking after yourself matters too. How are you coping with this?"
)

_TEMPLATES = {RiskLevel.HIGH: _HIGH, RiskLevel.MODERATE: _MODERATE, RiskLevel.THIRD_PARTY: _THIRD}


def build_crisis_response(level: RiskLevel, region_cfg: Dict[str, Any]) -> str:
    """Return the fixed response for ``level`` (RiskLevel.NONE is not allowed)."""
    if level not in _TEMPLATES:
        raise ValueError("build_crisis_response requires THIRD_PARTY, MODERATE or HIGH")
    return _TEMPLATES[level].format(resources=format_resources(region_cfg))
