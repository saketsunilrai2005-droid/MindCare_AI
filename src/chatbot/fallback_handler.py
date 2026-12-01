"""Fallback and generic replies (Module E). Fixed, reviewed wording only.

Categories returned by the retriever:
* ``relevant``          a knowledge-base reply was accepted
* ``emotional_generic`` no confident match, but an emotion was detected -> validating generic reply
* ``low_confidence``    no confident match and no clear emotion -> ask to rephrase, state limits
* ``out_of_domain``     clearly unrelated to wellbeing -> explain scope kindly
* ``acknowledgement``   short backchannel ("ok", "yes")
"""
from __future__ import annotations

from typing import Dict, Tuple

GENERIC_BY_EMOTION: Dict[str, Tuple[str, ...]] = {
    "sadness": ("That sounds really heavy, and I'm sorry you're feeling this way. You don't have to sort it all out at once. "
                "Would you like to tell me a little more about what's been weighing on you?",),
    "anxiety": ("It sounds like your mind has been working overtime with worry, which is exhausting. "
                "Would you like to tell me what has been on your mind, or try a short grounding exercise together?",),
    "stress": ("That sounds like a lot to carry. Feeling stretched thin is hard, and it makes sense to want a break. "
               "What feels like the most pressing thing right now?",),
    "anger": ("It sounds like something has really frustrated you, and those feelings are valid. "
              "Do you want to tell me what happened?",),
    "loneliness": ("Feeling alone can be really painful, and I'm glad you said it out loud. "
                   "I'm here to listen. What has been making things feel isolating lately?",),
    "grief": ("I'm so sorry for what you're going through. Grief takes its own time and there is no right way to feel. "
              "Would you like to share a little about what you're missing?",),
    "low_self_worth": ("I'm sorry you're being so hard on yourself. Those thoughts can feel very convincing, even when they're "
                       "not the full picture. What's been making you feel this way?",),
    "fatigue": ("It sounds like you're running on empty, and that's tough. Rest and small steps matter. "
                "How have things been with your sleep and energy lately?",),
    "joy": ("I'm really glad to hear that! It's lovely when things feel a bit lighter. What's been going well?",),
    "gratitude": ("You're very welcome. I'm glad this was helpful. Is there anything else on your mind?",),
}

LOW_CONFIDENCE = (
    "I'm not sure I understood that properly, and I don't want to guess. Could you tell me a bit more about how you're feeling "
    "or what's on your mind? I can listen, share gentle self-care ideas, or point you to the DASS-21 check-in.",
    "I want to make sure I respond helpfully, and I'm not certain I followed. Could you put it another way? "
    "I'm best at supporting you with stress, mood, worry, sleep and similar feelings.",
)

OUT_OF_DOMAIN = (
    "That's outside what I can help with. I'm an emotional-support assistant, so I'm not able to answer general questions. "
    "If something is weighing on you, though, I'm happy to listen.",
    "I'm focused on emotional support and wellbeing, so I can't help with that one. "
    "How are you feeling today?",
)

ACKNOWLEDGEMENT = (
    "Thank you for sharing. Take your time. Would you like to tell me more?",
    "I'm listening. Is there more you'd like to say about it?",
)

BACKCHANNEL_WORDS = {"ok", "okay", "k", "yes", "yeah", "yep", "no", "nope", "hmm", "hm", "idk", "maybe", "sure", "right", "yea", "mhm", "i guess"}


def is_backchannel(text: str) -> bool:
    return text.strip().lower().strip(".!?, ") in BACKCHANNEL_WORDS


def pick(options: Tuple[str, ...], counter: int) -> str:
    """Deterministic rotation so a reply is not repeated back to back."""
    return options[counter % len(options)]


def generic_for_emotion(emotion: str, counter: int = 0) -> str:
    opts = GENERIC_BY_EMOTION.get(emotion)
    return pick(opts, counter) if opts else pick(LOW_CONFIDENCE, counter)
