"""
Heuristic emotion detector — keyword-based, zero LLM cost.
"""
from typing import Optional

from .models import EmotionSignal

_EMOTION_KEYWORDS: list[tuple[EmotionSignal, list[str]]] = [
    (EmotionSignal.FRUSTRATED, [
        "again", "still don't", "still not", "not getting", "why is this so hard",
        "i hate", "this is stupid", "not understanding", "i give up", "so frustrating",
        "why can't", "keeps confusing",
    ]),
    (EmotionSignal.CONFUSED, [
        "don't understand", "confused", "not clear", "huh", "didn't get",
        "didn't understand", "what does this mean", "makes no sense",
        "what is this", "i'm lost",
    ]),
    (EmotionSignal.EXCITED, [
        "wow", "that's cool", "amazing", "so this means", "omg", "whoa",
        "this is so cool", "wait really", "oh wow", "that makes sense now",
        "i get it now",
    ]),
    (EmotionSignal.CONFIDENT, [
        "i think", "i know", "i got it", "makes sense", "understood",
        "i understand now", "got it", "i see", "yes that's right",
    ]),
    (EmotionSignal.BORED, [
        "boring", "this is so long", "when will", "are we done",
        "can we skip", "this is too much", "so many",
    ]),
]


def detect_emotion(text: str, emotion_context: Optional[str] = None) -> EmotionSignal:
    """
    Detect emotion from text using keyword heuristics.
    FRUSTRATED takes priority over CONFUSED.
    Falls back to emotion_context if no strong signal found.
    """
    lower = text.lower()
    detected: set[EmotionSignal] = set()

    for emotion, keywords in _EMOTION_KEYWORDS:
        if any(kw in lower for kw in keywords):
            detected.add(emotion)

    # Priority: FRUSTRATED > CONFUSED > EXCITED > CONFIDENT > BORED
    for priority in [
        EmotionSignal.FRUSTRATED,
        EmotionSignal.CONFUSED,
        EmotionSignal.EXCITED,
        EmotionSignal.CONFIDENT,
        EmotionSignal.BORED,
    ]:
        if priority in detected:
            return priority

    # No strong signal — inherit previous if available
    if emotion_context:
        try:
            return EmotionSignal(emotion_context)
        except ValueError:
            pass

    return EmotionSignal.NEUTRAL
