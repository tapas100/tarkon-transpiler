"""
Rule-based normalizer — zero external deps, runs in < 5ms.
All functions are pure and synchronous.
"""
import re
from typing import Optional

from .models import TranspileIntent

# ---------------------------------------------------------------------------
# Filler words
# ---------------------------------------------------------------------------

_FILLER_PATTERN = re.compile(
    r"\b(uhh+|umm+|uh+|hmm+|you know|basically|literally|ok so|i mean|so like|well like|right like)\b",
    re.IGNORECASE,
)

# "like" used semantically (preceded/followed by a comparison or feeling word)
_SEMANTIC_LIKE = re.compile(
    r"\b(don'?t like|doesn'?t like|didn'?t like|not like|feel like|feels like|looks like|sounds like|seems like|act like|acts like)\b",
    re.IGNORECASE,
)


def strip_filler_words(text: str) -> str:
    """Remove filler words but preserve semantic uses of 'like'."""
    # Protect semantic "like" phrases by replacing with placeholders
    protected: list[str] = []

    def protect(m: re.Match) -> str:
        protected.append(m.group(0))
        return f"__PROTECTED_{len(protected) - 1}__"

    guarded = _SEMANTIC_LIKE.sub(protect, text)

    # Now strip fillers (including standalone "like")
    filler_with_like = re.compile(
        r"\b(uhh+|umm+|uh+|hmm+|you know|basically|literally|ok so|i mean|so like|well like|right like|(?<!\w)like(?!\w))\b",
        re.IGNORECASE,
    )
    cleaned = filler_with_like.sub("", guarded)

    # Restore protected phrases
    for i, phrase in enumerate(protected):
        cleaned = cleaned.replace(f"__PROTECTED_{i}__", phrase)

    # Collapse multiple spaces
    return re.sub(r"  +", " ", cleaned).strip()


# ---------------------------------------------------------------------------
# Punctuation restoration
# ---------------------------------------------------------------------------

def restore_basic_punctuation(text: str) -> str:
    """Capitalize first letter and add terminal period if missing."""
    if not text:
        return text
    text = text.strip()
    text = text[0].upper() + text[1:]
    if text and text[-1] not in ".!?":
        text += "."
    return text


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

# Devanagari unicode range: U+0900–U+097F
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
# Tamil unicode range: U+0B80–U+0BFF
_TAMIL = re.compile(r"[\u0B80-\u0BFF]")

_HINGLISH_WORDS = {
    "bhai", "yaar", "kya", "hai", "matlab", "samjha", "samjhao",
    "kal", "aaj", "nahi", "accha", "theek", "samaj", "padh", "batao",
    "simple", "ga", "easy", "phir", "se", "ek", "baar", "mujhe",
    "mera", "meri", "kar", "karo", "toh", "woh", "ye", "yeh",
}


def detect_language(text: str) -> str:
    """Return ISO language code: 'hi', 'ta', 'hinglish', or 'en'."""
    if _DEVANAGARI.search(text):
        return "hi"
    if _TAMIL.search(text):
        return "ta"
    words = set(text.lower().split())
    if words & _HINGLISH_WORDS:
        return "hinglish"
    return "en"


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------

_INTENT_PATTERNS: list[tuple[TranspileIntent, list[str]]] = [
    (TranspileIntent.QUIZ,     ["quiz", "test me", "question", "mcq", "ask me", "give me a question"]),
    (TranspileIntent.SIMPLIFY, ["simpler", "simple", "easier", "easy", "again simpler", "once more simpler"]),
    (TranspileIntent.REPEAT,   ["again", "repeat", "once more", "say again", "explain again"]),
    (TranspileIntent.EXPLAIN,  ["explain", "what is", "what are", "how does", "how do", "why does", "why is", "tell me about"]),
    (TranspileIntent.REVISE,   ["revise", "revision", "summary", "recap", "summarize", "summarise"]),
    (TranspileIntent.DOUBT,    ["doubt", "confused", "don't understand", "not clear", "didn't get", "didn't understand", "not getting"]),
]


def detect_intent(text: str) -> TranspileIntent:
    lower = text.lower()
    for intent, keywords in _INTENT_PATTERNS:
        if any(kw in lower for kw in keywords):
            return intent
    return TranspileIntent.UNKNOWN


# ---------------------------------------------------------------------------
# Hinglish normalizer
# ---------------------------------------------------------------------------

_HINGLISH_MAP: dict[str, str] = {
    "samjhao": "explain",
    "samjha": "explain",
    "batao": "tell me",
    "karo": "do",
    "bhai": "",
    "yaar": "",
    " na ": " ",
    "nahi": "not",
    "matlab": "meaning of",
    "accha": "okay",
    "theek hai": "okay",
    "theek": "okay",
    "padh": "study",
    "simple ga": "in simple terms",
    "easy ga": "in easy terms",
    "phir se": "again",
    "ek baar": "once more",
    "mujhe": "me",
    "toh": "",
}


def normalize_hinglish(text: str) -> str:
    """Translate common Hinglish patterns to English."""
    result = text
    for src, dst in _HINGLISH_MAP.items():
        result = re.sub(rf"\b{re.escape(src)}\b", dst, result, flags=re.IGNORECASE)
    return re.sub(r"  +", " ", result).strip()


# ---------------------------------------------------------------------------
# Topic reference resolver
# ---------------------------------------------------------------------------

_VAGUE_REFS = re.compile(
    r"\b(that thing|this thing|the thing|that concept|this concept|that topic|it|this|that)\b",
    re.IGNORECASE,
)


def resolve_topic_reference(
    text: str,
    topic: Optional[str],
    recent_topics: list[str],
) -> Optional[str]:
    """
    If the text contains a vague reference and a topic is available,
    return the resolved topic string.  Does NOT mutate the text.
    """
    resolved = topic or (recent_topics[0] if recent_topics else None)
    if not resolved:
        return None
    if _VAGUE_REFS.search(text):
        return resolved
    return None
