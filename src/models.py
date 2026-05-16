from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class TranspileIntent(str, Enum):
    EXPLAIN = "explain"
    QUIZ = "quiz"
    REVISE = "revise"
    DOUBT = "doubt"
    SIMPLIFY = "simplify"
    REPEAT = "repeat"
    UNKNOWN = "unknown"


class EmotionSignal(str, Enum):
    NEUTRAL = "neutral"
    FRUSTRATED = "frustrated"
    CONFUSED = "confused"
    CONFIDENT = "confident"
    EXCITED = "excited"
    BORED = "bored"


class TranspileRequest(BaseModel):
    raw_text: str = Field(..., min_length=1)
    student_id: str
    session_id: str
    subject: Optional[str] = None
    topic: Optional[str] = None
    grade_level: Optional[int] = Field(None, ge=1, le=13)
    language_hint: Optional[str] = None
    recent_topics: list[str] = []
    emotion_context: Optional[str] = None


class TranspileResponse(BaseModel):
    transpile_id: str
    original: str
    cleaned: str
    structured: str
    intent: TranspileIntent
    emotion: EmotionSignal
    language_detected: str
    topic_resolved: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float
    used_llm: bool
