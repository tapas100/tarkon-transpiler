"""
Core transpiler orchestration — wires normalizer + emotion + LLM together.
"""
import time
import uuid
import logging
from typing import Optional

from .config import settings
from .models import TranspileIntent, TranspileRequest, TranspileResponse
from .normalizer import (
    detect_intent,
    detect_language,
    normalize_hinglish,
    resolve_topic_reference,
    restore_basic_punctuation,
    strip_filler_words,
)
from .emotion import detect_emotion
from .llm_client import llm_client
from .metrics import transpile_latency, transpile_llm_failures, transpile_total

logger = logging.getLogger(__name__)

# Languages that should always trigger LLM
_LLM_LANGUAGES = {"hi", "hinglish", "ta"}


class Transpiler:
    async def transpile(self, req: TranspileRequest) -> TranspileResponse:
        start = time.perf_counter()

        # 1. Strip filler words
        pre_cleaned = strip_filler_words(req.raw_text)

        # 2. Detect language
        language_detected = detect_language(pre_cleaned)

        # 3. Normalize Hinglish if needed
        if language_detected in _LLM_LANGUAGES:
            pre_cleaned = normalize_hinglish(pre_cleaned)

        # 4. Detect intent
        intent = detect_intent(pre_cleaned)

        # 5. Restore basic punctuation
        cleaned = restore_basic_punctuation(pre_cleaned)

        # 6. Resolve vague topic references
        topic_resolved: Optional[str] = resolve_topic_reference(
            cleaned, req.topic, req.recent_topics
        )

        # 7. Detect emotion
        emotion = detect_emotion(req.raw_text, req.emotion_context)

        # 8. LLM call decision
        should_use_llm = settings.LLM_ENABLED and (
            intent == TranspileIntent.UNKNOWN or language_detected in _LLM_LANGUAGES
        )

        used_llm = False
        structured = cleaned

        if should_use_llm:
            llm_result = await llm_client.transpile(cleaned, req)
            if llm_result:
                structured = llm_result
                used_llm = True
            else:
                transpile_llm_failures.inc()
                logger.debug("LLM failed, using rule-based output")

        # 9. Prepend topic context if resolved and not already in structured text
        if topic_resolved and topic_resolved.lower() not in structured.lower():
            structured = f"[Context: {topic_resolved}] {structured}"

        # 10. Confidence scoring
        confidence = 0.8 if used_llm else 0.6
        if intent != TranspileIntent.UNKNOWN:
            confidence += 0.1
        if language_detected == "en":
            confidence += 0.1
        confidence = min(confidence, 1.0)

        latency_ms = (time.perf_counter() - start) * 1000

        # Metrics
        transpile_total.labels(
            intent=intent.value,
            language=language_detected,
            used_llm=str(used_llm).lower(),
        ).inc()
        transpile_latency.observe(latency_ms)

        return TranspileResponse(
            transpile_id=str(uuid.uuid4()),
            original=req.raw_text,
            cleaned=cleaned,
            structured=structured,
            intent=intent,
            emotion=emotion,
            language_detected=language_detected,
            topic_resolved=topic_resolved,
            confidence=round(confidence, 3),
            latency_ms=round(latency_ms, 2),
            used_llm=used_llm,
        )


transpiler = Transpiler()
