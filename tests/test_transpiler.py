import pytest
from unittest.mock import AsyncMock, patch

from src.models import TranspileIntent, EmotionSignal, TranspileRequest
from src.transpiler import Transpiler


def make_req(**kwargs) -> TranspileRequest:
    defaults = dict(
        raw_text="explain this to me",
        student_id="stu-1",
        session_id="ses-1",
    )
    defaults.update(kwargs)
    return TranspileRequest(**defaults)


@pytest.fixture
def transpiler():
    return Transpiler()


# ---------------------------------------------------------------------------
# English clean input — no LLM
# ---------------------------------------------------------------------------

class TestTranspilerRuleBased:
    @pytest.mark.asyncio
    async def test_english_clean_no_llm(self, transpiler):
        with patch("src.transpiler.settings") as mock_settings:
            mock_settings.LLM_ENABLED = True
            mock_settings.LLM_MODEL = "qwen2.5:3b"
            req = make_req(raw_text="explain Newton's third law", intent="explain")
            result = await transpiler.transpile(req)
        # Clean English with known intent → no LLM
        assert result.used_llm is False

    @pytest.mark.asyncio
    async def test_all_fields_present(self, transpiler):
        req = make_req(raw_text="explain photosynthesis")
        result = await transpiler.transpile(req)
        assert result.transpile_id
        assert result.original == req.raw_text
        assert result.cleaned
        assert result.structured
        assert result.intent in TranspileIntent.__members__.values()
        assert result.emotion in EmotionSignal.__members__.values()
        assert result.language_detected in ("en", "hi", "hinglish", "ta")
        assert 0.0 <= result.confidence <= 1.0
        assert result.latency_ms > 0

    @pytest.mark.asyncio
    async def test_transpile_id_is_uuid(self, transpiler):
        import re
        req = make_req(raw_text="quiz me on Newton")
        result = await transpiler.transpile(req)
        assert re.match(
            r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
            result.transpile_id,
        )

    @pytest.mark.asyncio
    async def test_original_unchanged(self, transpiler):
        raw = "uhh explain that magnet thing again simpler"
        req = make_req(raw_text=raw)
        result = await transpiler.transpile(req)
        assert result.original == raw

    @pytest.mark.asyncio
    async def test_filler_removed_from_cleaned(self, transpiler):
        req = make_req(raw_text="uhh explain magnetic fields")
        result = await transpiler.transpile(req)
        assert "uhh" not in result.cleaned

    @pytest.mark.asyncio
    async def test_intent_detected_quiz(self, transpiler):
        req = make_req(raw_text="quiz me on chapter 4")
        result = await transpiler.transpile(req)
        assert result.intent == TranspileIntent.QUIZ

    @pytest.mark.asyncio
    async def test_intent_detected_explain(self, transpiler):
        req = make_req(raw_text="explain Newton's third law")
        result = await transpiler.transpile(req)
        assert result.intent == TranspileIntent.EXPLAIN

    @pytest.mark.asyncio
    async def test_emotion_frustrated(self, transpiler):
        req = make_req(raw_text="again still not getting this i give up")
        result = await transpiler.transpile(req)
        assert result.emotion == EmotionSignal.FRUSTRATED


# ---------------------------------------------------------------------------
# LLM path
# ---------------------------------------------------------------------------

class TestTranspilerLLM:
    @pytest.mark.asyncio
    async def test_hinglish_triggers_llm(self, transpiler):
        llm_mock = AsyncMock(return_value="Explain magnetic fields in simple terms.")
        with patch("src.transpiler.llm_client.transpile", llm_mock):
            with patch("src.transpiler.settings") as mock_settings:
                mock_settings.LLM_ENABLED = True
                mock_settings.LLM_MODEL = "qwen2.5:3b"
                req = make_req(raw_text="bhai samjhao magnetic fields simple ga")
                result = await transpiler.transpile(req)
        assert result.used_llm is True
        assert result.language_detected == "hinglish"

    @pytest.mark.asyncio
    async def test_llm_failure_falls_back_gracefully(self, transpiler):
        llm_mock = AsyncMock(return_value=None)
        with patch("src.transpiler.llm_client.transpile", llm_mock):
            with patch("src.transpiler.settings") as mock_settings:
                mock_settings.LLM_ENABLED = True
                mock_settings.LLM_MODEL = "qwen2.5:3b"
                req = make_req(raw_text="bhai samjhao this concept")
                result = await transpiler.transpile(req)
        assert result.used_llm is False
        assert result.structured  # Still returns something

    @pytest.mark.asyncio
    async def test_llm_result_used_as_structured(self, transpiler):
        clean_output = "Explain the concept of magnetic induction."
        llm_mock = AsyncMock(return_value=clean_output)
        with patch("src.transpiler.llm_client.transpile", llm_mock):
            with patch("src.transpiler.settings") as mock_settings:
                mock_settings.LLM_ENABLED = True
                mock_settings.LLM_MODEL = "qwen2.5:3b"
                req = make_req(raw_text="yaar batao magnetic induction")
                result = await transpiler.transpile(req)
        assert result.structured == clean_output


# ---------------------------------------------------------------------------
# Topic resolution
# ---------------------------------------------------------------------------

class TestTranspilerTopicResolution:
    @pytest.mark.asyncio
    async def test_topic_prepended_when_vague_ref(self, transpiler):
        req = make_req(
            raw_text="explain that thing again",
            topic="Newton's laws",
        )
        result = await transpiler.transpile(req)
        assert result.topic_resolved == "Newton's laws"
        assert "Newton's laws" in result.structured

    @pytest.mark.asyncio
    async def test_no_topic_no_resolution(self, transpiler):
        req = make_req(raw_text="explain magnetic fields")
        result = await transpiler.transpile(req)
        assert result.topic_resolved is None

    @pytest.mark.asyncio
    async def test_recent_topics_used_when_no_topic(self, transpiler):
        req = make_req(
            raw_text="explain that concept",
            recent_topics=["photosynthesis", "cell division"],
        )
        result = await transpiler.transpile(req)
        assert result.topic_resolved == "photosynthesis"


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

class TestTranspilerConfidence:
    @pytest.mark.asyncio
    async def test_confidence_in_range(self, transpiler):
        req = make_req(raw_text="explain Newton")
        result = await transpiler.transpile(req)
        assert 0.0 <= result.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_known_intent_boosts_confidence(self, transpiler):
        req_known = make_req(raw_text="quiz me on Newton's laws")
        req_unknown = make_req(raw_text="magnetic fields are weird")
        r_known = await transpiler.transpile(req_known)
        r_unknown = await transpiler.transpile(req_unknown)
        assert r_known.confidence > r_unknown.confidence
