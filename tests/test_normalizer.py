import pytest
from src.normalizer import (
    detect_intent,
    detect_language,
    normalize_hinglish,
    resolve_topic_reference,
    restore_basic_punctuation,
    strip_filler_words,
)
from src.models import TranspileIntent


# ---------------------------------------------------------------------------
# strip_filler_words
# ---------------------------------------------------------------------------

class TestStripFillerWords:
    def test_removes_uhh(self):
        assert "uhh" not in strip_filler_words("uhh explain this to me")

    def test_removes_umm(self):
        result = strip_filler_words("umm i dont understand")
        assert "umm" not in result
        assert "understand" in result

    def test_removes_you_know(self):
        result = strip_filler_words("you know that magnet thing")
        assert "you know" not in result

    def test_removes_basically(self):
        result = strip_filler_words("basically explain this")
        assert "basically" not in result

    def test_removes_ok_so(self):
        result = strip_filler_words("ok so how does photosynthesis work")
        assert "ok so" not in result
        assert "photosynthesis" in result

    def test_preserves_semantic_like(self):
        result = strip_filler_words("i don't like this explanation")
        assert "don't like" in result

    def test_preserves_feel_like(self):
        result = strip_filler_words("it feels like the force is push")
        assert "feels like" in result

    def test_removes_i_mean(self):
        result = strip_filler_words("i mean explain that magnetic field")
        assert "i mean" not in result

    def test_collapses_extra_spaces(self):
        result = strip_filler_words("uhh   explain   this")
        assert "  " not in result

    def test_empty_string(self):
        assert strip_filler_words("") == ""


# ---------------------------------------------------------------------------
# restore_basic_punctuation
# ---------------------------------------------------------------------------

class TestRestoreBasicPunctuation:
    def test_adds_period(self):
        result = restore_basic_punctuation("explain magnetic fields")
        assert result.endswith(".")

    def test_capitalizes_first_letter(self):
        result = restore_basic_punctuation("explain magnetic fields")
        assert result[0].isupper()

    def test_preserves_existing_question_mark(self):
        result = restore_basic_punctuation("what is photosynthesis?")
        assert result.endswith("?")
        assert not result.endswith("?.")

    def test_preserves_existing_period(self):
        result = restore_basic_punctuation("explain this.")
        assert result.endswith(".")
        assert result.count(".") == 1

    def test_empty_string(self):
        assert restore_basic_punctuation("") == ""


# ---------------------------------------------------------------------------
# detect_language
# ---------------------------------------------------------------------------

class TestDetectLanguage:
    def test_english(self):
        assert detect_language("explain magnetic fields to me") == "en"

    def test_hinglish_bhai(self):
        assert detect_language("bhai samjha magnetic fields") == "hinglish"

    def test_hinglish_samjhao(self):
        assert detect_language("samjhao yaar") == "hinglish"

    def test_devanagari(self):
        assert detect_language("यह क्या है") == "hi"

    def test_tamil(self):
        assert detect_language("இது என்ன") == "ta"

    def test_hinglish_theek(self):
        assert detect_language("theek hai batao") == "hinglish"

    def test_english_with_numbers(self):
        assert detect_language("what is newton 3rd law") == "en"


# ---------------------------------------------------------------------------
# detect_intent
# ---------------------------------------------------------------------------

class TestDetectIntent:
    def test_quiz(self):
        assert detect_intent("quiz me on this") == TranspileIntent.QUIZ

    def test_explain(self):
        assert detect_intent("explain magnetic fields") == TranspileIntent.EXPLAIN

    def test_simplify(self):
        assert detect_intent("explain that simpler please") == TranspileIntent.SIMPLIFY

    def test_revise(self):
        assert detect_intent("give me a revision of chapter 5") == TranspileIntent.REVISE

    def test_doubt(self):
        assert detect_intent("i have a doubt about this") == TranspileIntent.DOUBT

    def test_confused(self):
        assert detect_intent("i'm confused about forces") == TranspileIntent.DOUBT

    def test_repeat(self):
        assert detect_intent("say that again please") == TranspileIntent.REPEAT

    def test_unknown(self):
        assert detect_intent("magnetic fields are weird") == TranspileIntent.UNKNOWN

    def test_what_is(self):
        assert detect_intent("what is Newton's first law") == TranspileIntent.EXPLAIN

    def test_mcq(self):
        assert detect_intent("give me an mcq on this") == TranspileIntent.QUIZ


# ---------------------------------------------------------------------------
# normalize_hinglish
# ---------------------------------------------------------------------------

class TestNormalizeHinglish:
    def test_samjhao_becomes_explain(self):
        result = normalize_hinglish("samjhao magnetic fields")
        assert "explain" in result.lower()

    def test_batao_becomes_tell_me(self):
        result = normalize_hinglish("batao this concept")
        assert "tell me" in result.lower()

    def test_bhai_removed(self):
        result = normalize_hinglish("bhai explain this")
        assert "bhai" not in result.lower()

    def test_simple_ga(self):
        result = normalize_hinglish("samjhao simple ga")
        assert "simple terms" in result.lower()

    def test_phir_se(self):
        result = normalize_hinglish("phir se explain karo")
        assert "again" in result.lower()

    def test_no_double_spaces(self):
        result = normalize_hinglish("bhai yaar explain this")
        assert "  " not in result


# ---------------------------------------------------------------------------
# resolve_topic_reference
# ---------------------------------------------------------------------------

class TestResolveTopicReference:
    def test_that_thing_resolves(self):
        result = resolve_topic_reference("explain that thing again", "Newton's laws", [])
        assert result == "Newton's laws"

    def test_this_topic_resolves(self):
        result = resolve_topic_reference("explain this topic", None, ["magnetic fields"])
        assert result == "magnetic fields"

    def test_no_vague_ref_returns_none(self):
        result = resolve_topic_reference("explain Newton's third law", "Newton's laws", [])
        assert result is None

    def test_no_topic_no_recent_returns_none(self):
        result = resolve_topic_reference("explain that thing", None, [])
        assert result is None

    def test_topic_preferred_over_recent(self):
        result = resolve_topic_reference("explain it", "gravity", ["photosynthesis"])
        assert result == "gravity"
