import pytest
from src.emotion import detect_emotion
from src.models import EmotionSignal


class TestDetectEmotion:
    def test_frustrated_again_not_getting(self):
        result = detect_emotion("again still not getting this concept")
        assert result == EmotionSignal.FRUSTRATED

    def test_frustrated_i_give_up(self):
        result = detect_emotion("i give up this is too hard")
        assert result == EmotionSignal.FRUSTRATED

    def test_confused_dont_understand(self):
        result = detect_emotion("i don't understand this chapter at all")
        assert result == EmotionSignal.CONFUSED

    def test_confused_makes_no_sense(self):
        result = detect_emotion("this makes no sense to me")
        assert result == EmotionSignal.CONFUSED

    def test_excited_wow(self):
        result = detect_emotion("wow that's so cool i get it now")
        assert result == EmotionSignal.EXCITED

    def test_excited_amazing(self):
        result = detect_emotion("amazing so this means the electrons move")
        assert result == EmotionSignal.EXCITED

    def test_confident_i_think(self):
        result = detect_emotion("i think the answer is Newton's third law")
        assert result == EmotionSignal.CONFIDENT

    def test_confident_got_it(self):
        result = detect_emotion("got it makes sense now")
        assert result == EmotionSignal.CONFIDENT

    def test_bored(self):
        result = detect_emotion("this is so boring when will we finish")
        assert result == EmotionSignal.BORED

    def test_neutral_default(self):
        result = detect_emotion("explain magnetic fields")
        assert result == EmotionSignal.NEUTRAL

    def test_inherits_emotion_context(self):
        result = detect_emotion("okay so what next", emotion_context="confused")
        assert result == EmotionSignal.CONFUSED

    def test_invalid_context_falls_back_to_neutral(self):
        result = detect_emotion("okay carry on", emotion_context="angry")
        assert result == EmotionSignal.NEUTRAL

    def test_frustrated_beats_confused(self):
        # Both signals present — FRUSTRATED must win
        result = detect_emotion("again i don't understand this why is it so hard")
        assert result == EmotionSignal.FRUSTRATED

    def test_strong_signal_overrides_context(self):
        # New strong signal should override inherited context
        result = detect_emotion("wow amazing i got it now", emotion_context="confused")
        assert result == EmotionSignal.EXCITED
