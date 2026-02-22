"""Tests for EmotionalState — blend, decay, primary_emotion."""

from ignition.emotion.state import EmotionalState


class TestEmotionalState:
    def test_default_values(self):
        state = EmotionalState()
        assert state.valence == 0.0
        assert state.arousal == 0.3
        assert state.dominance == 0.7

    def test_primary_emotion_neutral(self):
        state = EmotionalState(valence=0.0, arousal=0.3, dominance=0.5)
        assert state.primary_emotion == "neutral"

    def test_primary_emotion_joy(self):
        state = EmotionalState(valence=0.8, arousal=0.6, dominance=0.7)
        assert state.primary_emotion == "joy"

    def test_primary_emotion_fear(self):
        state = EmotionalState(valence=-0.6, arousal=0.8, dominance=0.1)
        assert state.primary_emotion == "fear"

    def test_primary_emotion_anger(self):
        state = EmotionalState(valence=-0.5, arousal=0.8, dominance=0.7)
        assert state.primary_emotion == "anger"

    def test_blend_equal_weight(self):
        a = EmotionalState(valence=0.0, arousal=0.0, dominance=0.0)
        b = EmotionalState(valence=1.0, arousal=1.0, dominance=1.0)
        result = a.blend(b, weight=0.5)
        assert abs(result.valence - 0.5) < 0.01
        assert abs(result.arousal - 0.5) < 0.01
        assert abs(result.dominance - 0.5) < 0.01

    def test_blend_no_weight(self):
        a = EmotionalState(valence=0.5, arousal=0.5, dominance=0.5)
        b = EmotionalState(valence=-0.5, arousal=0.8, dominance=0.2)
        result = a.blend(b, weight=0.0)
        assert result.valence == a.valence
        assert result.arousal == a.arousal

    def test_blend_full_weight(self):
        a = EmotionalState(valence=0.5, arousal=0.5, dominance=0.5)
        b = EmotionalState(valence=-0.5, arousal=0.8, dominance=0.2)
        result = a.blend(b, weight=1.0)
        assert abs(result.valence - b.valence) < 0.01
        assert abs(result.arousal - b.arousal) < 0.01

    def test_blend_clamps_weight(self):
        a = EmotionalState(valence=0.0, arousal=0.0, dominance=0.0)
        b = EmotionalState(valence=1.0, arousal=1.0, dominance=1.0)
        # Weight > 1 should be clamped to 1
        result = a.blend(b, weight=5.0)
        assert abs(result.valence - 1.0) < 0.01

    def test_decay_toward_baseline(self):
        state = EmotionalState(valence=0.8, arousal=0.9, dominance=0.3)
        baseline = EmotionalState(valence=0.2, arousal=0.3, dominance=0.7)
        decayed = state.decay(baseline=baseline, rate=0.1)
        # Should move 10% toward baseline
        assert decayed.valence < state.valence
        assert decayed.arousal < state.arousal
        assert decayed.dominance > state.dominance

    def test_decay_repeated_converges(self):
        state = EmotionalState(valence=1.0, arousal=1.0, dominance=0.0)
        baseline = EmotionalState(valence=0.0, arousal=0.3, dominance=0.7)
        for _ in range(100):
            state = state.decay(baseline=baseline, rate=0.1)
        # After 100 decays at 10%, should be very close to baseline
        assert abs(state.valence - baseline.valence) < 0.01
        assert abs(state.arousal - baseline.arousal) < 0.01

    def test_intensity(self):
        calm = EmotionalState(valence=0.0, arousal=0.0, dominance=0.5)
        assert calm.intensity == 0.0

        intense = EmotionalState(valence=-1.0, arousal=1.0, dominance=0.5)
        assert intense.intensity == 1.0

    def test_str_representation(self):
        state = EmotionalState(valence=0.5, arousal=0.3, dominance=0.7)
        s = str(state)
        assert "v=+0.50" in s
        assert "a=0.30" in s
