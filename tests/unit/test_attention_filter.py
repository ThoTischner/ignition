"""Tests for AttentionFilter — scoring and filtering."""

from ignition.attention.filter import AttentionFilter
from ignition.emotion.state import EmotionalState
from ignition.motivation.needs import NeedState
from ignition.perception.events import EmotionalTag, SenseModality, SensoryEvent


def _make_event(
    content: str = "test",
    source: str = "user",
    valence: float = 0.0,
    arousal: float = 0.3,
) -> SensoryEvent:
    return SensoryEvent(
        source=source,
        modality=SenseModality.TEXT,
        content=content,
        emotional_tag=EmotionalTag(valence=valence, arousal=arousal),
    )


class TestAttentionFilter:
    def test_score_user_input_high(self):
        af = AttentionFilter(threshold=0.3)
        event = _make_event(source="user", content="Hello!", valence=0.5, arousal=0.5)
        state = EmotionalState()
        score = af.score(event, state)
        assert score > 0.4  # User input should be high priority

    def test_score_system_input_lower(self):
        af = AttentionFilter(threshold=0.3)
        user_event = _make_event(source="user", content="Hello")
        sys_event = _make_event(source="system", content="Tick")
        state = EmotionalState()
        user_score = af.score(user_event, state)
        sys_score = af.score(sys_event, state)
        assert user_score > sys_score

    def test_novelty_decreases_on_repeat(self):
        af = AttentionFilter(threshold=0.0)
        state = EmotionalState()
        event1 = _make_event(content="same_content")
        score1 = af.score(event1, state)

        event2 = _make_event(content="same_content")
        score2 = af.score(event2, state)
        assert score2 < score1  # Second time is less novel

    def test_filter_respects_threshold(self):
        af = AttentionFilter(threshold=0.9)  # Very high threshold
        state = EmotionalState()
        events = [
            _make_event(content="boring", source="system", valence=0.0, arousal=0.1),
        ]
        result = af.filter(events, state)
        assert len(result) == 0  # Nothing passes high threshold

    def test_filter_max_focus(self):
        af = AttentionFilter(threshold=0.0)  # Low threshold
        state = EmotionalState()
        events = [_make_event(content=f"event_{i}") for i in range(10)]
        result = af.filter(events, state, max_focus=2)
        assert len(result) <= 2

    def test_emotional_weight_affects_score(self):
        af = AttentionFilter(threshold=0.0)
        state = EmotionalState()

        calm = _make_event(content="calm_unique", valence=0.0, arousal=0.1)
        intense = _make_event(content="intense_unique", valence=0.8, arousal=0.9)

        calm_score = af.score(calm, state)
        intense_score = af.score(intense, state)
        assert intense_score > calm_score

    def test_need_relevance_affects_score(self):
        af = AttentionFilter(threshold=0.0)
        state = EmotionalState()

        need_state = NeedState()
        # Make a need very urgent
        need_state.needs["stability"].satisfaction = 0.1

        event = _make_event(content="need_test_unique")
        score_with_needs = af.score(event, state, need_state)

        af2 = AttentionFilter(threshold=0.0)
        event2 = _make_event(content="need_test_unique_2")
        score_without_needs = af2.score(event2, state, None)

        assert score_with_needs > score_without_needs
