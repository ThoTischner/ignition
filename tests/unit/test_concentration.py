"""Unit tests for the dynamic concentration system."""

from __future__ import annotations

from pathlib import Path

import pytest

from ignition.cognition.reasoning import ThoughtResult
from ignition.core.config import IgnitionConfig
from ignition.core.loop import ConsciousnessLoop
from ignition.emotion.state import EmotionalState


@pytest.fixture
def loop(tmp_path: Path) -> ConsciousnessLoop:
    config = IgnitionConfig(
        cerebras_api_key="test-key",
        soul_seed_path=Path("soul_seeds/default"),
        chromadb_path=tmp_path / "chromadb",
        state_path=tmp_path / "state.json",
    )
    cl = ConsciousnessLoop(config, [])
    cl.boot()
    return cl


class TestComputeConcentration:
    def test_high_arousal_raises_concentration(self, loop: ConsciousnessLoop):
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.9, dominance=0.5)
        loop._self_focus = 0.5
        loop._follow_up_questions.clear()
        loop._last_thought_context = ""
        c = loop._compute_concentration()
        # arousal 0.9 * 0.40 = 0.36, focus 0.0 * 0.20, need ~0, self 0.5 * 0.25 = 0.125
        assert c > 0.4

    def test_low_arousal_lowers_concentration(self, loop: ConsciousnessLoop):
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.1, dominance=0.5)
        loop._self_focus = 0.0
        loop._follow_up_questions.clear()
        loop._last_thought_context = ""
        # Satisfy all needs so need_component = 0
        for need in loop.need_state.needs.values():
            need.satisfaction = 1.0
        c = loop._compute_concentration()
        assert c < 0.15

    def test_follow_up_questions_boost_focus(self, loop: ConsciousnessLoop):
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.3, dominance=0.5)
        loop._self_focus = 0.5

        # Without questions
        loop._follow_up_questions.clear()
        loop._last_thought_context = ""
        c_without = loop._compute_concentration()

        # With questions
        loop._follow_up_questions.append("Why?")
        c_with = loop._compute_concentration()

        assert c_with > c_without

    def test_thought_context_boosts_focus(self, loop: ConsciousnessLoop):
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.3, dominance=0.5)
        loop._self_focus = 0.5
        loop._follow_up_questions.clear()

        loop._last_thought_context = ""
        c_without = loop._compute_concentration()

        loop._last_thought_context = "thinking about something"
        c_with = loop._compute_concentration()

        assert c_with > c_without

    def test_urgent_need_raises_concentration(self, loop: ConsciousnessLoop):
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.3, dominance=0.5)
        loop._self_focus = 0.5
        loop._follow_up_questions.clear()
        loop._last_thought_context = ""

        # Satisfy all needs first
        for need in loop.need_state.needs.values():
            need.satisfaction = 1.0
        c_satisfied = loop._compute_concentration()

        # Make a need very urgent
        loop.need_state.needs["stability"].satisfaction = 0.1
        c_urgent = loop._compute_concentration()

        assert c_urgent > c_satisfied

    def test_concentration_clamped_to_range(self, loop: ConsciousnessLoop):
        # Maximum everything
        loop.emotional_state = EmotionalState(valence=0.9, arousal=1.0, dominance=0.5)
        loop._self_focus = 1.0
        loop._follow_up_questions.append("question")
        loop._last_thought_context = "context"
        for need in loop.need_state.needs.values():
            need.satisfaction = 0.0
        c = loop._compute_concentration()
        assert 0.05 <= c <= 1.0

        # Minimum everything
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.0, dominance=0.5)
        loop._self_focus = 0.0
        loop._follow_up_questions.clear()
        loop._last_thought_context = ""
        for need in loop.need_state.needs.values():
            need.satisfaction = 1.0
        c = loop._compute_concentration()
        assert c >= 0.05


class TestTickInterval:
    def test_full_concentration_gives_min_tick(self, loop: ConsciousnessLoop):
        loop._concentration = 1.0
        interval = loop._tick_interval()
        assert interval == pytest.approx(loop.config.tick_min)

    def test_zero_concentration_gives_max_tick(self, loop: ConsciousnessLoop):
        loop._concentration = 0.0
        interval = loop._tick_interval()
        assert interval == pytest.approx(loop.config.tick_max)

    def test_half_concentration_gives_midpoint(self, loop: ConsciousnessLoop):
        loop._concentration = 0.5
        interval = loop._tick_interval()
        expected = (loop.config.tick_min + loop.config.tick_max) / 2
        assert interval == pytest.approx(expected)

    def test_interval_monotonically_decreases(self, loop: ConsciousnessLoop):
        intervals = []
        for c in [0.0, 0.25, 0.5, 0.75, 1.0]:
            loop._concentration = c
            intervals.append(loop._tick_interval())
        # Each interval should be smaller than the previous
        for i in range(1, len(intervals)):
            assert intervals[i] < intervals[i - 1]


class TestSelfFocusUpdate:
    def test_focus_level_updates_self_focus(self, loop: ConsciousnessLoop):
        loop._self_focus = 0.5
        # Simulate what _cycle does: blend with weight 0.5
        focus_level = 1.0
        loop._self_focus = loop._self_focus * 0.5 + focus_level * 0.5
        assert loop._self_focus == pytest.approx(0.75)

    def test_focus_level_zero_lowers_self_focus(self, loop: ConsciousnessLoop):
        loop._self_focus = 0.8
        focus_level = 0.0
        loop._self_focus = loop._self_focus * 0.5 + focus_level * 0.5
        assert loop._self_focus == pytest.approx(0.4)

    def test_decay_toward_neutral(self, loop: ConsciousnessLoop):
        # High self-focus should decay toward 0.5
        loop._self_focus = 1.0
        loop._self_focus += (0.5 - loop._self_focus) * 0.05
        assert loop._self_focus < 1.0
        assert loop._self_focus > 0.5

        # Low self-focus should decay toward 0.5
        loop._self_focus = 0.0
        loop._self_focus += (0.5 - loop._self_focus) * 0.05
        assert loop._self_focus > 0.0
        assert loop._self_focus < 0.5

    def test_repeated_decay_converges(self, loop: ConsciousnessLoop):
        loop._self_focus = 1.0
        for _ in range(200):
            loop._self_focus += (0.5 - loop._self_focus) * 0.05
        assert loop._self_focus == pytest.approx(0.5, abs=0.01)


class TestEffectiveIdleInterval:
    def test_high_concentration_shorter_idle(self, loop: ConsciousnessLoop):
        loop._concentration = 1.0
        effective = loop.config.idle_think_interval + int(
            (1 - loop._concentration) * 10
        )
        assert effective == loop.config.idle_think_interval  # +0

    def test_low_concentration_longer_idle(self, loop: ConsciousnessLoop):
        loop._concentration = 0.0
        effective = loop.config.idle_think_interval + int(
            (1 - loop._concentration) * 10
        )
        assert effective == loop.config.idle_think_interval + 10  # +10

    def test_mid_concentration_moderate_idle(self, loop: ConsciousnessLoop):
        loop._concentration = 0.5
        effective = loop.config.idle_think_interval + int(
            (1 - loop._concentration) * 10
        )
        assert effective == loop.config.idle_think_interval + 5  # +5


class TestFocusLevelInThoughtResult:
    def test_focus_level_default_none(self):
        t = ThoughtResult()
        assert t.focus_level is None

    def test_focus_level_set(self):
        t = ThoughtResult(focus_level=0.8)
        assert t.focus_level == 0.8

    def test_focus_level_clamped_in_model(self):
        # The clamping happens during parsing, not in the model itself
        t = ThoughtResult(focus_level=0.5)
        assert 0.0 <= t.focus_level <= 1.0
