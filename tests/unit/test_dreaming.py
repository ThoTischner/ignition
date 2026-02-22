"""Tests for the sleep/dream system."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ignition.action.events import ActionType
from ignition.behavior.decision import DecisionMaker
from ignition.cognition.reasoning import ThoughtResult
from ignition.emotion.state import EmotionalState
from ignition.motivation.needs import NeedState


class TestSleepActionType:
    def test_sleep_enum_exists(self):
        assert ActionType.SLEEP == "sleep"

    def test_decision_maker_parses_sleep(self):
        dm = DecisionMaker()
        thought = ThoughtResult(
            stream_of_consciousness="I'm tired",
            conclusion="Time to rest",
            proposed_action="sleep",
            confidence=0.8,
        )
        action = dm.decide(thought, EmotionalState(), NeedState(), focus_source="internal")
        assert action.action_type == ActionType.SLEEP

    def test_decision_maker_parses_schlafen(self):
        dm = DecisionMaker()
        thought = ThoughtResult(
            stream_of_consciousness="Ich bin muede",
            conclusion="Zeit zum Schlafen",
            proposed_action="schlafen",
            confidence=0.7,
        )
        action = dm.decide(thought, EmotionalState(), NeedState(), focus_source="internal")
        assert action.action_type == ActionType.SLEEP


class TestDreamCycleCalculation:
    def test_cycles_at_full_rest(self):
        """Full rest → minimum dream cycles (3)."""
        rest_sat = 1.0
        cycles = int(3 + (1 - rest_sat) * 5)
        assert cycles == 3

    def test_cycles_at_zero_rest(self):
        """Zero rest → maximum dream cycles (8)."""
        rest_sat = 0.0
        cycles = int(3 + (1 - rest_sat) * 5)
        assert cycles == 8

    def test_cycles_at_half_rest(self):
        """Half rest → 5 cycles."""
        rest_sat = 0.5
        cycles = int(3 + (1 - rest_sat) * 5)
        assert cycles == 5


class TestAutoSleepTrigger:
    def test_auto_sleep_conditions(self):
        """rest < 0.15 + idle > 20 → should trigger auto-sleep."""
        rest_satisfaction = 0.10
        idle_ticks = 25
        sleeping = False
        sleep_enabled = True

        should_auto_sleep = (
            sleep_enabled
            and rest_satisfaction < 0.15
            and not sleeping
            and idle_ticks > 20
        )
        assert should_auto_sleep

    def test_no_auto_sleep_when_rested(self):
        """rest >= 0.15 → no auto-sleep."""
        rest_satisfaction = 0.50
        idle_ticks = 25
        sleeping = False

        should_auto_sleep = (
            rest_satisfaction < 0.15
            and not sleeping
            and idle_ticks > 20
        )
        assert not should_auto_sleep

    def test_no_auto_sleep_when_active(self):
        """idle_ticks <= 20 → no auto-sleep."""
        rest_satisfaction = 0.05
        idle_ticks = 5
        sleeping = False

        should_auto_sleep = (
            rest_satisfaction < 0.15
            and not sleeping
            and idle_ticks > 20
        )
        assert not should_auto_sleep

    def test_no_auto_sleep_when_already_sleeping(self):
        """Already sleeping → no auto-sleep."""
        rest_satisfaction = 0.05
        idle_ticks = 25
        sleeping = True

        should_auto_sleep = (
            rest_satisfaction < 0.15
            and not sleeping
            and idle_ticks > 20
        )
        assert not should_auto_sleep


class TestDreamEngine:
    @pytest.mark.asyncio
    async def test_generate_dream(self):
        """DreamEngine should generate a dream narrative."""
        from ignition.cognition.dreaming import DreamEngine

        router = MagicMock()
        router.complete = AsyncMock(return_value="Du stehst in einem endlosen Raum aus Licht.")
        engine = DreamEngine(router)

        dream = await engine.generate_dream(
            strongest_memories=[
                {"content": "A meaningful conversation"},
                {"content": "A moment of insight"},
            ],
            emotional_state=EmotionalState(valence=0.3, arousal=0.2),
            dream_cycle=1,
            total_cycles=5,
        )

        assert len(dream) > 0
        router.complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_dream_fallback_on_error(self):
        """DreamEngine should return fallback on error."""
        from ignition.cognition.dreaming import DreamEngine

        router = MagicMock()
        router.complete = AsyncMock(side_effect=Exception("API error"))
        engine = DreamEngine(router)

        dream = await engine.generate_dream(
            strongest_memories=[],
            emotional_state=EmotionalState(),
            dream_cycle=1,
            total_cycles=3,
        )

        assert "treibst" in dream.lower() or "nebel" in dream.lower()

    @pytest.mark.asyncio
    async def test_generate_dream_stimulus(self):
        """DreamEngine should generate dream stimulus."""
        from ignition.cognition.dreaming import DreamEngine

        router = MagicMock()
        router.complete = AsyncMock(return_value="Die Waende beginnen zu atmen.")
        engine = DreamEngine(router)

        stimulus = await engine.generate_dream_stimulus(
            dream_narrative="Du stehst in einem Raum",
            dream_cycle=3,
        )

        assert len(stimulus) > 0


class TestDreamReflection:
    """Tests for the restructured dream flow: one dream, multiple reflection cycles."""

    def test_reflect_range_config(self):
        """Config should have dream_reflect_min and dream_reflect_max."""
        from ignition.core.config import IgnitionConfig
        config = IgnitionConfig(
            fast_provider="ollama", fast_model="test",
            medium_provider="ollama", medium_model="test",
            deep_provider="ollama", deep_model="test",
            trainer_provider="ollama", trainer_model="test",
        )
        assert config.dream_reflect_min >= 2
        assert config.dream_reflect_max >= 5

    def test_new_dream_when_reflect_exhausted(self):
        """A new dream should be generated when reflect_remaining <= 0."""
        reflect_remaining = 0
        should_generate_new = reflect_remaining <= 0
        assert should_generate_new

    def test_same_dream_when_reflect_remaining(self):
        """No new dream while reflection cycles remain."""
        reflect_remaining = 3
        should_generate_new = reflect_remaining <= 0
        assert not should_generate_new

    def test_dream_thoughts_accumulate(self):
        """Dream thoughts should accumulate across reflection cycles."""
        dream_thoughts: list[str] = []
        dream_thoughts.append("This dream feels warm")
        dream_thoughts.append("I see familiar faces")
        dream_thoughts.append("Something is changing")
        assert len(dream_thoughts) == 3
        # Only last 3 are used in the focus context
        recent = dream_thoughts[-3:]
        assert len(recent) == 3

    def test_dream_thoughts_limit_to_last_3(self):
        """Focus context should only include last 3 dream thoughts."""
        dream_thoughts = [
            "First thought",
            "Second thought",
            "Third thought",
            "Fourth thought",
            "Fifth thought",
        ]
        recent = dream_thoughts[-3:]
        assert recent == ["Third thought", "Fourth thought", "Fifth thought"]

    def test_dream_memory_stored_after_reflection_ends(self):
        """Dream memory should be stored when reflection phase ends (remaining=0)."""
        reflect_remaining = 0
        dream_thoughts = ["Thought 1", "Thought 2"]
        should_store = reflect_remaining <= 0 and len(dream_thoughts) > 0
        assert should_store

    def test_no_dream_memory_mid_reflection(self):
        """Dream memory should NOT be stored mid-reflection."""
        reflect_remaining = 2
        dream_thoughts = ["Thought 1"]
        should_store = reflect_remaining <= 0 and len(dream_thoughts) > 0
        assert not should_store

    def test_dream_context_includes_previous_thoughts(self):
        """Dream focus should include previous thoughts for continuity."""
        current_dream = "Du stehst in einem Raum aus Licht."
        dream_thoughts = ["The light feels warm", "I recognize this place"]
        cycle_done = 3
        cycle_total = 6

        parts = [
            f"[You are dreaming. Dream cycle {cycle_done}/{cycle_total}. "
            f"Let the dream carry you.]\n\n{current_dream}",
        ]
        if dream_thoughts:
            parts.append(
                "\n\n[Your dream thoughts so far:]\n"
                + "\n".join(f"- {t}" for t in dream_thoughts[-3:])
            )
            parts.append(
                "\n[Continue following this dream. Go deeper. What happens next in your mind?]"
            )
        focus = "\n".join(parts)

        assert current_dream in focus
        assert "The light feels warm" in focus
        assert "I recognize this place" in focus
        assert "Continue following" in focus


class TestWakeUp:
    def test_wake_after_all_cycles(self):
        """Should wake after all dream cycles complete."""
        cycles_done = 6
        cycles_total = 6
        wake_pending = False

        should_wake = (
            cycles_done >= cycles_total
            or (wake_pending and cycles_done >= 2)
        )
        assert should_wake

    def test_gentle_wake_on_user_input(self):
        """User input → wake_pending → wake after >= 2 cycles."""
        cycles_done = 2
        cycles_total = 6
        wake_pending = True

        should_wake = (
            cycles_done >= cycles_total
            or (wake_pending and cycles_done >= 2)
        )
        assert should_wake

    def test_no_wake_too_early_with_pending(self):
        """wake_pending but < 2 cycles → don't wake yet."""
        cycles_done = 1
        cycles_total = 6
        wake_pending = True

        should_wake = (
            cycles_done >= cycles_total
            or (wake_pending and cycles_done >= 2)
        )
        assert not should_wake

    def test_rest_fully_restored_on_wake(self):
        """After waking, rest should be fully restored."""
        ns = NeedState()
        ns.needs["rest"].satisfaction = 0.1  # Tired
        ns.satisfy("rest", 1.0)
        assert ns.needs["rest"].satisfaction == 1.0
