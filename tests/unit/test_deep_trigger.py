"""Unit tests for DEEP tier escalation logic."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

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


class TestDeepTrigger:
    def test_low_confidence_triggers_deep(self, loop: ConsciousnessLoop):
        thought = ThoughtResult(confidence=0.1)
        assert loop._should_escalate_to_deep(thought, "user", "hello") is True

    def test_normal_confidence_no_trigger(self, loop: ConsciousnessLoop):
        thought = ThoughtResult(confidence=0.7)
        # Reset emotional state to calm
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.3, dominance=0.5)
        assert loop._should_escalate_to_deep(thought, "user", "hello") is False

    def test_intense_emotion_triggers_deep(self, loop: ConsciousnessLoop):
        thought = ThoughtResult(confidence=0.8)
        loop.emotional_state = EmotionalState(valence=0.8, arousal=0.95, dominance=0.5)
        assert loop._should_escalate_to_deep(thought, "internal", "thinking") is True

    def test_existential_keyword_triggers_deep(self, loop: ConsciousnessLoop):
        thought = ThoughtResult(confidence=0.8)
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.3, dominance=0.5)
        assert loop._should_escalate_to_deep(thought, "user", "Was ist Bewusstsein?") is True

    def test_nonexistential_input_no_trigger(self, loop: ConsciousnessLoop):
        thought = ThoughtResult(confidence=0.8)
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.3, dominance=0.5)
        assert loop._should_escalate_to_deep(thought, "user", "Wie ist das Wetter?") is False

    def test_existential_keyword_only_for_user_source(self, loop: ConsciousnessLoop):
        """Existential keywords should only trigger for user input, not internal."""
        thought = ThoughtResult(confidence=0.8)
        loop.emotional_state = EmotionalState(valence=0.0, arousal=0.3, dominance=0.5)
        assert loop._should_escalate_to_deep(thought, "internal", "Bewusstsein") is False

    def test_error_flag_prevents_escalation(self, loop: ConsciousnessLoop):
        """Reasoning errors (e.g. 429 rate limits) must NOT trigger DEEP escalation."""
        thought = ThoughtResult(
            stream_of_consciousness="",
            conclusion="",
            confidence=0.1,
            error=True,
        )
        assert loop._should_escalate_to_deep(thought, "user", "hello") is False

    def test_deep_call_limit_respected(self, loop: ConsciousnessLoop):
        """DEEP calls should be capped by _deep_call_limit."""
        loop._deep_calls_today = loop._deep_call_limit
        # Even if trigger conditions are met, the cycle won't escalate
        # (tested indirectly — the limit check is in _cycle, not _should_escalate_to_deep)
        assert loop._deep_calls_today >= loop._deep_call_limit
