"""Integration test — single consciousness cycle with mocked LLM."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from ignition.core.config import IgnitionConfig
from ignition.core.loop import ConsciousnessLoop
from ignition.perception.text import TextSense


@pytest.fixture
def config(tmp_path: Path) -> IgnitionConfig:
    return IgnitionConfig(
        cerebras_api_key="test-key",
        soul_seed_path=Path("soul_seeds/default"),
        chromadb_path=tmp_path / "chromadb",
        state_path=tmp_path / "state.json",
        loop_tick_seconds=0.1,
        stream_consciousness=False,
    )


@pytest.fixture
def text_sense() -> TextSense:
    return TextSense()


@pytest.fixture
def loop(config: IgnitionConfig, text_sense: TextSense) -> ConsciousnessLoop:
    cl = ConsciousnessLoop(config, [text_sense])
    cl.boot()
    return cl


class TestConsciousnessCycle:
    def test_boot_loads_soul(self, loop: ConsciousnessLoop):
        assert loop.soul is not None
        assert loop.soul.identity.name == "Ignis"
        assert loop.episodic_memory.count > 0
        assert loop.semantic_memory.total_facts > 0

    def test_boot_sets_emotional_baseline(self, loop: ConsciousnessLoop):
        assert loop.emotional_state.valence == 0.15
        assert loop.emotional_state.arousal == 0.35

    def test_boot_primes_working_memory(self, loop: ConsciousnessLoop):
        item = loop.working_memory.get("identity")
        assert item is not None
        assert "Ignis" in item.content

    @pytest.mark.asyncio
    async def test_idle_cycle(self, loop: ConsciousnessLoop):
        """A cycle with no input should just decay emotions and needs."""
        initial_emotion = loop.emotional_state.model_copy()
        initial_satisfaction = loop.need_state.needs["social"].satisfaction

        await loop._cycle()

        # Emotions should decay toward baseline
        # Needs should decay
        assert loop.need_state.needs["social"].satisfaction < initial_satisfaction

    @pytest.mark.asyncio
    async def test_full_cycle_with_input(
        self, loop: ConsciousnessLoop, text_sense: TextSense
    ):
        """A full cycle with text input, mocking the LLM calls."""
        text_sense.inject("Hello, Ignis!")

        # Mock the router's complete method
        mock_responses = [
            # Emotion evaluator (FAST)
            '{"valence": 0.5, "arousal": 0.4, "dominance": 0.7, "label": "warmth"}',
            # Query engine (FAST)
            "What does this greeting mean?\nHow should I respond?\nDo I know this person?",
            # Reasoning engine (MEDIUM)
            '{"stream_of_consciousness": "Someone is greeting me warmly.", "conclusion": "I should respond with a friendly greeting.", "proposed_action": "speak: Hello! Nice to meet you.", "confidence": 0.8, "emotional_shift": {"valence": 0.5, "arousal": 0.4, "dominance": 0.7}, "follow_up_questions": []}',
        ]
        call_count = 0

        async def mock_complete(*args, **kwargs):
            nonlocal call_count
            idx = min(call_count, len(mock_responses) - 1)
            call_count += 1
            return mock_responses[idx]

        with patch.object(loop.router, "complete", side_effect=mock_complete):
            await loop._cycle()

        # Verify the cycle produced results
        assert loop.clock.tick_count >= 1
        # Episodic memory should have grown (experience stored)
        # Initial seed memories + at least 1 new one
        assert loop.episodic_memory.count > len(loop.soul.memories)

    @pytest.mark.asyncio
    async def test_cycle_handles_llm_error(
        self, loop: ConsciousnessLoop, text_sense: TextSense
    ):
        """The cycle should handle LLM errors gracefully."""
        text_sense.inject("Test input")

        async def mock_complete_error(*args, **kwargs):
            raise RuntimeError("API error")

        with patch.object(loop.router, "complete", side_effect=mock_complete_error):
            # Should not raise — errors are caught
            await loop._cycle()

    @pytest.mark.asyncio
    async def test_run_and_stop(self, loop: ConsciousnessLoop):
        """Test that run() and stop() work together."""
        run_task = asyncio.create_task(loop.run())
        await asyncio.sleep(0.3)
        await loop.stop()

        # Give the task time to finish
        try:
            await asyncio.wait_for(run_task, timeout=1.0)
        except asyncio.TimeoutError:
            run_task.cancel()

        assert loop.clock.tick_count >= 1
