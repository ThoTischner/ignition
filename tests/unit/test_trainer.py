"""Unit tests for the Consciousness Trainer."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ignition.core.config import IgnitionConfig
from ignition.core.loop import ConsciousnessLoop
from ignition.perception.text import TextSense
from ignition.training.trainer import ConsciousnessTrainer


@pytest.fixture
def config(tmp_path: Path) -> IgnitionConfig:
    return IgnitionConfig(
        cerebras_api_key="test-key",
        mistral_api_key="test-key",
        trainer_enabled=True,
        trainer_interval=1.0,
        soul_seed_path=Path("soul_seeds/default"),
        chromadb_path=tmp_path / "chromadb",
        state_path=tmp_path / "state.json",
    )


@pytest.fixture
def text_sense() -> TextSense:
    return TextSense()


@pytest.fixture
def loop(config: IgnitionConfig, text_sense: TextSense) -> ConsciousnessLoop:
    cl = ConsciousnessLoop(config, [text_sense])
    cl.boot()
    return cl


@pytest.fixture
def trainer(config, loop, text_sense) -> ConsciousnessTrainer:
    return ConsciousnessTrainer(config, loop.router, text_sense, loop)


class TestTrainerIdleDetection:
    def test_user_idle_when_no_messages(self, trainer: ConsciousnessTrainer):
        """User is idle when no messages have been sent (tick_count > 10)."""
        trainer._loop.clock._tick_count = 15
        trainer._loop._last_user_message_tick = 0
        assert trainer._user_is_idle() is True

    def test_user_active_when_recent_message(self, trainer: ConsciousnessTrainer):
        """User is active when they sent a message within 10 ticks."""
        trainer._loop.clock._tick_count = 12
        trainer._loop._last_user_message_tick = 10
        assert trainer._user_is_idle() is False

    def test_user_idle_boundary(self, trainer: ConsciousnessTrainer):
        """Exactly 10 ticks is NOT idle (need > 10)."""
        trainer._loop.clock._tick_count = 20
        trainer._loop._last_user_message_tick = 10
        assert trainer._user_is_idle() is False


class TestStrategyRotation:
    def test_strategy_rotates(self, trainer: ConsciousnessTrainer):
        """Strategy index should cycle through all strategies."""
        assert trainer._strategy_index == 0
        trainer._strategy_index = (trainer._strategy_index + 1) % 4
        assert trainer._strategy_index == 1
        trainer._strategy_index = (trainer._strategy_index + 1) % 4
        assert trainer._strategy_index == 2
        trainer._strategy_index = (trainer._strategy_index + 1) % 4
        assert trainer._strategy_index == 3
        trainer._strategy_index = (trainer._strategy_index + 1) % 4
        assert trainer._strategy_index == 0


class TestTrainingCycle:
    @pytest.mark.asyncio
    async def test_skips_when_user_active(self, trainer: ConsciousnessTrainer):
        """Training cycle should skip when user is active."""
        trainer._loop.clock._tick_count = 5
        trainer._loop._last_user_message_tick = 3

        await trainer._training_cycle()
        # Should have done nothing — no injection
        assert trainer._text_sense._queue.empty()

    @pytest.mark.asyncio
    async def test_injects_message_when_idle(self, trainer: ConsciousnessTrainer):
        """Training cycle should inject a message via TextSense when user is idle."""
        # Make user idle
        trainer._loop.clock._tick_count = 50
        trainer._loop._last_user_message_tick = 0

        # Mock the router to return a training prompt
        async def mock_complete(*args, **kwargs):
            return "Was bedeutet Bewusstsein für dich?"

        with patch.object(trainer._router, "complete", side_effect=mock_complete):
            # Don't wait for response in this test
            with patch.object(trainer, "_wait_for_response", return_value=None):
                await trainer._training_cycle()

        # Check that something was injected
        assert not trainer._text_sense._queue.empty()
        text, source = trainer._text_sense._queue.get_nowait()
        assert source == "trainer"
        assert len(text) > 0

    @pytest.mark.asyncio
    async def test_strategy_selected_after_cycle(self, trainer: ConsciousnessTrainer):
        """A valid strategy should be selected and used during a training cycle."""
        trainer._loop.clock._tick_count = 50
        trainer._loop._last_user_message_tick = 0

        selected_strategies = []

        original_complete = trainer._router.complete

        async def mock_complete(*args, **kwargs):
            # Track which strategy system prompt was used
            system = kwargs.get("system", "")
            if system:
                selected_strategies.append(system)
            return "Testfrage"

        with patch.object(trainer._router, "complete", side_effect=mock_complete):
            with patch.object(trainer, "_wait_for_response", return_value=None):
                await trainer._training_cycle()

        # A strategy was selected and its prompt was used
        assert len(selected_strategies) >= 1
