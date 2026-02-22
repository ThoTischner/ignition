"""Unit tests for cascading tier fallback in ModelRouter."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from ignition.cognition.router import ModelRouter
from ignition.core.config import IgnitionConfig, ModelProvider, ModelTier


@pytest.fixture
def config_with_chains(tmp_path: Path) -> IgnitionConfig:
    """Config with multi-provider chains per tier."""
    return IgnitionConfig(
        cerebras_api_key="test-key",
        groq_api_key="test-groq-key",
        sambanova_api_key="test-samba-key",
        mistral_api_key="test-mistral-key",
        fast_chain="cerebras:llama3.1-8b,groq:llama-3.3-70b-versatile,mistral:open-mistral-nemo",
        medium_chain="cerebras:gpt-oss-120b,groq:qwen/qwen3-32b",
        deep_chain="sambanova:DeepSeek-R1",
        trainer_chain="mistral:mistral-small-latest,groq:llama-3.3-70b-versatile",
        soul_seed_path=Path("soul_seeds/default"),
        chromadb_path=tmp_path / "chromadb",
        state_path=tmp_path / "state.json",
    )


@pytest.fixture
def config_legacy_fallback(tmp_path: Path) -> IgnitionConfig:
    """Config using legacy single-fallback (no chain strings)."""
    return IgnitionConfig(
        cerebras_api_key="test-key",
        groq_api_key="test-groq-key",
        sambanova_api_key="test-samba-key",
        fast_provider=ModelProvider.CEREBRAS,
        fast_model="llama3.1-8b",
        medium_provider=ModelProvider.CEREBRAS,
        medium_model="gpt-oss-120b",
        deep_provider=ModelProvider.SAMBANOVA,
        deep_model="DeepSeek-R1",
        fast_fallback_provider=ModelProvider.GROQ,
        fast_fallback_model="llama-3.3-70b-versatile",
        medium_fallback_provider=ModelProvider.GROQ,
        medium_fallback_model="qwen-qwq-32b",
        deep_fallback_provider=ModelProvider.GROQ,
        deep_fallback_model="deepseek-r1-distill-llama-70b",
        fast_chain="",
        medium_chain="",
        deep_chain="",
        trainer_chain="",
        soul_seed_path=Path("soul_seeds/default"),
        chromadb_path=tmp_path / "chromadb",
        state_path=tmp_path / "state.json",
    )


@pytest.fixture
def config_no_fallback(tmp_path: Path) -> IgnitionConfig:
    """Config with only primary providers, no chains or fallbacks."""
    return IgnitionConfig(
        cerebras_api_key="test-key",
        sambanova_api_key="test-samba-key",
        fast_provider=ModelProvider.CEREBRAS,
        fast_model="llama3.1-8b",
        medium_provider=ModelProvider.CEREBRAS,
        medium_model="gpt-oss-120b",
        deep_provider=ModelProvider.SAMBANOVA,
        deep_model="DeepSeek-R1",
        fast_fallback_provider=None,
        fast_fallback_model="",
        medium_fallback_provider=None,
        medium_fallback_model="",
        deep_fallback_provider=None,
        deep_fallback_model="",
        trainer_fallback_provider=None,
        trainer_fallback_model="",
        fast_chain="",
        medium_chain="",
        deep_chain="",
        trainer_chain="",
        soul_seed_path=Path("soul_seeds/default"),
        chromadb_path=tmp_path / "chromadb",
        state_path=tmp_path / "state.json",
    )


class TestCascadePrimarySuccess:
    """When the first provider works, no cascade needed."""

    @pytest.mark.asyncio
    async def test_primary_returns_directly(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        router._dispatch = AsyncMock(return_value="ok")

        result = await router.complete("test", tier=ModelTier.MEDIUM)

        assert result == "ok"
        assert router._dispatch.call_count == 1
        assert router.last_tier_used == ModelTier.MEDIUM

    @pytest.mark.asyncio
    async def test_last_tier_used_tracks_requested(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        router._dispatch = AsyncMock(return_value="deep result")

        await router.complete("test", tier=ModelTier.DEEP)

        assert router.last_tier_used == ModelTier.DEEP


class TestCascadeWithinTier:
    """When primary fails, try next provider in same tier's chain."""

    @pytest.mark.asyncio
    async def test_second_provider_in_chain(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        rate_err = _make_rate_limit_error()

        # FAST chain: cerebras fails → groq succeeds
        router._dispatch = AsyncMock(
            side_effect=[rate_err, "groq result"]
        )

        result = await router.complete("test", tier=ModelTier.FAST)

        assert result == "groq result"
        assert router._dispatch.call_count == 2
        assert router.last_tier_used == ModelTier.FAST

        # Verify second call used groq
        second_call = router._dispatch.call_args_list[1]
        assert second_call.kwargs["provider"] == ModelProvider.GROQ

    @pytest.mark.asyncio
    async def test_third_provider_in_chain(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        rate_err = _make_rate_limit_error()

        # FAST chain: cerebras fails → groq fails → mistral succeeds
        router._dispatch = AsyncMock(
            side_effect=[rate_err, rate_err, "mistral result"]
        )

        result = await router.complete("test", tier=ModelTier.FAST)

        assert result == "mistral result"
        assert router._dispatch.call_count == 3
        assert router.last_tier_used == ModelTier.FAST


class TestCascadeAcrossTiers:
    """When all providers in a tier fail, degrade to next lower tier."""

    @pytest.mark.asyncio
    async def test_deep_degrades_to_medium(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        rate_err = _make_rate_limit_error()

        # DEEP chain (1 provider) fails → MEDIUM chain: cerebras succeeds
        router._dispatch = AsyncMock(
            side_effect=[rate_err, "medium result"]
        )

        result = await router.complete("test", tier=ModelTier.DEEP)

        assert result == "medium result"
        assert router.last_tier_used == ModelTier.MEDIUM

    @pytest.mark.asyncio
    async def test_deep_degrades_to_fast(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        rate_err = _make_rate_limit_error()

        # DEEP (1) + MEDIUM (2) all fail → FAST: cerebras succeeds
        router._dispatch = AsyncMock(
            side_effect=[rate_err, rate_err, rate_err, "fast result"]
        )

        result = await router.complete("test", tier=ModelTier.DEEP)

        assert result == "fast result"
        assert router.last_tier_used == ModelTier.FAST

    @pytest.mark.asyncio
    async def test_medium_degrades_to_fast(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        rate_err = _make_rate_limit_error()

        # MEDIUM (2 providers) fail → FAST: cerebras succeeds
        router._dispatch = AsyncMock(
            side_effect=[rate_err, rate_err, "fast result"]
        )

        result = await router.complete("test", tier=ModelTier.MEDIUM)

        assert result == "fast result"
        assert router.last_tier_used == ModelTier.FAST

    @pytest.mark.asyncio
    async def test_trainer_degrades_through_medium_to_fast(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        rate_err = _make_rate_limit_error()

        # TRAINER (2) + MEDIUM (2) + FAST: 3rd provider succeeds
        router._dispatch = AsyncMock(
            side_effect=[rate_err] * 6 + ["last resort result"]
        )

        result = await router.complete("test", tier=ModelTier.TRAINER)

        assert result == "last resort result"
        assert router.last_tier_used == ModelTier.FAST


class TestCascadeExhausted:
    """When ALL providers in ALL tiers fail, backoff and raise."""

    @pytest.mark.asyncio
    async def test_all_exhausted_raises_after_backoff(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        rate_err = _make_rate_limit_error()
        router._dispatch = AsyncMock(side_effect=rate_err)

        with patch("ignition.cognition.router.asyncio.sleep") as mock_sleep:
            with pytest.raises(Exception):
                await router.complete("test", tier=ModelTier.FAST)

            # Should have backed off 30 seconds
            mock_sleep.assert_called_once_with(30)

        # FAST chain has 3 providers → 3 calls
        assert router._dispatch.call_count == 3

    @pytest.mark.asyncio
    async def test_deep_exhaustion_tries_all_tiers(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        rate_err = _make_rate_limit_error()
        router._dispatch = AsyncMock(side_effect=rate_err)

        with patch("ignition.cognition.router.asyncio.sleep"):
            with pytest.raises(Exception):
                await router.complete("test", tier=ModelTier.DEEP)

        # DEEP(1) + MEDIUM(2) + FAST(3) = 6 attempts
        assert router._dispatch.call_count == 6


class TestNonRetriableErrors:
    """Non-retriable errors (bad input, auth) propagate immediately."""

    @pytest.mark.asyncio
    async def test_value_error_propagates(self, config_with_chains):
        router = ModelRouter(config_with_chains)
        router._dispatch = AsyncMock(side_effect=ValueError("bad input"))

        with pytest.raises(ValueError, match="bad input"):
            await router.complete("test", tier=ModelTier.FAST)

        # Only one attempt — didn't try fallbacks
        assert router._dispatch.call_count == 1


class TestLegacyFallback:
    """Legacy single-fallback config (no chains) still works."""

    @pytest.mark.asyncio
    async def test_legacy_primary_plus_fallback(self, config_legacy_fallback):
        router = ModelRouter(config_legacy_fallback)
        rate_err = _make_rate_limit_error()

        router._dispatch = AsyncMock(
            side_effect=[rate_err, "fallback result"]
        )

        result = await router.complete("test", tier=ModelTier.FAST)

        assert result == "fallback result"
        # Primary cerebras + fallback groq
        primary_call = router._dispatch.call_args_list[0]
        fallback_call = router._dispatch.call_args_list[1]
        assert primary_call.kwargs["provider"] == ModelProvider.CEREBRAS
        assert fallback_call.kwargs["provider"] == ModelProvider.GROQ


class TestChainConfig:
    """Config chain_for_tier() parsing and fallback to legacy."""

    def test_parse_chain_string(self, config_with_chains):
        chain = config_with_chains.chain_for_tier(ModelTier.FAST)
        assert len(chain) == 3
        assert chain[0] == (ModelProvider.CEREBRAS, "llama3.1-8b")
        assert chain[1] == (ModelProvider.GROQ, "llama-3.3-70b-versatile")
        assert chain[2] == (ModelProvider.MISTRAL, "open-mistral-nemo")

    def test_legacy_builds_chain(self, config_legacy_fallback):
        chain = config_legacy_fallback.chain_for_tier(ModelTier.FAST)
        assert len(chain) == 2
        assert chain[0] == (ModelProvider.CEREBRAS, "llama3.1-8b")
        assert chain[1] == (ModelProvider.GROQ, "llama-3.3-70b-versatile")

    def test_no_fallback_single_provider(self, config_no_fallback):
        chain = config_no_fallback.chain_for_tier(ModelTier.FAST)
        assert len(chain) == 1
        assert chain[0] == (ModelProvider.CEREBRAS, "llama3.1-8b")

    def test_invalid_provider_skipped(self):
        result = IgnitionConfig._parse_chain("invalid:model,cerebras:llama3.1-8b")
        assert len(result) == 1
        assert result[0] == (ModelProvider.CEREBRAS, "llama3.1-8b")

    def test_empty_chain_string(self):
        result = IgnitionConfig._parse_chain("")
        assert result == []


class TestIsRetriable:
    def test_http_429(self):
        assert ModelRouter._is_retriable(_make_status_error(429)) is True

    def test_http_500(self):
        assert ModelRouter._is_retriable(_make_status_error(500)) is True

    def test_http_502(self):
        assert ModelRouter._is_retriable(_make_status_error(502)) is True

    def test_http_503(self):
        assert ModelRouter._is_retriable(_make_status_error(503)) is True

    def test_http_529(self):
        assert ModelRouter._is_retriable(_make_status_error(529)) is True

    def test_http_400_not_retriable(self):
        assert ModelRouter._is_retriable(_make_status_error(400)) is False

    def test_value_error_not_retriable(self):
        assert ModelRouter._is_retriable(ValueError("nope")) is False

    def test_openai_rate_limit_error(self):
        try:
            import openai
            exc = openai.RateLimitError(
                message="rate limited",
                response=_mock_httpx_response(429),
                body=None,
            )
            assert ModelRouter._is_retriable(exc) is True
        except ImportError:
            pytest.skip("openai not installed")


# --- Helpers ---

def _make_rate_limit_error() -> Exception:
    exc = Exception("rate limited")
    exc.status_code = 429
    return exc


def _make_status_error(status: int) -> Exception:
    exc = Exception(f"HTTP {status}")
    exc.status_code = status
    return exc


def _mock_httpx_response(status: int):
    from unittest.mock import MagicMock
    resp = MagicMock()
    resp.status_code = status
    resp.headers = {}
    resp.json.return_value = {"error": {"message": "rate limited"}}
    return resp
