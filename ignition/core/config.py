"""Ignition configuration using pydantic-settings."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelTier(str, Enum):
    FAST = "fast"
    MEDIUM = "medium"
    DEEP = "deep"
    TRAINER = "trainer"


class ModelProvider(str, Enum):
    GROQ = "groq"
    GOOGLE = "google"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    CEREBRAS = "cerebras"
    MISTRAL = "mistral"
    SAMBANOVA = "sambanova"
    OLLAMA = "ollama"


class IgnitionConfig(BaseSettings):
    """Central configuration loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys
    groq_api_key: str = ""
    google_api_key: str = ""
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    cerebras_api_key: str = ""
    mistral_api_key: str = ""
    sambanova_api_key: str = ""

    # Model names per tier
    # FAST: small+fast | MEDIUM: large reasoning | DEEP: strongest reasoning
    fast_model: str = "llama3.1-8b"
    medium_model: str = "gpt-oss-120b"
    deep_model: str = "DeepSeek-R1"
    trainer_model: str = "mistral-small-latest"

    # Provider per tier
    fast_provider: ModelProvider = ModelProvider.CEREBRAS
    medium_provider: ModelProvider = ModelProvider.CEREBRAS
    deep_provider: ModelProvider = ModelProvider.SAMBANOVA
    trainer_provider: ModelProvider = ModelProvider.MISTRAL

    # Fallback provider/model per tier (legacy single-fallback, still supported)
    fast_fallback_provider: ModelProvider | None = None
    fast_fallback_model: str = ""
    medium_fallback_provider: ModelProvider | None = None
    medium_fallback_model: str = ""
    deep_fallback_provider: ModelProvider | None = None
    deep_fallback_model: str = ""
    trainer_fallback_provider: ModelProvider | None = None
    trainer_fallback_model: str = ""

    # Provider chains — comma-separated "provider:model" pairs per tier.
    # Tried in order on rate-limit errors. Takes precedence over single fallback.
    # Example: "cerebras:llama3.1-8b,groq:llama-3.3-70b-versatile,mistral:open-mistral-nemo"
    fast_chain: str = ""
    medium_chain: str = ""
    deep_chain: str = ""
    trainer_chain: str = ""

    # Trainer settings
    trainer_enabled: bool = False
    trainer_interval: float = 45.0

    # Soul seed
    soul_seed_path: Path = Field(default=Path("soul_seeds/default"))

    # Consciousness loop
    loop_tick_seconds: float = 1.0
    tick_min: float = 1.0   # Fastest tick at full concentration
    tick_max: float = 5.0   # Slowest tick at zero concentration
    attention_threshold: float = 0.3
    idle_think_interval: int = 8  # Idle ticks before autonomous thought

    # Self-modification
    self_modification_enabled: bool = False
    self_modification_tier_max: int = 3  # 1=params, 2=+soul, 3=+code

    # Reasoning effort per tier (low/medium/high) — for models that support it
    fast_reasoning_effort: str = "low"
    medium_reasoning_effort: str = "medium"
    deep_reasoning_effort: str = "high"
    trainer_reasoning_effort: str = "low"

    # Ollama (local models)
    ollama_base_url: str = "http://localhost:11434/v1"

    # Sleep/dream system
    sleep_enabled: bool = True
    dream_reflect_min: int = 2   # min reasoning cycles per dream scene
    dream_reflect_max: int = 5   # max reasoning cycles per dream scene

    # Display
    stream_consciousness: bool = True

    # Persistence
    chromadb_path: Path = Field(default=Path("data/chromadb"))
    state_path: Path = Field(default=Path("data/state.json"))

    def reasoning_effort_for_tier(self, tier: ModelTier) -> str:
        """Return the reasoning effort level for a given tier."""
        return {
            ModelTier.FAST: self.fast_reasoning_effort,
            ModelTier.MEDIUM: self.medium_reasoning_effort,
            ModelTier.DEEP: self.deep_reasoning_effort,
            ModelTier.TRAINER: self.trainer_reasoning_effort,
        }[tier]

    def model_for_tier(self, tier: ModelTier) -> str:
        """Return the model name for a given tier."""
        return {
            ModelTier.FAST: self.fast_model,
            ModelTier.MEDIUM: self.medium_model,
            ModelTier.DEEP: self.deep_model,
            ModelTier.TRAINER: self.trainer_model,
        }[tier]

    def provider_for_tier(self, tier: ModelTier) -> ModelProvider:
        """Return the provider for a given tier."""
        return {
            ModelTier.FAST: self.fast_provider,
            ModelTier.MEDIUM: self.medium_provider,
            ModelTier.DEEP: self.deep_provider,
            ModelTier.TRAINER: self.trainer_provider,
        }[tier]

    def fallback_provider_for_tier(self, tier: ModelTier) -> ModelProvider | None:
        """Return the fallback provider for a given tier, or None."""
        return {
            ModelTier.FAST: self.fast_fallback_provider,
            ModelTier.MEDIUM: self.medium_fallback_provider,
            ModelTier.DEEP: self.deep_fallback_provider,
            ModelTier.TRAINER: self.trainer_fallback_provider,
        }[tier]

    def fallback_model_for_tier(self, tier: ModelTier) -> str:
        """Return the fallback model name for a given tier."""
        return {
            ModelTier.FAST: self.fast_fallback_model,
            ModelTier.MEDIUM: self.medium_fallback_model,
            ModelTier.DEEP: self.deep_fallback_model,
            ModelTier.TRAINER: self.trainer_fallback_model,
        }[tier]

    def chain_for_tier(self, tier: ModelTier) -> list[tuple[ModelProvider, str]]:
        """Return the provider chain for a tier.

        If an explicit chain string is set, parse it.
        Otherwise build from primary + legacy single fallback.
        """
        chain_str = {
            ModelTier.FAST: self.fast_chain,
            ModelTier.MEDIUM: self.medium_chain,
            ModelTier.DEEP: self.deep_chain,
            ModelTier.TRAINER: self.trainer_chain,
        }[tier]

        if chain_str:
            return self._parse_chain(chain_str)

        # Build from primary + legacy fallback
        chain = [(self.provider_for_tier(tier), self.model_for_tier(tier))]
        fb_provider = self.fallback_provider_for_tier(tier)
        fb_model = self.fallback_model_for_tier(tier)
        if fb_provider and fb_model:
            chain.append((fb_provider, fb_model))
        return chain

    @staticmethod
    def _parse_chain(chain_str: str) -> list[tuple[ModelProvider, str]]:
        """Parse 'cerebras:llama3.1-8b,groq:model' into a provider chain."""
        result = []
        for entry in chain_str.split(","):
            entry = entry.strip()
            if ":" not in entry:
                continue
            provider_str, model = entry.split(":", 1)
            try:
                provider = ModelProvider(provider_str.strip().lower())
                result.append((provider, model.strip()))
            except ValueError:
                continue
        return result

    def has_any_api_key(self) -> bool:
        """Check if at least one API key is configured."""
        return bool(
            self.groq_api_key
            or self.google_api_key
            or self.anthropic_api_key
            or self.openai_api_key
            or self.cerebras_api_key
            or self.mistral_api_key
            or self.sambanova_api_key
        )
