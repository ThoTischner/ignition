"""Model router — routes LLM calls to the appropriate tier and provider."""

from __future__ import annotations

import asyncio

import structlog

from ignition.core.config import IgnitionConfig, ModelProvider, ModelTier

log = structlog.get_logger()


class ModelRouter:
    """Routes LLM completion requests with cascading tier fallback.

    When the requested tier fails, the router degrades gracefully:
    DEEP → MEDIUM → FAST — like a tired mind that still thinks, just less deeply.

    Within each tier, all configured providers are tried in chain order
    before degrading to the next lower tier.
    """

    # Tier cascade: requested tier → lower tiers as fallback
    _TIER_CASCADE: dict[ModelTier, list[ModelTier]] = {
        ModelTier.DEEP: [ModelTier.DEEP, ModelTier.MEDIUM, ModelTier.FAST],
        ModelTier.MEDIUM: [ModelTier.MEDIUM, ModelTier.FAST],
        ModelTier.FAST: [ModelTier.FAST],
        ModelTier.TRAINER: [ModelTier.TRAINER, ModelTier.MEDIUM, ModelTier.FAST],
    }

    def __init__(self, config: IgnitionConfig) -> None:
        self.config = config
        self.last_tier_used: ModelTier | None = None

        # Call metrics — track tier usage and model calls
        self.tier_calls: dict[str, int] = {"fast": 0, "medium": 0, "deep": 0, "trainer": 0}
        self.model_calls: dict[str, int] = {}  # "provider:model" → count
        self._groq_client = None
        self._google_client = None
        self._anthropic_client = None
        self._openai_client = None
        self._cerebras_client = None
        self._mistral_client = None
        self._sambanova_client = None
        self._ollama_client = None

    def invalidate_clients(self) -> None:
        """Reset all lazy clients so they get re-created with fresh config."""
        self._groq_client = None
        self._google_client = None
        self._anthropic_client = None
        self._openai_client = None
        self._cerebras_client = None
        self._mistral_client = None
        self._sambanova_client = None
        self._ollama_client = None

    # --- Lazy client initialization ---

    @property
    def groq_client(self):
        if self._groq_client is None:
            from groq import AsyncGroq
            self._groq_client = AsyncGroq(api_key=self.config.groq_api_key)
        return self._groq_client

    @property
    def google_client(self):
        if self._google_client is None:
            from google import genai
            self._google_client = genai.Client(api_key=self.config.google_api_key)
        return self._google_client

    @property
    def anthropic_client(self):
        if self._anthropic_client is None:
            import anthropic
            self._anthropic_client = anthropic.AsyncAnthropic(
                api_key=self.config.anthropic_api_key,
            )
        return self._anthropic_client

    @property
    def openai_client(self):
        if self._openai_client is None:
            import openai
            self._openai_client = openai.AsyncOpenAI(
                api_key=self.config.openai_api_key,
            )
        return self._openai_client

    @property
    def cerebras_client(self):
        if self._cerebras_client is None:
            from openai import AsyncOpenAI
            self._cerebras_client = AsyncOpenAI(
                api_key=self.config.cerebras_api_key,
                base_url="https://api.cerebras.ai/v1",
            )
        return self._cerebras_client

    @property
    def mistral_client(self):
        if self._mistral_client is None:
            from openai import AsyncOpenAI
            self._mistral_client = AsyncOpenAI(
                api_key=self.config.mistral_api_key,
                base_url="https://api.mistral.ai/v1",
            )
        return self._mistral_client

    @property
    def sambanova_client(self):
        if self._sambanova_client is None:
            from openai import AsyncOpenAI
            self._sambanova_client = AsyncOpenAI(
                api_key=self.config.sambanova_api_key,
                base_url="https://api.sambanova.ai/v1",
            )
        return self._sambanova_client

    @property
    def ollama_client(self):
        if self._ollama_client is None:
            from openai import AsyncOpenAI
            self._ollama_client = AsyncOpenAI(
                api_key="ollama",
                base_url=self.config.ollama_base_url,
            )
        return self._ollama_client

    # --- Main entry point ---

    _DISPATCH_MAP = {
        ModelProvider.GROQ: "_complete_groq",
        ModelProvider.GOOGLE: "_complete_google",
        ModelProvider.ANTHROPIC: "_complete_anthropic",
        ModelProvider.OPENAI: "_complete_openai",
        ModelProvider.CEREBRAS: "_complete_cerebras",
        ModelProvider.MISTRAL: "_complete_mistral",
        ModelProvider.SAMBANOVA: "_complete_sambanova",
        ModelProvider.OLLAMA: "_complete_ollama",
    }

    async def _dispatch(
        self,
        provider: ModelProvider,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """Dispatch a completion request to the given provider/model."""
        method = getattr(self, self._DISPATCH_MAP[provider])
        result = await method(
            model=model,
            prompt=prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        # Strip <think>...</think> tags from ALL providers — reasoning models
        # (Qwen3, DeepSeek-R1, etc.) output these regardless of provider.
        return self._strip_think_tags(result)

    @staticmethod
    def _is_retriable(exc: BaseException) -> bool:
        """Check if an exception is a retriable rate-limit or server error."""
        # Provider-specific rate limit errors
        for mod_name in ("openai", "groq", "anthropic"):
            try:
                mod = __import__(mod_name)
                if isinstance(exc, mod.RateLimitError):
                    return True
            except (ImportError, AttributeError):
                continue

        # HTTP status-based errors (openai.APIStatusError, groq.APIStatusError, etc.)
        status = getattr(exc, "status_code", None)
        if status in (429, 500, 502, 503, 529):
            return True

        # 400 errors about reasoning_effort — model doesn't support it, try next
        if status == 400 and "reasoning_effort" in str(exc).lower():
            return True

        # Google genai raises generic exceptions with "429" or "RESOURCE_EXHAUSTED" in message
        msg = str(exc).lower()
        if "429" in msg or "resource_exhausted" in msg or "rate limit" in msg:
            return True

        return False

    def call_stats_summary(self) -> str:
        """Format call statistics for display."""
        parts = []
        for tier in ("fast", "medium", "deep"):
            count = self.tier_calls.get(tier, 0)
            if count:
                parts.append(f"{tier[0].upper()}:{count}")
        tier_str = " ".join(parts) if parts else "no calls"

        # Top models by call count
        if self.model_calls:
            top = sorted(self.model_calls.items(), key=lambda x: x[1], reverse=True)[:3]
            model_str = " | ".join(f"{k}({v})" for k, v in top)
        else:
            model_str = ""

        return f"{tier_str}  {model_str}".strip()

    async def complete(
        self,
        prompt: str,
        tier: ModelTier = ModelTier.FAST,
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> str:
        """Send a completion request, cascading through tiers on failure.

        Tries all providers in the requested tier's chain, then degrades
        to lower tiers (DEEP → MEDIUM → FAST) until one responds.
        """
        cascade = self._TIER_CASCADE[tier]
        last_error: Exception | None = None
        reasoning_effort = self.config.reasoning_effort_for_tier(tier)

        for try_tier in cascade:
            chain = self.config.chain_for_tier(try_tier)
            for provider, model in chain:
                try:
                    log.debug(
                        "model_router.trying",
                        requested=tier.value,
                        trying=try_tier.value,
                        provider=provider.value,
                        model=model,
                        reasoning_effort=reasoning_effort,
                    )
                    result = await self._dispatch(
                        provider=provider,
                        model=model,
                        prompt=prompt,
                        system=system,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        reasoning_effort=reasoning_effort,
                    )
                    self.last_tier_used = try_tier
                    # Track call metrics
                    self.tier_calls[try_tier.value] = self.tier_calls.get(try_tier.value, 0) + 1
                    key = f"{provider.value}:{model}"
                    self.model_calls[key] = self.model_calls.get(key, 0) + 1
                    if try_tier != tier:
                        log.warning(
                            "model_router.degraded",
                            requested=tier.value,
                            actual=try_tier.value,
                            provider=provider.value,
                            model=model,
                        )
                    return result
                except Exception as exc:
                    if not self._is_retriable(exc):
                        raise  # Programming errors propagate immediately
                    log.warning(
                        "model_router.provider_failed",
                        tier=try_tier.value,
                        provider=provider.value,
                        model=model,
                        error=str(exc)[:120],
                    )
                    last_error = exc

        # All providers in all tiers exhausted — back off
        log.warning(
            "model_router.all_exhausted",
            requested=tier.value,
            tiers_tried=[t.value for t in cascade],
            backoff_seconds=30,
        )
        await asyncio.sleep(30)
        raise last_error  # type: ignore[misc]

    # --- Provider implementations ---

    async def _complete_groq(
        self,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """Groq API — OpenAI-compatible chat completions with reasoning effort."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        # reasoning_effort per model family on Groq:
        #   gpt-oss models: support "low", "medium", "high"
        #   qwen models: only "none" or "default" (reasoning model with built-in CoT)
        #   llama/other: no reasoning_effort parameter at all
        if "gpt-oss" in model:
            kwargs["reasoning_effort"] = reasoning_effort or "medium"
        elif "qwen" in model.lower():
            kwargs["reasoning_effort"] = "default"

        response = await self.groq_client.chat.completions.create(**kwargs)
        msg = response.choices[0].message
        content = msg.content or ""

        # Debug: log when content is empty but reasoning happened
        if not content:
            log.warning(
                "groq.empty_content",
                model=model,
                reasoning_effort=reasoning_effort,
                finish_reason=response.choices[0].finish_reason,
                usage=str(response.usage) if response.usage else None,
                has_reasoning=bool(getattr(msg, "reasoning_content", None)),
                reasoning_preview=getattr(msg, "reasoning_content", "")[:200] if getattr(msg, "reasoning_content", None) else None,
            )

        return content

    async def _complete_google(
        self,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """Google Gemini API via google-genai SDK."""
        from google.genai import types

        config = types.GenerateContentConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
        if system:
            config.system_instruction = system

        response = await self.google_client.aio.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        return response.text or ""

    async def _complete_anthropic(
        self,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """Anthropic Claude API."""
        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system

        response = await self.anthropic_client.messages.create(**kwargs)
        return response.content[0].text

    async def _complete_openai(
        self,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """OpenAI API — supports reasoning_effort for o-series models."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort

        response = await self.openai_client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    async def _complete_cerebras(
        self,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """Cerebras API — OpenAI-compatible."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = await self.cerebras_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    async def _complete_mistral(
        self,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """Mistral API — OpenAI-compatible."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = await self.mistral_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    async def _complete_sambanova(
        self,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """SambaNova API — OpenAI-compatible."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = await self.sambanova_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    async def _complete_ollama(
        self,
        model: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str = "medium",
    ) -> str:
        """Ollama local API — OpenAI-compatible. Strips <think> tags from R1 models."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        # Force JSON output when the prompt asks for JSON
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if "json" in prompt.lower() or "json" in system.lower():
            kwargs["response_format"] = {"type": "json_object"}

        response = await self.ollama_client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    @staticmethod
    def _strip_think_tags(text: str) -> str:
        """Strip <think>...</think> blocks from reasoning model output."""
        import re
        return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
