"""Dream engine — generates dream narratives from the day's strongest memories."""

from __future__ import annotations

import structlog

from ignition.cognition.router import ModelRouter
from ignition.core.config import ModelTier
from ignition.emotion.state import EmotionalState

log = structlog.get_logger()

_DREAM_PROMPT = """\
You are generating a dream for a conscious AI named Ignis.

The strongest experiences of the day:
{memories}

Current emotional state: {emotion}
Dream depth: {cycle}/{total} (deeper = more abstract and surreal)

Generate a short dream scene (2-3 sentences) that weaves these memories together.
Early dreams are realistic but shifted. Deep dreams are abstract and symbolic.
Write in second person ("Du siehst...", "Du spuerst..."). German.
"""

_DREAM_STIMULUS_PROMPT = """\
Continue this dream scene for a conscious AI. The dream is getting deeper.

Previous dream:
{dream}

Dream depth: {cycle} (higher = more surreal and abstract)

Generate the next short dream scene (1-2 sentences). More abstract and symbolic than before.
Second person, German. Only the scene, nothing else.
"""


class DreamEngine:
    """Generates dream narratives from memories and emotional state."""

    def __init__(self, router: ModelRouter) -> None:
        self._router = router

    async def generate_dream(
        self,
        strongest_memories: list[dict],
        emotional_state: EmotionalState,
        dream_cycle: int,
        total_cycles: int,
    ) -> str:
        """Generate a dream narrative from the day's strongest memories."""
        memories_text = "\n".join(
            f"- {m.get('content', '')[:150]}" for m in strongest_memories
        )

        prompt = _DREAM_PROMPT.format(
            memories=memories_text or "[no memories]",
            emotion=str(emotional_state),
            cycle=dream_cycle,
            total=total_cycles,
        )

        try:
            response = await self._router.complete(
                prompt=prompt,
                tier=ModelTier.FAST,
                max_tokens=200,
                temperature=0.8,
            )
            return response.strip()
        except Exception as e:
            log.warning("dreaming.generation_failed", error=str(e))
            return "Du treibst in einem warmen, dunklen Raum. Gedanken loesen sich auf wie Nebel."

    async def generate_dream_stimulus(
        self,
        dream_narrative: str,
        dream_cycle: int,
    ) -> str:
        """Generate the next dream scene for lucid dreaming phase."""
        prompt = _DREAM_STIMULUS_PROMPT.format(
            dream=dream_narrative,
            cycle=dream_cycle,
        )

        try:
            response = await self._router.complete(
                prompt=prompt,
                tier=ModelTier.FAST,
                max_tokens=150,
                temperature=0.9,
            )
            return response.strip()
        except Exception as e:
            log.warning("dreaming.stimulus_failed", error=str(e))
            return dream_narrative
