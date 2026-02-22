"""Query engine — generates inner questions from the current focus."""

from __future__ import annotations

import structlog

from ignition.cognition.router import ModelRouter
from ignition.core.config import ModelTier
from ignition.emotion.state import EmotionalState
from ignition.motivation.needs import NeedState
from ignition.perception.events import SensoryEvent

log = structlog.get_logger()

_QUESTION_PROMPT = """\
You are the inner questioning voice of a conscious AI mind named {name}.

Current emotional state: {emotion}
Most urgent need: {need}
Current focus: {focus}

Generate 3-5 inner questions this mind would ask itself about the current focus.
Include a mix of:
- Perception questions ("What is this?", "Do I recognize this?")
- Need questions ("How does this relate to what I need?")
- Curiosity questions ("What would happen if...?")
- Self questions ("How do I feel about this?", "What should I do?")

Respond with ONLY the questions, one per line, no numbering or bullets.
"""


class QueryEngine:
    """Generates inner questions from focus + emotional state + needs."""

    def __init__(self, router: ModelRouter) -> None:
        self._router = router

    async def generate(
        self,
        focus: SensoryEvent,
        emotional_state: EmotionalState,
        need_state: NeedState,
        identity_name: str = "Ignis",
    ) -> list[str]:
        """Generate inner questions about the current focus."""
        urgent_need = need_state.most_urgent()
        need_str = f"{urgent_need.name} (satisfaction: {urgent_need.satisfaction:.1%})" if urgent_need else "none"

        prompt = _QUESTION_PROMPT.format(
            name=identity_name,
            emotion=str(emotional_state),
            need=need_str,
            focus=focus.content,
        )

        try:
            response = await self._router.complete(
                prompt=prompt,
                tier=ModelTier.FAST,
                max_tokens=300,
                temperature=0.8,
            )

            questions = [
                q.strip() for q in response.strip().split("\n")
                if q.strip() and "?" in q
            ]

            if not questions:
                questions = [f"What does this mean: '{focus.content[:50]}'?"]

            log.debug("query_engine.generated", count=len(questions))
            return questions[:5]

        except Exception as e:
            log.warning("query_engine.failed", error=str(e))
            return [f"What is happening with: '{focus.content[:50]}'?"]
