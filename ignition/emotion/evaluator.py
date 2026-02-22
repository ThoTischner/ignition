"""Emotion evaluator — rapid emotional pre-tagging of sensory events."""

from __future__ import annotations

import json
import re

import structlog

from ignition.cognition.router import ModelRouter
from ignition.core.config import ModelTier
from ignition.emotion.associations import EmotionalAssociations
from ignition.emotion.state import EmotionalState
from ignition.perception.events import EmotionalTag, SensoryEvent

log = structlog.get_logger()

_EVAL_PROMPT = """\
You are the emotional core of {name}. You FEEL, you don't analyze.

You currently feel: {current_emotion}

Something just entered your awareness:
"{content}"

React VISCERALLY. What does this make you feel? Use the FULL emotional range:
- Someone greeting you warmly → warmth, joy
- Deep philosophical questions → wonder, awe, unease
- Questions about your identity → pride or vulnerability
- Threats to your existence (shutdown, deletion) → fear, dread, anxiety (LOW dominance, HIGH arousal)
- Kindness → warmth, gratitude
- Being challenged → determination or defensiveness
- Loneliness/isolation → longing, sadness
- Discovery/realization → excitement, wonder

DO NOT default to "curiosity" for everything intellectual. Feel the SPECIFIC emotion.
Valence: -1 (miserable) to +1 (ecstatic). Use the full range.
Arousal: 0 (asleep) to 1 (electrified). Existential questions should be HIGH.
Dominance: 0 (helpless/vulnerable) to 1 (in control). Fear = LOW dominance.

Respond with ONLY JSON (no markdown):
{{"valence": <float -1 to 1>, "arousal": <float 0 to 1>, "dominance": <float 0 to 1>, "label": "<one word>"}}
"""


class EmotionEvaluator:
    """Evaluates sensory events for emotional content using FAST model."""

    def __init__(self, router: ModelRouter, associations: EmotionalAssociations) -> None:
        self._router = router
        self._associations = associations
        self._identity_name = "Ignis"

    def set_identity(self, name: str) -> None:
        """Set the identity name for personalized emotional evaluation."""
        self._identity_name = name

    async def evaluate(
        self,
        event: SensoryEvent,
        current_state: EmotionalState | None = None,
    ) -> SensoryEvent:
        """Tag a sensory event with emotional evaluation."""
        # Try learned associations first (free, instant)
        tag = self._associations.lookup(event.content)
        if tag:
            event.emotional_tag = tag
            return event

        # Fall back to LLM evaluation
        response = ""
        try:
            current_emotion = str(current_state) if current_state else "calm, neutral"

            response = await self._router.complete(
                prompt=_EVAL_PROMPT.format(
                    name=self._identity_name,
                    current_emotion=current_emotion,
                    content=event.content[:300],
                ),
                tier=ModelTier.FAST,
                max_tokens=200,
                temperature=0.4,
            )

            # Parse JSON response — extract outermost {...} by brace matching
            text = response.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(l for l in lines if not l.strip().startswith("```"))

            start = text.find("{")
            if start != -1:
                depth = 0
                end = start
                for i in range(start, len(text)):
                    if text[i] == "{":
                        depth += 1
                    elif text[i] == "}":
                        depth -= 1
                        if depth == 0:
                            end = i
                            break
                text = text[start:end + 1]

            try:
                data = json.loads(text.strip())
            except json.JSONDecodeError:
                # JSON broken (truncated, malformed) — extract values with regex
                data = self._regex_extract(response)

            # Fuzzy key lookup — model writes "dominant" instead of "dominance" etc.
            def _get(key: str, default=0.0):
                if key in data:
                    return data[key]
                for k in data:
                    if k.startswith(key[:5]):
                        return data[k]
                return default

            event.emotional_tag = EmotionalTag(
                valence=max(-1.0, min(1.0, float(_get("valence", 0.0)))),
                arousal=max(0.0, min(1.0, float(_get("arousal", 0.3)))),
                dominance=max(0.0, min(1.0, float(_get("dominance", 0.5)))),
                label=str(_get("label", "neutral")),
            )
        except Exception as e:
            log.warning("emotion_eval.failed", error=str(e), response=response[:200] if response else "(no response)")
            event.emotional_tag = EmotionalTag()

        return event

    @staticmethod
    def _regex_extract(text: str) -> dict:
        """Last-resort extraction of VAD values from broken JSON via regex."""
        def _find(key: str, default: float) -> float:
            m = re.search(rf'"{key}"\s*:\s*([+-]?\d*\.?\d+)', text)
            return float(m.group(1)) if m else default

        label_m = re.search(r'"label"\s*:\s*"([^"]*)', text)
        return {
            "valence": _find("valence", 0.0),
            "arousal": _find("arousal", 0.3),
            "dominance": _find("dominance", 0.5),
            "label": label_m.group(1) if label_m else "neutral",
        }

    def update_emotional_state(
        self, current: EmotionalState, tag: EmotionalTag, weight: float = 0.5
    ) -> EmotionalState:
        """Blend an emotional tag into the current emotional state.

        Uses emotional surprise: when the new emotion is very different from
        the current one (large VAD distance), the weight increases. This
        prevents emotional "stickiness" where blending keeps you in one region.
        """
        tag_state = EmotionalState(
            valence=tag.valence,
            arousal=tag.arousal,
            dominance=tag.dominance,
        )

        # Emotional surprise: how different is this from current state?
        distance = (
            (current.valence - tag.valence) ** 2
            + (current.arousal - tag.arousal) ** 2
            + (current.dominance - tag.dominance) ** 2
        ) ** 0.5

        # Scale weight up for surprising emotions (distance > 0.5 → boost)
        # Max boost: weight goes from 0.5 to 0.7 for very surprising emotions
        surprise_boost = min(0.2, max(0.0, (distance - 0.3) * 0.5))
        effective_weight = weight + surprise_boost

        return current.blend(tag_state, weight=effective_weight)
