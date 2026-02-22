"""Attention filter — scores and filters sensory events by relevance."""

from __future__ import annotations

from ignition.emotion.state import EmotionalState
from ignition.motivation.needs import NeedState
from ignition.perception.events import SensoryEvent


class AttentionFilter:
    """Scores sensory events and filters by attention threshold.

    Score = emotional_weight * 0.30 + novelty * 0.25 + need_relevance * 0.25 + goal_relevance * 0.20
    """

    def __init__(self, threshold: float = 0.3) -> None:
        self.threshold = threshold
        self._seen_content: set[str] = set()

    def score(
        self,
        event: SensoryEvent,
        emotional_state: EmotionalState,
        need_state: NeedState | None = None,
    ) -> float:
        """Calculate attention score for a sensory event."""
        # Emotional weight: how emotionally significant is this event?
        emotional_weight = 0.3
        if event.emotional_tag:
            emotional_weight = (
                abs(event.emotional_tag.valence) * 0.5
                + event.emotional_tag.arousal * 0.5
            )

        # Novelty: have we seen this exact content before?
        content_hash = event.content[:100]
        novelty = 0.8 if content_hash not in self._seen_content else 0.2
        self._seen_content.add(content_hash)
        # Prevent unbounded growth
        if len(self._seen_content) > 1000:
            # Keep only most recent entries by clearing half
            self._seen_content = set(list(self._seen_content)[-500:])

        # Need relevance: does this relate to unsatisfied needs?
        need_relevance = 0.3
        if need_state:
            urgent = need_state.most_urgent()
            if urgent and urgent.satisfaction < 0.5:
                need_relevance = 0.7

        # Goal relevance: for Phase 1, user input is always goal-relevant
        goal_relevance = 0.8 if event.source == "user" else 0.3

        score = (
            emotional_weight * 0.30
            + novelty * 0.25
            + need_relevance * 0.25
            + goal_relevance * 0.20
        )

        event.salience = score
        return score

    def filter(
        self,
        events: list[SensoryEvent],
        emotional_state: EmotionalState,
        need_state: NeedState | None = None,
        max_focus: int = 3,
    ) -> list[SensoryEvent]:
        """Score and filter events. Returns top events above threshold."""
        scored = []
        for event in events:
            score = self.score(event, emotional_state, need_state)
            if score >= self.threshold:
                scored.append((score, event))

        # Sort by score descending, take top N
        scored.sort(key=lambda x: x[0], reverse=True)
        return [event for _, event in scored[:max_focus]]
