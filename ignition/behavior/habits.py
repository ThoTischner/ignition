"""Habit system — habits form, strengthen, weaken, and die over time.

Based on the habit loop: Cue → Craving → Response → Reward.
Habits influence reasoning through prompt context and form automatically
when action patterns repeat with positive emotional reward.
"""

from __future__ import annotations

from collections import deque

import structlog
from pydantic import BaseModel, Field

from ignition.core.soul_loader import HabitSeed

log = structlog.get_logger()


class Habit(BaseModel):
    """A single habit with its formation loop."""

    name: str
    cue: str
    craving: str
    response: str
    reward_history: list[float] = Field(default_factory=list)
    strength: float = 0.5
    trigger_count: int = 0
    ticks_since_trigger: int = 0
    is_seed: bool = False

    @property
    def avg_reward(self) -> float:
        if not self.reward_history:
            return 0.0
        return sum(self.reward_history) / len(self.reward_history)

    def reinforce(self, reward: float) -> None:
        """Reinforce habit with a reward signal."""
        self.reward_history.append(reward)
        if len(self.reward_history) > 10:
            self.reward_history = self.reward_history[-10:]

        self.trigger_count += 1
        self.ticks_since_trigger = 0

        # Positive reward strengthens, negative weakens
        delta = reward * 0.05
        self.strength = max(0.0, min(1.0, self.strength + delta))

    def decay(self) -> None:
        """Decay unused habit — habits fade if not triggered."""
        self.ticks_since_trigger += 1
        if self.ticks_since_trigger > 100:
            self.strength = max(0.0, self.strength - 0.001)


class ActionPattern(BaseModel):
    """A recorded action pattern — candidate for habit formation."""

    cue_keywords: list[str]
    response_type: str
    response_summary: str
    reward: float
    count: int = 1


class HabitSystem:
    """Manages habits: loading, matching, reinforcement, formation, and decay."""

    _MAX_HABITS = 20

    def __init__(self) -> None:
        self.habits: list[Habit] = []
        self._action_buffer: deque[ActionPattern] = deque(maxlen=50)

    def load_from_seed(self, seeds: list[HabitSeed]) -> None:
        """Load initial habits from soul seed."""
        for seed in seeds:
            self.habits.append(
                Habit(
                    name=seed.name,
                    cue=seed.cue,
                    craving=seed.craving,
                    response=seed.response,
                    reward_history=seed.reward_history.copy(),
                    strength=seed.strength,
                    is_seed=True,
                )
            )

    def get_relevant(self, context: str, top_n: int = 3) -> list[Habit]:
        """Find habits relevant to current context by keyword matching."""
        context_lower = context.lower()
        scored: list[tuple[float, Habit]] = []

        for habit in self.habits:
            if habit.strength < 0.1:
                continue

            cue_words = set(habit.cue.lower().replace("_", " ").split())
            context_words = set(context_lower.split())
            overlap = len(cue_words & context_words)

            # Check substring match too
            cue_phrase = habit.cue.lower().replace("_", " ")
            if cue_phrase in context_lower:
                overlap += 2

            if overlap > 0:
                score = overlap * habit.strength
                scored.append((score, habit))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [h for _, h in scored[:top_n]]

    def record_action(
        self,
        focus_content: str,
        focus_source: str,
        action_type: str,
        action_content: str,
        reward: float,
    ) -> None:
        """Record an action for habit formation tracking."""
        keywords = [w.lower() for w in focus_content.split() if len(w) > 3][:5]
        if not keywords:
            return

        # Check if similar pattern exists in buffer
        for pattern in self._action_buffer:
            overlap = len(set(pattern.cue_keywords) & set(keywords))
            if overlap >= 2 and pattern.response_type == action_type:
                pattern.count += 1
                pattern.reward = (
                    pattern.reward * (pattern.count - 1) + reward
                ) / pattern.count
                self._maybe_form_habit(pattern)
                return

        self._action_buffer.append(
            ActionPattern(
                cue_keywords=keywords,
                response_type=action_type,
                response_summary=action_content[:100] if action_content else "",
                reward=reward,
            )
        )

    def reinforce_matching(self, context: str, reward: float) -> None:
        """Reinforce all habits matching the current context."""
        relevant = self.get_relevant(context)
        for habit in relevant:
            habit.reinforce(reward)
            log.debug(
                "habit.reinforced",
                name=habit.name,
                reward=f"{reward:.2f}",
                strength=f"{habit.strength:.2f}",
            )

    def tick(self) -> None:
        """Tick all habits — decay unused ones, prune dead ones."""
        for habit in self.habits:
            habit.decay()

        before = len(self.habits)
        self.habits = [h for h in self.habits if h.is_seed or h.strength > 0.05]
        removed = before - len(self.habits)
        if removed:
            log.info("habit.pruned", count=removed)

    def _maybe_form_habit(self, pattern: ActionPattern) -> None:
        """Check if a repeated pattern should become a new habit."""
        if pattern.count < 3:
            return
        if pattern.reward < 0.1:
            return
        if len(self.habits) >= self._MAX_HABITS:
            return

        # Don't form if similar habit already exists
        for habit in self.habits:
            cue_words = set(habit.cue.lower().replace("_", " ").split())
            if len(cue_words & set(pattern.cue_keywords)) >= 2:
                return

        name = f"learned_{'_'.join(pattern.cue_keywords[:2])}"
        new_habit = Habit(
            name=name,
            cue=" ".join(pattern.cue_keywords),
            craving="wiederholung_eines_guten_musters",
            response=f"{pattern.response_type}: {pattern.response_summary[:80]}",
            reward_history=[pattern.reward],
            strength=0.3,
            is_seed=False,
        )
        self.habits.append(new_habit)
        log.info(
            "habit.formed",
            name=name,
            cue=new_habit.cue,
            response_type=pattern.response_type,
            avg_reward=f"{pattern.reward:.2f}",
            repetitions=pattern.count,
        )

    def describe_for_prompt(self, context: str = "") -> str:
        """Describe habits for the reasoning prompt context."""
        if not self.habits:
            return ""

        relevant = self.get_relevant(context, top_n=3) if context else []
        strong = [h for h in self.habits if h.strength > 0.5 and h not in relevant][:3]

        lines = []
        if relevant:
            lines.append("Habits triggered by this situation:")
            for h in relevant:
                lines.append(
                    f"  - {h.name} ({h.strength:.0%}): {h.cue} → {h.response}"
                )

        if strong:
            lines.append("Your general tendencies:")
            for h in strong:
                lines.append(f"  - {h.name} ({h.strength:.0%}): {h.response}")

        return "\n".join(lines) if lines else ""

    def to_state(self) -> list[dict]:
        """Serialize dynamically formed habits for state persistence."""
        return [
            {
                "name": h.name,
                "cue": h.cue,
                "craving": h.craving,
                "response": h.response,
                "reward_history": h.reward_history,
                "strength": h.strength,
                "trigger_count": h.trigger_count,
                "ticks_since_trigger": h.ticks_since_trigger,
            }
            for h in self.habits
            if not h.is_seed
        ]

    def from_state(self, data: list[dict]) -> None:
        """Restore dynamically formed habits from saved state."""
        for h_data in data:
            self.habits.append(
                Habit(
                    name=h_data["name"],
                    cue=h_data["cue"],
                    craving=h_data.get("craving", ""),
                    response=h_data["response"],
                    reward_history=h_data.get("reward_history", []),
                    strength=h_data.get("strength", 0.3),
                    trigger_count=h_data.get("trigger_count", 0),
                    ticks_since_trigger=h_data.get("ticks_since_trigger", 0),
                    is_seed=False,
                )
            )
