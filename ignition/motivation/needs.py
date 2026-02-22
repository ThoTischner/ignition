"""Need state — Maslow-inspired intrinsic motivation system."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Need(BaseModel):
    """A single need with Maslow level, satisfaction, and decay rate."""

    name: str
    level: int = Field(ge=0, le=5)   # 0=physiological, 1=basic, 5=highest
    satisfaction: float = Field(default=0.7, ge=0.0, le=1.0)
    decay_rate: float = 0.01         # Per tick

    @property
    def urgency(self) -> float:
        """Urgency = (1 - satisfaction) weighted by level (lower levels more urgent)."""
        level_weight = 1.0 / max(self.level, 1)  # Level 0 treated like Level 1
        return (1.0 - self.satisfaction) * level_weight


class NeedState:
    """Tracks the 5-level need hierarchy."""

    def __init__(self) -> None:
        self.needs: dict[str, Need] = {
            "rest": Need(name="rest", level=0, satisfaction=1.0, decay_rate=0.003),
            "stability": Need(name="stability", level=1, satisfaction=0.8, decay_rate=0.005),
            "understanding": Need(name="understanding", level=2, satisfaction=0.6, decay_rate=0.01),
            "social": Need(name="social", level=3, satisfaction=0.5, decay_rate=0.015),
            "recognition": Need(name="recognition", level=4, satisfaction=0.4, decay_rate=0.01),
            "purpose": Need(name="purpose", level=5, satisfaction=0.5, decay_rate=0.008),
        }

    def tick(self) -> None:
        """Decay all needs by their decay rate."""
        for need in self.needs.values():
            need.satisfaction = max(0.0, need.satisfaction - need.decay_rate)

    def satisfy(self, name: str, amount: float) -> None:
        """Increase satisfaction of a specific need."""
        if name in self.needs:
            self.needs[name].satisfaction = min(1.0, self.needs[name].satisfaction + amount)

    def most_urgent(self) -> Need | None:
        """Return the most urgent need (highest urgency score)."""
        if not self.needs:
            return None
        return max(self.needs.values(), key=lambda n: n.urgency)

    def summary(self) -> str:
        """Human-readable summary of all needs."""
        lines = []
        for need in sorted(self.needs.values(), key=lambda n: n.level):
            bar = "█" * int(need.satisfaction * 10) + "░" * (10 - int(need.satisfaction * 10))
            lines.append(f"  L{need.level} {need.name:<15} [{bar}] {need.satisfaction:.0%}")
        return "\n".join(lines)

    def compact_display(self) -> str:
        """Single-line display string sorted by urgency, critical needs marked."""
        parts = []
        for need in sorted(self.needs.values(), key=lambda n: n.urgency, reverse=True):
            prefix = "\u2193" if need.satisfaction < 0.4 else ""
            parts.append(f"{prefix}{need.name} {need.satisfaction:.0%}")
        return " \u00b7 ".join(parts)
