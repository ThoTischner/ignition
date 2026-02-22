"""Soul seed loader — reads YAML files and returns a structured SoulSeed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from ignition.emotion.state import EmotionalState


class CoreValue(BaseModel):
    name: str
    description: str
    weight: float = 0.5


class Identity(BaseModel):
    name: str = "Ignis"
    origin_story: str = ""
    core_values: list[CoreValue] = Field(default_factory=list)
    purpose: str = ""


class Personality(BaseModel):
    big_five: dict[str, float] = Field(default_factory=dict)
    communication_style: dict[str, float] = Field(default_factory=dict)
    temperament: dict[str, float] = Field(default_factory=dict)


class EmotionalAssociation(BaseModel):
    stimulus: str
    emotion: str
    valence: float = 0.0
    arousal: float = 0.3
    dominance: float = 0.5


class EmotionalSeed(BaseModel):
    baseline: EmotionalState = Field(default_factory=EmotionalState)
    associations: list[EmotionalAssociation] = Field(default_factory=list)


class HabitSeed(BaseModel):
    name: str
    cue: str
    craving: str
    response: str
    reward_history: list[float] = Field(default_factory=list)
    strength: float = 0.5


class MemorySeed(BaseModel):
    content: str
    emotion: str = "neutral"
    valence: float = 0.0
    arousal: float = 0.3
    importance: float = 0.5
    tags: list[str] = Field(default_factory=list)


class SoulSeed(BaseModel):
    """Complete soul seed — everything needed to boot a consciousness."""

    identity: Identity = Field(default_factory=Identity)
    personality: Personality = Field(default_factory=Personality)
    emotions: EmotionalSeed = Field(default_factory=EmotionalSeed)
    habits: list[HabitSeed] = Field(default_factory=list)
    knowledge: dict[str, list[str]] = Field(default_factory=dict)
    memories: list[MemorySeed] = Field(default_factory=list)


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file, return empty dict if not found."""
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


class SoulLoader:
    """Loads soul seed from a directory of YAML files."""

    def __init__(self, seed_path: Path) -> None:
        self.seed_path = seed_path

    def load(self) -> SoulSeed:
        """Load and parse all soul seed files."""
        identity_data = _load_yaml(self.seed_path / "identity.yaml")
        personality_data = _load_yaml(self.seed_path / "personality.yaml")
        emotions_data = _load_yaml(self.seed_path / "emotions.yaml")
        habits_data = _load_yaml(self.seed_path / "habits.yaml")
        knowledge_data = _load_yaml(self.seed_path / "knowledge.yaml")
        memories_data = _load_yaml(self.seed_path / "memories.yaml")

        # Parse emotional baseline
        baseline_raw = emotions_data.get("baseline", {})
        emotional_seed = EmotionalSeed(
            baseline=EmotionalState(**baseline_raw) if baseline_raw else EmotionalState(),
            associations=[
                EmotionalAssociation(**a) for a in emotions_data.get("associations", [])
            ],
        )

        return SoulSeed(
            identity=Identity(**identity_data) if identity_data else Identity(),
            personality=Personality(**personality_data) if personality_data else Personality(),
            emotions=emotional_seed,
            habits=[HabitSeed(**h) for h in habits_data.get("habits", [])],
            knowledge=knowledge_data.get("topics", {}),
            memories=[MemorySeed(**m) for m in memories_data.get("memories", [])],
        )
