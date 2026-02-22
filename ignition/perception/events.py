"""Sensory event models — the fundamental unit of perception."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field


class SenseModality(str, Enum):
    TEXT = "text"
    SYSTEM = "system"
    INTERNAL = "internal"
    TIMER = "timer"


class EmotionalTag(BaseModel):
    """Rapid emotional pre-evaluation attached to sensory events."""

    valence: float = 0.0       # -1 (threatening) to +1 (pleasant)
    arousal: float = 0.3       # 0 (boring) to 1 (exciting)
    dominance: float = 0.5     # 0 (helpless) to 1 (in control)
    label: str = "neutral"     # e.g. "curiosity", "joy", "threat"


class SensoryEvent(BaseModel):
    """A single unit of sensory input flowing into the consciousness loop."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    source: str                          # "user", "system", "timer", "internal"
    modality: SenseModality
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    emotional_tag: EmotionalTag | None = None
    salience: float | None = None        # Set by attention filter (0-1)
    metadata: dict = Field(default_factory=dict)
