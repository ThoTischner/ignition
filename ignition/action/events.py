"""Action event models — the output of the consciousness cycle."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    SPEAK = "speak"       # Produce visible output
    THINK = "think"       # Internal thought (visible in monologue, not as response)
    WAIT = "wait"         # Consciously choose to wait
    SLEEP = "sleep"       # Enter sleep/dream mode
    SELF_MODIFY = "self_modify"  # Self-modification request


class ActionEvent(BaseModel):
    """A decided action from the consciousness cycle."""

    action_type: ActionType
    content: str
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = ""
