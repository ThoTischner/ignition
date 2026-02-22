"""Self-modification data models — all types for the 3-tier autonomy system."""

from __future__ import annotations

import uuid
from enum import Enum, IntEnum
from typing import Any

from pydantic import BaseModel, Field


class ModificationTier(IntEnum):
    PARAM = 1
    SOUL = 2
    CODE = 3


class ModificationStatus(str, Enum):
    PROPOSED = "proposed"
    VALIDATED = "validated"
    REJECTED = "rejected"
    APPLIED = "applied"
    ROLLED_BACK = "rolled_back"


class HookPoint(str, Enum):
    PRE_THINK = "pre_think"
    POST_THINK = "post_think"
    PRE_DECIDE = "pre_decide"
    POST_FEEL = "post_feel"
    ON_IDLE = "on_idle"


# -- Tier 1: Parameter Tuning --


class ParamBounds(BaseModel):
    min_value: float
    max_value: float
    default: float


class ParamModification(BaseModel):
    param_name: str
    new_value: float
    reason: str = ""


# -- Tier 2: Soul Extension --


class SoulModificationType(str, Enum):
    ADD_VALUE = "add_value"
    MODIFY_PERSONALITY = "modify_personality"
    ADD_ASSOCIATION = "add_association"
    ADD_KNOWLEDGE = "add_knowledge"
    ADD_MEMORY = "add_memory"
    MODIFY_BASELINE = "modify_baseline"


class SoulModification(BaseModel):
    modification_type: SoulModificationType
    payload: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


# -- Tier 3: Code Plugins --


class PluginState(str, Enum):
    PENDING_REVIEW = "pending_review"
    ACTIVE = "active"
    DEACTIVATED = "deactivated"
    REJECTED = "rejected"


class Plugin(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    hook: HookPoint
    code: str
    name: str
    description: str = ""
    state: PluginState = PluginState.PENDING_REVIEW
    execution_count: int = 0
    last_error: str | None = None
    safety_review_passed: bool = False


class CodeModification(BaseModel):
    hook: HookPoint
    code: str
    name: str
    description: str = ""
    reason: str = ""


# -- Unified Request / Result --


class ModificationRequest(BaseModel):
    """Unified modification request — exactly one of param/soul/code must be set."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    tier: ModificationTier
    param: ParamModification | None = None
    soul: SoulModification | None = None
    code: CodeModification | None = None
    reason: str = ""


class ModificationResult(BaseModel):
    request_id: str
    success: bool
    message: str = ""
    tier: ModificationTier
    rollback_data: dict[str, Any] | None = None
