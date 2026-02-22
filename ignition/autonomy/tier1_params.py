"""Tier 1 — Parameter tuning applier."""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from ignition.autonomy.models import ModificationResult, ModificationTier, ParamModification

if TYPE_CHECKING:
    from ignition.core.loop import ConsciousnessLoop

log = structlog.get_logger()


def apply_param(mod: ParamModification, loop: ConsciousnessLoop) -> ModificationResult:
    """Apply a parameter modification to the loop. Returns result with rollback data."""
    name = mod.param_name
    old_value: float | None = None

    try:
        if name == "emotional_decay_rate":
            old_value = loop._emotional_decay_rate
            loop._emotional_decay_rate = mod.new_value

        elif name == "idle_think_interval":
            old_value = float(loop.config.idle_think_interval)
            loop.config.idle_think_interval = int(mod.new_value)

        elif name == "attention_threshold":
            old_value = loop.attention_filter.threshold
            loop.attention_filter.threshold = mod.new_value

        elif name == "tick_min":
            old_value = loop.config.tick_min
            loop.config.tick_min = mod.new_value

        elif name == "tick_max":
            old_value = loop.config.tick_max
            loop.config.tick_max = mod.new_value

        elif name == "deep_call_limit_per_day":
            old_value = float(loop._deep_call_limit)
            loop._deep_call_limit = int(mod.new_value)

        elif name.startswith("need_decay_"):
            need_name = name[len("need_decay_"):]
            if need_name in loop.need_state.needs:
                old_value = loop.need_state.needs[need_name].decay_rate
                loop.need_state.needs[need_name].decay_rate = mod.new_value
            else:
                return ModificationResult(
                    request_id="",
                    success=False,
                    message=f"Unknown need: {need_name}",
                    tier=ModificationTier.PARAM,
                )
        else:
            return ModificationResult(
                request_id="",
                success=False,
                message=f"Unmapped parameter: {name}",
                tier=ModificationTier.PARAM,
            )

        log.info(
            "tier1.param_applied",
            param=name,
            old_value=old_value,
            new_value=mod.new_value,
            reason=mod.reason,
        )

        return ModificationResult(
            request_id="",
            success=True,
            message=f"{name}: {old_value} -> {mod.new_value}",
            tier=ModificationTier.PARAM,
            rollback_data={"param_name": name, "old_value": old_value},
        )

    except Exception as e:
        log.error("tier1.apply_failed", param=name, error=str(e))
        return ModificationResult(
            request_id="",
            success=False,
            message=f"Failed to apply {name}: {e}",
            tier=ModificationTier.PARAM,
        )
