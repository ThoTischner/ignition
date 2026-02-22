"""Self-Modification Engine — central coordinator for all tiers."""

from __future__ import annotations

import json
import re
from collections import deque
from typing import TYPE_CHECKING, Any

import structlog

from ignition.autonomy.audit import AuditLog
from ignition.autonomy.guardrails import validate_code, validate_param, validate_soul
from ignition.autonomy.models import (
    CodeModification,
    HookPoint,
    ModificationRequest,
    ModificationResult,
    ModificationStatus,
    ModificationTier,
    ParamModification,
    SoulModification,
    SoulModificationType,
)
from ignition.autonomy.tier1_params import apply_param

if TYPE_CHECKING:
    from ignition.cognition.router import ModelRouter
    from ignition.core.loop import ConsciousnessLoop

log = structlog.get_logger()


class SelfModificationEngine:
    """Central coordinator for the 3-tier self-modification system."""

    def __init__(
        self,
        router: ModelRouter,
        loop: ConsciousnessLoop,
    ) -> None:
        self._router = router
        self._loop = loop
        self._audit = AuditLog()
        self._history: deque[dict[str, Any]] = deque(maxlen=50)
        self._session_memories_added: int = 0

        # Tier 3 plugin manager (lazy init)
        self._plugin_manager: Any | None = None

    @property
    def plugin_manager(self) -> Any:
        """Lazy-init plugin manager to avoid circular imports."""
        if self._plugin_manager is None:
            from ignition.autonomy.tier3_plugins import PluginManager
            self._plugin_manager = PluginManager(self._router, self._audit)
        return self._plugin_manager

    # ------------------------------------------------------------------
    # Parsing proposed_action strings
    # ------------------------------------------------------------------

    def parse_proposed_action(self, proposed_action: str) -> ModificationRequest | None:
        """Parse a proposed_action string into a ModificationRequest.

        Formats:
          modify_param: <name> = <value> [| reason]
          modify_soul: <type> <json> [| reason]
          modify_code: <hook>
          ```
          <code>
          ```
          [| name: <name>] [| description: <desc>] [| reason: <reason>]
        """
        text = proposed_action.strip()

        # Tier 1: modify_param: <name> = <value>
        m = re.match(
            r"modify_param:\s*(\w+)\s*=\s*([0-9.]+)(?:\s*\|\s*(.+))?",
            text,
            re.IGNORECASE,
        )
        if m:
            return ModificationRequest(
                tier=ModificationTier.PARAM,
                param=ParamModification(
                    param_name=m.group(1),
                    new_value=float(m.group(2)),
                    reason=m.group(3) or "",
                ),
                reason=m.group(3) or "",
            )

        # Tier 2: modify_soul: <type> <json>
        m = re.match(
            r"modify_soul:\s*(\w+)\s+(.+?)(?:\s*\|\s*(.+))?$",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if m:
            try:
                mod_type = SoulModificationType(m.group(1).lower())
                payload = json.loads(m.group(2))
                return ModificationRequest(
                    tier=ModificationTier.SOUL,
                    soul=SoulModification(
                        modification_type=mod_type,
                        payload=payload,
                        reason=m.group(3) or "",
                    ),
                    reason=m.group(3) or "",
                )
            except (ValueError, json.JSONDecodeError) as e:
                log.warning("engine.parse_soul_failed", error=str(e))
                return None

        # Tier 3: modify_code: <hook>\n```\n<code>\n```
        m = re.match(
            r"modify_code:\s*(\w+)\s*\n```(?:\w*)\n(.+?)\n```"
            r"(?:\s*\|\s*name:\s*(.+?))?"
            r"(?:\s*\|\s*description:\s*(.+?))?"
            r"(?:\s*\|\s*reason:\s*(.+?))?$",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if m:
            try:
                hook = HookPoint(m.group(1).lower())
                return ModificationRequest(
                    tier=ModificationTier.CODE,
                    code=CodeModification(
                        hook=hook,
                        code=m.group(2),
                        name=m.group(3) or "unnamed_plugin",
                        description=m.group(4) or "",
                        reason=m.group(5) or "",
                    ),
                    reason=m.group(5) or "",
                )
            except ValueError as e:
                log.warning("engine.parse_code_failed", error=str(e))
                return None

        return None

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    async def process(self, request: ModificationRequest) -> ModificationResult:
        """Validate and apply a modification request."""
        tier_max = self._loop.config.self_modification_tier_max

        if request.tier > tier_max:
            reason = f"Tier {request.tier} exceeds max allowed tier {tier_max}"
            self._audit.log_rejection(request, reason)
            return ModificationResult(
                request_id=request.id,
                success=False,
                message=reason,
                tier=request.tier,
            )

        if request.tier == ModificationTier.PARAM and request.param:
            return self._process_param(request)
        elif request.tier == ModificationTier.SOUL and request.soul:
            return self._process_soul(request)
        elif request.tier == ModificationTier.CODE and request.code:
            return await self._process_code(request)

        reason = "Invalid request: missing tier-specific data"
        self._audit.log_rejection(request, reason)
        return ModificationResult(
            request_id=request.id,
            success=False,
            message=reason,
            tier=request.tier,
        )

    def _process_param(self, request: ModificationRequest) -> ModificationResult:
        """Process a Tier 1 parameter modification."""
        assert request.param is not None
        ok, reason = validate_param(request.param)
        if not ok:
            self._audit.log_rejection(request, reason)
            return ModificationResult(
                request_id=request.id,
                success=False,
                message=reason,
                tier=ModificationTier.PARAM,
            )

        result = apply_param(request.param, self._loop)
        result.request_id = request.id
        self._audit.log_application(request, result)
        self._history.append({
            "request": request.model_dump(mode="json"),
            "result": result.model_dump(mode="json"),
        })
        return result

    def _process_soul(self, request: ModificationRequest) -> ModificationResult:
        """Process a Tier 2 soul modification."""
        assert request.soul is not None
        from ignition.autonomy.tier2_soul import apply_soul

        # Gather context for validation
        soul = self._loop.soul
        ok, reason = validate_soul(
            request.soul,
            current_values_count=len(soul.identity.core_values) if soul else 0,
            current_associations_count=self._loop.emotional_associations.count,
            current_knowledge_topics=len(self._loop.semantic_memory.topics),
            current_topic_facts=(
                len(self._loop.semantic_memory.get_topic(request.soul.payload.get("topic", "")))
                if request.soul.payload.get("topic")
                else 0
            ),
            session_memories_added=self._session_memories_added,
            seed_personality=(
                {
                    "big_five": soul.personality.big_five,
                    "communication_style": soul.personality.communication_style,
                    "temperament": soul.personality.temperament,
                }
                if soul
                else None
            ),
            seed_baseline=(
                {
                    "valence": soul.emotions.baseline.valence,
                    "arousal": soul.emotions.baseline.arousal,
                    "dominance": soul.emotions.baseline.dominance,
                }
                if soul
                else None
            ),
        )
        if not ok:
            self._audit.log_rejection(request, reason)
            return ModificationResult(
                request_id=request.id,
                success=False,
                message=reason,
                tier=ModificationTier.SOUL,
            )

        result = apply_soul(request.soul, self._loop)
        result.request_id = request.id

        if (
            result.success
            and request.soul.modification_type == SoulModificationType.ADD_MEMORY
        ):
            self._session_memories_added += 1

        self._audit.log_application(request, result)
        self._history.append({
            "request": request.model_dump(mode="json"),
            "result": result.model_dump(mode="json"),
        })
        return result

    async def _process_code(self, request: ModificationRequest) -> ModificationResult:
        """Process a Tier 3 code modification."""
        assert request.code is not None

        active_count = self.plugin_manager.active_plugin_count
        ok, reason = validate_code(request.code, active_plugin_count=active_count)
        if not ok:
            self._audit.log_rejection(request, reason)
            return ModificationResult(
                request_id=request.id,
                success=False,
                message=reason,
                tier=ModificationTier.CODE,
            )

        result = await self.plugin_manager.review_and_register(request.code)
        result.request_id = request.id

        self._audit.log_application(request, result)
        self._history.append({
            "request": request.model_dump(mode="json"),
            "result": result.model_dump(mode="json"),
        })
        return result

    # ------------------------------------------------------------------
    # Hook execution (delegates to PluginManager)
    # ------------------------------------------------------------------

    async def execute_hook(self, hook: HookPoint, ctx: dict) -> dict:
        """Execute all active plugins for a hook point."""
        if self._plugin_manager is None:
            return ctx
        return await self.plugin_manager.execute_hook(hook, ctx)

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def to_state(self) -> dict[str, Any]:
        """Serialize engine state for persistence."""
        state: dict[str, Any] = {
            "history": list(self._history),
            "session_memories_added": self._session_memories_added,
        }
        if self._plugin_manager is not None:
            state["plugins"] = self.plugin_manager.to_state()
        return state

    def from_state(self, state: dict[str, Any]) -> None:
        """Restore engine state from persistence."""
        if "history" in state:
            self._history = deque(state["history"], maxlen=50)
        if "session_memories_added" in state:
            self._session_memories_added = state["session_memories_added"]
        if "plugins" in state:
            self.plugin_manager.from_state(state["plugins"])

        # Re-apply Tier 1 param overrides from history
        for entry in self._history:
            req_data = entry.get("request", {})
            res_data = entry.get("result", {})
            if req_data.get("tier") == ModificationTier.PARAM and res_data.get("success"):
                param_data = req_data.get("param")
                if param_data:
                    mod = ParamModification(**param_data)
                    apply_param(mod, self._loop)
                    log.debug("engine.restored_param", param=mod.param_name, value=mod.new_value)
