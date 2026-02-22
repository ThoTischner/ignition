"""Tier 3 — Plugin manager with LLM safety review."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import structlog

from ignition.autonomy.audit import AuditLog
from ignition.autonomy.models import (
    CodeModification,
    HookPoint,
    ModificationResult,
    ModificationTier,
    Plugin,
    PluginState,
)
from ignition.autonomy.sandbox import PluginSandbox

if TYPE_CHECKING:
    from ignition.cognition.router import ModelRouter

log = structlog.get_logger()

_SAFETY_REVIEW_PROMPT = """\
You are a code safety reviewer for an AI consciousness system.
A plugin wants to be installed at hook point "{hook}".

Plugin name: {name}
Plugin description: {description}

Code:
```python
{code}
```

Analyze this code carefully:
1. Does the code do what the description says?
2. Are there any infinite loops or excessive computation?
3. Could the code modify data in unexpected ways?
4. Is the logic correct and safe?
5. Does the plugin function accept ctx (dict) and return a dict?

Respond ONLY with JSON (no markdown wrapping):
{{"safe": true/false, "concerns": "brief explanation", "recommendation": "approve/reject"}}
"""


class PluginManager:
    """Manages Tier 3 code plugins — review, register, execute."""

    def __init__(self, router: ModelRouter, audit: AuditLog) -> None:
        self._router = router
        self._audit = audit
        self._sandbox = PluginSandbox()
        self._plugins: dict[str, Plugin] = {}

    @property
    def active_plugin_count(self) -> int:
        return sum(1 for p in self._plugins.values() if p.state == PluginState.ACTIVE)

    async def review_and_register(self, mod: CodeModification) -> ModificationResult:
        """LLM safety review + compile + activate a plugin."""
        plugin = Plugin(
            hook=mod.hook,
            code=mod.code,
            name=mod.name,
            description=mod.description,
        )

        # LLM Safety Review
        review_ok, review_msg = await self._llm_safety_review(plugin)
        if not review_ok:
            plugin.state = PluginState.REJECTED
            self._plugins[plugin.id] = plugin
            return ModificationResult(
                request_id="",
                success=False,
                message=f"Safety review rejected: {review_msg}",
                tier=ModificationTier.CODE,
            )

        plugin.safety_review_passed = True

        # Compile in sandbox
        compile_ok, compile_err = self._sandbox.compile_plugin(plugin)
        if not compile_ok:
            plugin.state = PluginState.REJECTED
            self._plugins[plugin.id] = plugin
            return ModificationResult(
                request_id="",
                success=False,
                message=f"Compilation failed: {compile_err}",
                tier=ModificationTier.CODE,
            )

        plugin.state = PluginState.ACTIVE
        self._plugins[plugin.id] = plugin

        log.info(
            "tier3.plugin_activated",
            plugin_id=plugin.id,
            name=plugin.name,
            hook=plugin.hook.value,
        )

        return ModificationResult(
            request_id="",
            success=True,
            message=f"Plugin '{plugin.name}' activated at {plugin.hook.value}",
            tier=ModificationTier.CODE,
            rollback_data={"plugin_id": plugin.id},
        )

    async def _llm_safety_review(self, plugin: Plugin) -> tuple[bool, str]:
        """Run LLM safety review on plugin code."""
        from ignition.core.config import ModelTier

        prompt = _SAFETY_REVIEW_PROMPT.format(
            hook=plugin.hook.value,
            name=plugin.name,
            description=plugin.description,
            code=plugin.code,
        )

        try:
            response = await self._router.complete(
                prompt=prompt,
                tier=ModelTier.MEDIUM,
                max_tokens=300,
                temperature=0.2,
            )

            text = response.strip()
            # Extract JSON
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                data = json.loads(text[start : end + 1])
                safe = data.get("safe", False)
                concerns = data.get("concerns", "")
                recommendation = data.get("recommendation", "reject")

                if safe and recommendation == "approve":
                    return True, ""
                return False, concerns

            return False, "Could not parse safety review response"

        except Exception as e:
            log.error("tier3.safety_review_failed", error=str(e))
            return False, f"Safety review error: {e}"

    def deactivate(self, plugin_id: str) -> bool:
        """Deactivate a plugin."""
        plugin = self._plugins.get(plugin_id)
        if plugin and plugin.state == PluginState.ACTIVE:
            plugin.state = PluginState.DEACTIVATED
            self._sandbox.remove_plugin(plugin_id)
            log.info("tier3.plugin_deactivated", plugin_id=plugin_id, name=plugin.name)
            return True
        return False

    async def execute_hook(self, hook: HookPoint, ctx: dict) -> dict:
        """Execute all active plugins for a hook point, chained."""
        active = [
            p for p in self._plugins.values()
            if p.state == PluginState.ACTIVE and p.hook == hook
        ]

        if not active:
            return ctx

        current_ctx = ctx
        for plugin in active:
            result, error = self._sandbox.execute(plugin, current_ctx)
            plugin.execution_count += 1

            if error:
                plugin.last_error = error
                log.warning(
                    "tier3.plugin_error",
                    plugin=plugin.name,
                    hook=hook.value,
                    error=error,
                )
                # Don't chain errored output — keep previous ctx
                continue

            current_ctx = result

        return current_ctx

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def to_state(self) -> list[dict[str, Any]]:
        """Serialize all plugins for persistence."""
        return [p.model_dump(mode="json") for p in self._plugins.values()]

    def from_state(self, state: list[dict[str, Any]]) -> None:
        """Restore plugins from persistence."""
        for p_data in state:
            plugin = Plugin(**p_data)
            self._plugins[plugin.id] = plugin
            # Re-compile active plugins
            if plugin.state == PluginState.ACTIVE:
                ok, err = self._sandbox.compile_plugin(plugin)
                if not ok:
                    plugin.state = PluginState.DEACTIVATED
                    plugin.last_error = f"Re-compilation failed: {err}"
                    log.warning(
                        "tier3.recompile_failed",
                        plugin=plugin.name,
                        error=err,
                    )
