"""Plugin sandbox — safe execution environment for Tier 3 code plugins."""

from __future__ import annotations

import copy
import math
import random
import re
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import structlog

from ignition.autonomy.models import HookPoint, Plugin

if TYPE_CHECKING:
    from ignition.core.loop import ConsciousnessLoop

log = structlog.get_logger()

_PLUGIN_TIMEOUT_MS = 100

# Restricted builtins — only safe functions
_SAFE_BUILTINS = {
    "True": True,
    "False": False,
    "None": None,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "print": lambda *a, **kw: None,  # swallow prints
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
}

# Allowed module objects for restricted namespace
_ALLOWED_MODULE_MAP = {
    "math": math,
    "random": random,
    "re": re,
    "datetime": datetime,
    "timedelta": timedelta,
    "OrderedDict": OrderedDict,
}


class PluginSandbox:
    """Compiles and executes plugins in a restricted namespace."""

    def __init__(self) -> None:
        self._compiled: dict[str, Any] = {}  # plugin_id -> compiled function

    def compile_plugin(self, plugin: Plugin) -> tuple[bool, str]:
        """Compile plugin code into a callable in a restricted namespace.

        Returns (success, error_message).
        """
        restricted_globals = {
            "__builtins__": _SAFE_BUILTINS,
            "math": math,
            "random": random,
            "re": re,
            "datetime": datetime,
            "timedelta": timedelta,
            "collections": __import__("collections"),
            "itertools": __import__("itertools"),
            "functools": __import__("functools"),
        }

        try:
            code_obj = compile(plugin.code, f"<plugin:{plugin.name}>", "exec")
            namespace: dict[str, Any] = {}
            exec(code_obj, restricted_globals, namespace)  # noqa: S102

            if "plugin" not in namespace or not callable(namespace["plugin"]):
                return False, "No callable `plugin` function found after compilation"

            self._compiled[plugin.id] = namespace["plugin"]
            return True, ""

        except Exception as e:
            return False, f"Compilation failed: {e}"

    def execute(self, plugin: Plugin, ctx: dict) -> tuple[dict, str]:
        """Execute a compiled plugin with a deep-copied context.

        Returns (result_dict, error_message). Enforces timeout.
        """
        func = self._compiled.get(plugin.id)
        if func is None:
            return ctx, f"Plugin {plugin.id} not compiled"

        ctx_copy = copy.deepcopy(ctx)

        start = time.monotonic()
        try:
            result = func(ctx_copy)
            elapsed_ms = (time.monotonic() - start) * 1000

            if elapsed_ms > _PLUGIN_TIMEOUT_MS:
                log.warning(
                    "sandbox.timeout",
                    plugin=plugin.name,
                    elapsed_ms=round(elapsed_ms, 1),
                )
                return ctx, f"Plugin exceeded {_PLUGIN_TIMEOUT_MS}ms timeout"

            if not isinstance(result, dict):
                return ctx, "Plugin must return a dict"

            return result, ""

        except Exception as e:
            return ctx, f"Runtime error: {e}"

    def remove_plugin(self, plugin_id: str) -> None:
        """Remove a compiled plugin."""
        self._compiled.pop(plugin_id, None)


# ------------------------------------------------------------------
# Hook Context Builder — each hook gets only the data it needs
# ------------------------------------------------------------------


def build_hook_context(hook: HookPoint, loop: ConsciousnessLoop, **extra: Any) -> dict:
    """Build a read-only context dict for a specific hook point."""
    ctx: dict[str, Any] = {"hook": hook.value}

    if hook == HookPoint.PRE_THINK:
        ctx["focus_content"] = extra.get("focus_content", "")
        ctx["focus_source"] = extra.get("focus_source", "")
        ctx["working_memory"] = loop.working_memory.context_string()
        ctx["last_thought_context"] = loop._last_thought_context

    elif hook == HookPoint.POST_THINK:
        thought = extra.get("thought")
        if thought:
            ctx["stream_of_consciousness"] = thought.stream_of_consciousness
            ctx["conclusion"] = thought.conclusion
            ctx["proposed_action"] = thought.proposed_action
            ctx["confidence"] = thought.confidence
            ctx["follow_up_questions"] = list(thought.follow_up_questions)

    elif hook == HookPoint.PRE_DECIDE:
        thought = extra.get("thought")
        if thought:
            ctx["proposed_action"] = thought.proposed_action
            ctx["confidence"] = thought.confidence
            ctx["conclusion"] = thought.conclusion
        ctx["focus_source"] = extra.get("focus_source", "")

    elif hook == HookPoint.POST_FEEL:
        ctx["events"] = [
            {"content": e.content, "source": e.source}
            for e in extra.get("events", [])
        ]
        ctx["emotional_state"] = {
            "valence": loop.emotional_state.valence,
            "arousal": loop.emotional_state.arousal,
            "dominance": loop.emotional_state.dominance,
        }

    elif hook == HookPoint.ON_IDLE:
        ctx["idle_ticks"] = loop._idle_ticks
        ctx["follow_up_count"] = len(loop._follow_up_questions)
        ctx["last_thought_context"] = loop._last_thought_context

    return ctx


# ------------------------------------------------------------------
# Hook Result Applier — only specific fields are writable per hook
# ------------------------------------------------------------------


def apply_hook_result(
    hook: HookPoint,
    result: dict,
    loop: ConsciousnessLoop,
    thought: Any = None,
) -> None:
    """Apply plugin output back to the loop — only whitelisted fields."""
    if hook == HookPoint.POST_FEEL:
        if "emotional_state" in result and isinstance(result["emotional_state"], dict):
            es = result["emotional_state"]
            from ignition.emotion.state import EmotionalState
            # Max +/-0.1 per plugin execution
            new_v = max(
                loop.emotional_state.valence - 0.1,
                min(loop.emotional_state.valence + 0.1, es.get("valence", loop.emotional_state.valence)),
            )
            new_a = max(
                loop.emotional_state.arousal - 0.1,
                min(loop.emotional_state.arousal + 0.1, es.get("arousal", loop.emotional_state.arousal)),
            )
            new_d = max(
                loop.emotional_state.dominance - 0.1,
                min(loop.emotional_state.dominance + 0.1, es.get("dominance", loop.emotional_state.dominance)),
            )
            loop.emotional_state = EmotionalState(
                valence=max(-1.0, min(1.0, new_v)),
                arousal=max(0.0, min(1.0, new_a)),
                dominance=max(0.0, min(1.0, new_d)),
            )

    elif hook in (HookPoint.POST_THINK, HookPoint.PRE_DECIDE):
        if thought is not None:
            if "proposed_action" in result:
                thought.proposed_action = result["proposed_action"]
            if "confidence" in result:
                thought.confidence = max(0.0, min(1.0, float(result["confidence"])))
            if "follow_up_questions" in result:
                fqs = result["follow_up_questions"]
                if isinstance(fqs, list):
                    thought.follow_up_questions = fqs[:5]

    elif hook == HookPoint.ON_IDLE:
        if "custom_stimulus" in result:
            stim = str(result["custom_stimulus"])[:500]
            loop.working_memory.add(
                "plugin_stimulus",
                stim,
                relevance=0.6,
            )
