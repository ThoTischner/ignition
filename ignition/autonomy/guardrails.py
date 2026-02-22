"""Guardrails — central validation for all self-modification tiers."""

from __future__ import annotations

import ast
from typing import Any

import structlog

from ignition.autonomy.models import (
    CodeModification,
    HookPoint,
    ModificationTier,
    ParamBounds,
    ParamModification,
    SoulModification,
    SoulModificationType,
)

log = structlog.get_logger()

# -- Tier 1: Parameter Bounds --

PARAM_BOUNDS: dict[str, ParamBounds] = {
    "emotional_decay_rate": ParamBounds(min_value=0.005, max_value=0.15, default=0.03),
    "idle_think_interval": ParamBounds(min_value=3, max_value=30, default=8),
    "attention_threshold": ParamBounds(min_value=0.1, max_value=0.7, default=0.3),
    "tick_min": ParamBounds(min_value=0.5, max_value=3.0, default=1.0),
    "tick_max": ParamBounds(min_value=2.0, max_value=10.0, default=5.0),
    "deep_call_limit_per_day": ParamBounds(min_value=5, max_value=50, default=20),
}

# Need decay rates — added dynamically via need_decay_<name>
_NEED_DECAY_BOUNDS = ParamBounds(min_value=0.001, max_value=0.05, default=0.01)
_KNOWN_NEEDS = {"stability", "understanding", "social", "recognition", "purpose"}


def _get_param_bounds(param_name: str) -> ParamBounds | None:
    """Look up bounds for a parameter, including dynamic need_decay_* params."""
    if param_name in PARAM_BOUNDS:
        return PARAM_BOUNDS[param_name]
    if param_name.startswith("need_decay_"):
        need_name = param_name[len("need_decay_"):]
        if need_name in _KNOWN_NEEDS:
            return _NEED_DECAY_BOUNDS
    return None


def validate_param(mod: ParamModification) -> tuple[bool, str]:
    """Validate a Tier 1 parameter modification. Returns (ok, reason)."""
    bounds = _get_param_bounds(mod.param_name)
    if bounds is None:
        return False, f"Unknown parameter: {mod.param_name}"
    if not (bounds.min_value <= mod.new_value <= bounds.max_value):
        return False, (
            f"Value {mod.new_value} out of bounds for {mod.param_name} "
            f"[{bounds.min_value}, {bounds.max_value}]"
        )
    return True, "ok"


# -- Tier 2: Soul Guardrails --

_MAX_CORE_VALUES = 10
_VALUE_WEIGHT_MIN = 0.1
_VALUE_WEIGHT_MAX = 1.0
_PERSONALITY_DRIFT_MAX = 0.2
_MAX_EMOTIONAL_ASSOCIATIONS = 50
_MAX_KNOWLEDGE_TOPICS = 20
_MAX_FACTS_PER_TOPIC = 10
_MAX_SESSION_MEMORIES = 5
_MEMORY_IMPORTANCE_CAP = 0.7
_BASELINE_DRIFT_MAX = 0.15


def validate_soul(
    mod: SoulModification,
    *,
    current_values_count: int = 0,
    current_associations_count: int = 0,
    current_knowledge_topics: int = 0,
    current_topic_facts: int = 0,
    session_memories_added: int = 0,
    seed_personality: dict[str, dict[str, float]] | None = None,
    seed_baseline: dict[str, float] | None = None,
) -> tuple[bool, str]:
    """Validate a Tier 2 soul modification. Returns (ok, reason)."""
    mt = mod.modification_type
    p = mod.payload

    if mt == SoulModificationType.ADD_VALUE:
        if current_values_count >= _MAX_CORE_VALUES:
            return False, f"Max {_MAX_CORE_VALUES} core values reached"
        weight = p.get("weight", 0.5)
        if not (_VALUE_WEIGHT_MIN <= weight <= _VALUE_WEIGHT_MAX):
            return False, f"Value weight {weight} out of range [{_VALUE_WEIGHT_MIN}, {_VALUE_WEIGHT_MAX}]"
        if not p.get("name"):
            return False, "Value must have a name"

    elif mt == SoulModificationType.MODIFY_PERSONALITY:
        group = p.get("group")  # "big_five", "communication_style", "temperament"
        trait = p.get("trait")
        new_val = p.get("value")
        if not all([group, trait, new_val is not None]):
            return False, "Need group, trait, and value"
        if seed_personality:
            seed_val = seed_personality.get(group, {}).get(trait)
            if seed_val is not None:
                if abs(new_val - seed_val) > _PERSONALITY_DRIFT_MAX:
                    return False, (
                        f"Personality drift {abs(new_val - seed_val):.2f} exceeds "
                        f"max {_PERSONALITY_DRIFT_MAX} for {group}.{trait} "
                        f"(seed={seed_val}, requested={new_val})"
                    )
        if not (0.0 <= new_val <= 1.0):
            return False, f"Personality value {new_val} must be in [0.0, 1.0]"

    elif mt == SoulModificationType.ADD_ASSOCIATION:
        if current_associations_count >= _MAX_EMOTIONAL_ASSOCIATIONS:
            return False, f"Max {_MAX_EMOTIONAL_ASSOCIATIONS} associations reached"
        if not p.get("stimulus") or not p.get("emotion"):
            return False, "Association needs stimulus and emotion"

    elif mt == SoulModificationType.ADD_KNOWLEDGE:
        topic = p.get("topic", "")
        fact = p.get("fact", "")
        if not topic or not fact:
            return False, "Knowledge needs topic and fact"
        if current_knowledge_topics >= _MAX_KNOWLEDGE_TOPICS and not p.get("existing_topic"):
            return False, f"Max {_MAX_KNOWLEDGE_TOPICS} knowledge topics reached"
        if current_topic_facts >= _MAX_FACTS_PER_TOPIC:
            return False, f"Max {_MAX_FACTS_PER_TOPIC} facts per topic reached"

    elif mt == SoulModificationType.ADD_MEMORY:
        if session_memories_added >= _MAX_SESSION_MEMORIES:
            return False, f"Max {_MAX_SESSION_MEMORIES} self-written memories per session"
        importance = p.get("importance", 0.5)
        if importance > _MEMORY_IMPORTANCE_CAP:
            return False, f"Memory importance {importance} exceeds cap {_MEMORY_IMPORTANCE_CAP}"

    elif mt == SoulModificationType.MODIFY_BASELINE:
        component = p.get("component")  # "valence", "arousal", "dominance"
        new_val = p.get("value")
        if component not in ("valence", "arousal", "dominance"):
            return False, f"Unknown baseline component: {component}"
        if new_val is None:
            return False, "Need a value"
        if seed_baseline:
            seed_val = seed_baseline.get(component, 0.0)
            if abs(new_val - seed_val) > _BASELINE_DRIFT_MAX:
                return False, (
                    f"Baseline drift {abs(new_val - seed_val):.2f} exceeds "
                    f"max {_BASELINE_DRIFT_MAX} for {component} "
                    f"(seed={seed_val}, requested={new_val})"
                )

    return True, "ok"


# -- Tier 3: Code Safety --

_BANNED_MODULES = frozenset({
    "os", "sys", "subprocess", "shutil", "pathlib", "io",
    "socket", "http", "urllib", "requests", "importlib",
    "ctypes", "signal", "threading", "multiprocessing",
    "pickle", "ast", "code", "codeop", "compileall",
    "py_compile", "zipimport", "pkgutil", "inspect",
    "dis", "traceback", "gc", "weakref", "types",
    "builtins", "__builtin__", "runpy",
})

_BANNED_FUNCTIONS = frozenset({
    "exec", "eval", "compile", "globals", "locals",
    "__import__", "open", "input", "getattr", "setattr",
    "delattr", "breakpoint", "exit", "quit",
})

_ALLOWED_MODULES = frozenset({
    "math", "random", "re", "datetime", "collections",
    "itertools", "functools",
})


class _CodeSafetyVisitor(ast.NodeVisitor):
    """AST visitor that checks for banned constructs in plugin code."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top in _BANNED_MODULES:
                self.errors.append(f"Banned import: {alias.name}")
            elif top not in _ALLOWED_MODULES:
                self.errors.append(f"Disallowed import: {alias.name} (not in allowed list)")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            top = node.module.split(".")[0]
            if top in _BANNED_MODULES:
                self.errors.append(f"Banned import from: {node.module}")
            elif top not in _ALLOWED_MODULES:
                self.errors.append(f"Disallowed import from: {node.module}")
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.errors.append(f"Class definitions not allowed: {node.name}")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.errors.append(f"Async functions not allowed: {node.name}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Check for banned function calls
        if isinstance(node.func, ast.Name) and node.func.id in _BANNED_FUNCTIONS:
            self.errors.append(f"Banned function call: {node.func.id}")
        elif isinstance(node.func, ast.Attribute) and node.func.attr in _BANNED_FUNCTIONS:
            self.errors.append(f"Banned method call: .{node.func.attr}")
        self.generic_visit(node)


def analyze_code_safety(code: str) -> tuple[bool, list[str]]:
    """Analyze plugin code via AST for safety violations.

    Returns (safe, list_of_errors).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [f"Syntax error: {e}"]

    visitor = _CodeSafetyVisitor()
    visitor.visit(tree)

    # Check for required plugin function
    has_plugin_func = False
    top_level_funcs = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.FunctionDef):
            top_level_funcs.append(node.name)
            if node.name == "plugin":
                has_plugin_func = True
                # Check signature: must accept exactly one arg (ctx)
                args = node.args
                total_args = len(args.args) + len(args.posonlyargs)
                if total_args != 1:
                    visitor.errors.append(
                        f"plugin() must accept exactly 1 argument (ctx), got {total_args}"
                    )

    if not has_plugin_func:
        visitor.errors.append("Must define a `def plugin(ctx: dict) -> dict` function")

    return len(visitor.errors) == 0, visitor.errors


def validate_code(mod: CodeModification, *, active_plugin_count: int = 0) -> tuple[bool, str]:
    """Validate a Tier 3 code modification. Returns (ok, reason)."""
    if active_plugin_count >= 5:
        return False, "Max 5 active plugins reached"

    if not mod.code.strip():
        return False, "Empty code"

    if not mod.name.strip():
        return False, "Plugin must have a name"

    safe, errors = analyze_code_safety(mod.code)
    if not safe:
        return False, "Code safety violations: " + "; ".join(errors)

    return True, "ok"
