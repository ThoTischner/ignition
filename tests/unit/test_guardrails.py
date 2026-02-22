"""Tests for self-modification guardrails — bounds, drift limits, AST analysis."""

import pytest

from ignition.autonomy.guardrails import (
    analyze_code_safety,
    validate_code,
    validate_param,
    validate_soul,
)
from ignition.autonomy.models import (
    CodeModification,
    HookPoint,
    ParamModification,
    SoulModification,
    SoulModificationType,
)


# -- Tier 1: Parameter validation --


class TestValidateParam:
    def test_valid_param(self):
        mod = ParamModification(param_name="emotional_decay_rate", new_value=0.05)
        ok, reason = validate_param(mod)
        assert ok
        assert reason == "ok"

    def test_param_at_min_bound(self):
        mod = ParamModification(param_name="emotional_decay_rate", new_value=0.005)
        ok, _ = validate_param(mod)
        assert ok

    def test_param_at_max_bound(self):
        mod = ParamModification(param_name="emotional_decay_rate", new_value=0.15)
        ok, _ = validate_param(mod)
        assert ok

    def test_param_below_min(self):
        mod = ParamModification(param_name="emotional_decay_rate", new_value=0.001)
        ok, reason = validate_param(mod)
        assert not ok
        assert "out of bounds" in reason

    def test_param_above_max(self):
        mod = ParamModification(param_name="tick_min", new_value=5.0)
        ok, reason = validate_param(mod)
        assert not ok
        assert "out of bounds" in reason

    def test_unknown_param(self):
        mod = ParamModification(param_name="nonexistent", new_value=1.0)
        ok, reason = validate_param(mod)
        assert not ok
        assert "Unknown parameter" in reason

    def test_need_decay_valid(self):
        mod = ParamModification(param_name="need_decay_social", new_value=0.02)
        ok, _ = validate_param(mod)
        assert ok

    def test_need_decay_unknown_need(self):
        mod = ParamModification(param_name="need_decay_nonexistent", new_value=0.02)
        ok, reason = validate_param(mod)
        assert not ok
        assert "Unknown parameter" in reason

    def test_all_params_have_valid_defaults(self):
        from ignition.autonomy.guardrails import PARAM_BOUNDS
        for name, bounds in PARAM_BOUNDS.items():
            assert bounds.min_value <= bounds.default <= bounds.max_value, (
                f"{name} default {bounds.default} not in [{bounds.min_value}, {bounds.max_value}]"
            )


# -- Tier 2: Soul validation --


class TestValidateSoul:
    def test_add_value_ok(self):
        mod = SoulModification(
            modification_type=SoulModificationType.ADD_VALUE,
            payload={"name": "courage", "description": "Being brave", "weight": 0.7},
        )
        ok, _ = validate_soul(mod, current_values_count=3)
        assert ok

    def test_add_value_max_reached(self):
        mod = SoulModification(
            modification_type=SoulModificationType.ADD_VALUE,
            payload={"name": "courage", "description": "x", "weight": 0.5},
        )
        ok, reason = validate_soul(mod, current_values_count=10)
        assert not ok
        assert "Max 10" in reason

    def test_add_value_bad_weight(self):
        mod = SoulModification(
            modification_type=SoulModificationType.ADD_VALUE,
            payload={"name": "x", "description": "x", "weight": 0.05},
        )
        ok, reason = validate_soul(mod)
        assert not ok
        assert "weight" in reason.lower()

    def test_modify_personality_within_drift(self):
        mod = SoulModification(
            modification_type=SoulModificationType.MODIFY_PERSONALITY,
            payload={"group": "big_five", "trait": "openness", "value": 0.8},
        )
        seed = {"big_five": {"openness": 0.9}, "communication_style": {}, "temperament": {}}
        ok, _ = validate_soul(mod, seed_personality=seed)
        assert ok

    def test_modify_personality_exceeds_drift(self):
        mod = SoulModification(
            modification_type=SoulModificationType.MODIFY_PERSONALITY,
            payload={"group": "big_five", "trait": "openness", "value": 0.5},
        )
        seed = {"big_five": {"openness": 0.9}, "communication_style": {}, "temperament": {}}
        ok, reason = validate_soul(mod, seed_personality=seed)
        assert not ok
        assert "drift" in reason.lower()

    def test_modify_baseline_within_drift(self):
        mod = SoulModification(
            modification_type=SoulModificationType.MODIFY_BASELINE,
            payload={"component": "valence", "value": 0.25},
        )
        ok, _ = validate_soul(mod, seed_baseline={"valence": 0.2, "arousal": 0.3, "dominance": 0.7})
        assert ok

    def test_modify_baseline_exceeds_drift(self):
        mod = SoulModification(
            modification_type=SoulModificationType.MODIFY_BASELINE,
            payload={"component": "arousal", "value": 0.6},
        )
        ok, reason = validate_soul(mod, seed_baseline={"valence": 0.2, "arousal": 0.3, "dominance": 0.7})
        assert not ok
        assert "drift" in reason.lower()

    def test_add_memory_cap(self):
        mod = SoulModification(
            modification_type=SoulModificationType.ADD_MEMORY,
            payload={"content": "something", "importance": 0.9},
        )
        ok, reason = validate_soul(mod)
        assert not ok
        assert "importance" in reason.lower()

    def test_add_memory_session_limit(self):
        mod = SoulModification(
            modification_type=SoulModificationType.ADD_MEMORY,
            payload={"content": "something", "importance": 0.5},
        )
        ok, reason = validate_soul(mod, session_memories_added=5)
        assert not ok
        assert "Max 5" in reason


# -- Tier 3: Code safety --


class TestCodeSafety:
    def test_valid_plugin(self):
        code = '''
def plugin(ctx: dict) -> dict:
    ctx["confidence"] = min(1.0, ctx.get("confidence", 0.5) + 0.1)
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert safe, f"Expected safe, got errors: {errors}"

    def test_banned_import_os(self):
        code = '''
import os
def plugin(ctx):
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("os" in e for e in errors)

    def test_banned_import_subprocess(self):
        code = '''
from subprocess import run
def plugin(ctx):
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("subprocess" in e for e in errors)

    def test_banned_function_exec(self):
        code = '''
def plugin(ctx):
    exec("print('hello')")
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("exec" in e for e in errors)

    def test_banned_function_open(self):
        code = '''
def plugin(ctx):
    open("/etc/passwd")
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("open" in e for e in errors)

    def test_no_plugin_function(self):
        code = '''
def helper(x):
    return x + 1
'''
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("plugin" in e.lower() for e in errors)

    def test_class_not_allowed(self):
        code = '''
class Foo:
    pass
def plugin(ctx):
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("class" in e.lower() for e in errors)

    def test_async_not_allowed(self):
        code = '''
async def plugin(ctx):
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("async" in e.lower() for e in errors)

    def test_allowed_imports(self):
        code = '''
import math
import random
def plugin(ctx):
    ctx["value"] = math.sqrt(random.random())
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert safe, f"Expected safe, got errors: {errors}"

    def test_syntax_error(self):
        code = "def plugin(ctx) return ctx"
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("syntax" in e.lower() for e in errors)

    def test_wrong_arg_count(self):
        code = '''
def plugin(ctx, extra):
    return ctx
'''
        safe, errors = analyze_code_safety(code)
        assert not safe
        assert any("1 argument" in e for e in errors)


class TestValidateCode:
    def test_valid(self):
        mod = CodeModification(
            hook=HookPoint.POST_THINK,
            code='def plugin(ctx):\n    return ctx\n',
            name="test_plugin",
        )
        ok, _ = validate_code(mod, active_plugin_count=0)
        assert ok

    def test_max_plugins_reached(self):
        mod = CodeModification(
            hook=HookPoint.POST_THINK,
            code='def plugin(ctx):\n    return ctx\n',
            name="test_plugin",
        )
        ok, reason = validate_code(mod, active_plugin_count=5)
        assert not ok
        assert "Max 5" in reason

    def test_empty_code(self):
        mod = CodeModification(
            hook=HookPoint.POST_THINK,
            code="   ",
            name="test_plugin",
        )
        ok, reason = validate_code(mod)
        assert not ok
        assert "Empty" in reason

    def test_no_name(self):
        mod = CodeModification(
            hook=HookPoint.POST_THINK,
            code='def plugin(ctx):\n    return ctx\n',
            name="   ",
        )
        ok, reason = validate_code(mod)
        assert not ok
        assert "name" in reason.lower()
