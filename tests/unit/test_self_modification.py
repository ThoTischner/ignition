"""Tests for the self-modification engine — parsing, validation, integration."""

import pytest

from ignition.autonomy.engine import SelfModificationEngine
from ignition.autonomy.models import (
    HookPoint,
    ModificationTier,
    SoulModificationType,
)


class TestParseProposedAction:
    """Test parsing of proposed_action strings into ModificationRequests."""

    def _make_engine(self):
        """Create engine with mock dependencies (only need parsing)."""
        # Parsing is stateless — doesn't need real router/loop
        engine = object.__new__(SelfModificationEngine)
        return engine

    def test_parse_param_simple(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action("modify_param: emotional_decay_rate = 0.05")
        assert req is not None
        assert req.tier == ModificationTier.PARAM
        assert req.param.param_name == "emotional_decay_rate"
        assert req.param.new_value == 0.05

    def test_parse_param_with_reason(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action(
            "modify_param: tick_min = 1.5 | want faster ticks"
        )
        assert req is not None
        assert req.tier == ModificationTier.PARAM
        assert req.param.param_name == "tick_min"
        assert req.param.new_value == 1.5
        assert "faster" in req.reason

    def test_parse_soul_add_value(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action(
            'modify_soul: add_value {"name": "courage", "description": "Being brave", "weight": 0.7}'
        )
        assert req is not None
        assert req.tier == ModificationTier.SOUL
        assert req.soul.modification_type == SoulModificationType.ADD_VALUE
        assert req.soul.payload["name"] == "courage"

    def test_parse_soul_modify_personality(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action(
            'modify_soul: modify_personality {"group": "big_five", "trait": "openness", "value": 0.85}'
        )
        assert req is not None
        assert req.tier == ModificationTier.SOUL
        assert req.soul.modification_type == SoulModificationType.MODIFY_PERSONALITY

    def test_parse_code(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action(
            'modify_code: post_think\n```\ndef plugin(ctx):\n    return ctx\n```'
        )
        assert req is not None
        assert req.tier == ModificationTier.CODE
        assert req.code.hook == HookPoint.POST_THINK
        assert "def plugin" in req.code.code

    def test_parse_code_with_metadata(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action(
            'modify_code: on_idle\n```\ndef plugin(ctx):\n    return ctx\n```'
            '| name: my_plugin| description: does stuff| reason: testing'
        )
        assert req is not None
        assert req.code.name == "my_plugin"

    def test_parse_invalid(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action("speak: hello world")
        assert req is None

    def test_parse_empty(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action("")
        assert req is None

    def test_parse_soul_bad_json(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action("modify_soul: add_value {bad json}")
        assert req is None

    def test_parse_code_bad_hook(self):
        engine = self._make_engine()
        req = engine.parse_proposed_action(
            'modify_code: nonexistent_hook\n```\ndef plugin(ctx):\n    return ctx\n```'
        )
        assert req is None
