"""Tests for plugin sandbox — compile, execute, timeout, banned imports."""

from ignition.autonomy.models import HookPoint, Plugin, PluginState
from ignition.autonomy.sandbox import PluginSandbox


class TestPluginSandbox:
    def setup_method(self):
        self.sandbox = PluginSandbox()

    def _make_plugin(self, code: str, name: str = "test") -> Plugin:
        return Plugin(
            hook=HookPoint.POST_THINK,
            code=code,
            name=name,
        )

    def test_compile_valid_plugin(self):
        plugin = self._make_plugin(
            'def plugin(ctx):\n    ctx["modified"] = True\n    return ctx'
        )
        ok, err = self.sandbox.compile_plugin(plugin)
        assert ok, f"Compilation failed: {err}"

    def test_compile_missing_plugin_func(self):
        plugin = self._make_plugin(
            'def helper(x):\n    return x'
        )
        ok, err = self.sandbox.compile_plugin(plugin)
        assert not ok
        assert "plugin" in err.lower()

    def test_execute_simple(self):
        plugin = self._make_plugin(
            'def plugin(ctx):\n    ctx["value"] = 42\n    return ctx'
        )
        ok, _ = self.sandbox.compile_plugin(plugin)
        assert ok

        result, error = self.sandbox.execute(plugin, {"existing": "data"})
        assert error == ""
        assert result["value"] == 42
        assert result["existing"] == "data"

    def test_execute_deep_copy_isolation(self):
        """Plugin should get a copy — original ctx not modified."""
        plugin = self._make_plugin(
            'def plugin(ctx):\n    ctx["injected"] = True\n    return ctx'
        )
        self.sandbox.compile_plugin(plugin)

        original_ctx = {"key": "value"}
        result, _ = self.sandbox.execute(plugin, original_ctx)
        assert result["injected"] is True
        assert "injected" not in original_ctx

    def test_execute_non_dict_return(self):
        plugin = self._make_plugin(
            'def plugin(ctx):\n    return "not a dict"'
        )
        self.sandbox.compile_plugin(plugin)

        result, error = self.sandbox.execute(plugin, {})
        assert "must return a dict" in error
        assert result == {}

    def test_execute_runtime_error(self):
        plugin = self._make_plugin(
            'def plugin(ctx):\n    return 1 / 0'
        )
        self.sandbox.compile_plugin(plugin)

        result, error = self.sandbox.execute(plugin, {})
        assert "Runtime error" in error

    def test_execute_not_compiled(self):
        plugin = self._make_plugin('def plugin(ctx):\n    return ctx')
        # Don't compile
        result, error = self.sandbox.execute(plugin, {})
        assert "not compiled" in error

    def test_remove_plugin(self):
        plugin = self._make_plugin(
            'def plugin(ctx):\n    return ctx'
        )
        self.sandbox.compile_plugin(plugin)
        self.sandbox.remove_plugin(plugin.id)

        result, error = self.sandbox.execute(plugin, {})
        assert "not compiled" in error

    def test_restricted_builtins_no_open(self):
        """open() should not be available in sandbox."""
        plugin = self._make_plugin(
            'def plugin(ctx):\n    f = open("/etc/passwd")\n    return ctx'
        )
        self.sandbox.compile_plugin(plugin)
        result, error = self.sandbox.execute(plugin, {})
        assert error != ""  # Should fail at runtime

    def test_allowed_math_import(self):
        """math should be available in sandbox."""
        plugin = self._make_plugin(
            'def plugin(ctx):\n    ctx["sqrt2"] = math.sqrt(2)\n    return ctx'
        )
        ok, _ = self.sandbox.compile_plugin(plugin)
        assert ok

        result, error = self.sandbox.execute(plugin, {})
        assert error == ""
        assert abs(result["sqrt2"] - 1.4142) < 0.01

    def test_plugin_with_math_operations(self):
        """Test a realistic plugin that does math on context values."""
        code = '''
def plugin(ctx):
    confidence = ctx.get("confidence", 0.5)
    ctx["confidence"] = min(1.0, confidence * 1.1)
    return ctx
'''
        plugin = self._make_plugin(code)
        self.sandbox.compile_plugin(plugin)

        result, error = self.sandbox.execute(plugin, {"confidence": 0.8})
        assert error == ""
        assert abs(result["confidence"] - 0.88) < 0.01
