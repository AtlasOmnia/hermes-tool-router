"""/router preset wiring through the plugin package."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "hermes_tool_router_presets_cmd_test"
spec = importlib.util.spec_from_file_location(
    PKG, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
)
assert spec is not None and spec.loader is not None
plugin = importlib.util.module_from_spec(spec)
sys.modules[PKG] = plugin
spec.loader.exec_module(plugin)


class Ctx:
    def __init__(self):
        self.hooks, self.middleware, self.commands = [], [], {}

    def register_hook(self, name, fn):
        self.hooks.append(name)

    def register_middleware(self, kind, fn):
        self.middleware.append(kind)

    def register_command(self, name, handler, **kwargs):
        self.commands[name] = (handler, kwargs)


def test_register_wires_preset_middleware_and_hooks():
    ctx = Ctx()
    plugin.register(ctx)
    assert "llm_request" in ctx.middleware
    assert ctx.hooks.count("pre_tool_call") == 2  # routing guard + preset guard
    assert "preset" in ctx.commands["router"][1]["args_hint"]


def test_router_preset_routes_to_presets_with_session(monkeypatch):
    seen = {}

    def fake_command(args, session_id=""):
        seen["args"], seen["session_id"] = args, session_id
        return "ok"

    monkeypatch.setattr(plugin._PRESETS, "command", fake_command)
    assert plugin.router_command("preset Coding", session_id="s9", platform="cli") == "ok"
    assert seen == {"args": " coding", "session_id": "s9"}


def test_router_help_mentions_presets():
    assert "preset <name>" in plugin.router_command("help")


def test_presetx_is_not_a_preset_command():
    assert plugin.router_command("presetx").startswith("Unknown option")


def test_preset_blocks_helper(monkeypatch):
    monkeypatch.setattr(plugin._PRESETS, "blocks", lambda sid, tool, platform="": "blocked" if tool == "terminal" else None)
    assert plugin._preset_blocks("s1", "terminal") is True
    assert plugin._preset_blocks("s1", "web_search") is False
    assert plugin._preset_blocks("", "terminal") is False


def test_routing_recovery_skips_tools_the_preset_blocks(monkeypatch):
    monkeypatch.setattr(plugin._PRESETS, "blocks", lambda sid, tool, platform="": "blocked" if tool == "terminal" else None)

    class Agent:
        session_id = "s1"
        valid_tool_names = frozenset({"web_search"})

    monkeypatch.setattr(plugin, "_resolve_hook_agent", lambda explicit, sid: Agent())
    monkeypatch.setattr(plugin, "_disabled_router_must_not_touch", lambda agent: False)

    def no_expand(*a, **k):
        raise AssertionError("routing tried to recover a tool the preset blocks")

    monkeypatch.setattr(plugin, "_hook_fence", no_expand)
    assert plugin.tool_request_middleware(session_id="s1", tool_name="terminal", args={}) is None


def test_preset_rpc_state_and_set(monkeypatch, tmp_path):
    rt = plugin._presets_mod.PresetRuntime(
        load_cfg=lambda: {"global": {"presets": {"daily": {"description": "chat", "toolsets": ["web"]}}}},
        profile_name=lambda: "default",
        kill_switch_off=lambda: False,
        store=plugin._presets_mod.SessionPresets(lambda: tmp_path),
        resolver_fn=lambda: plugin._presets_mod.Resolver(_Reg()),
    )
    monkeypatch.setattr(plugin, "_PRESETS", rt)
    monkeypatch.setattr(plugin, "_agent_session_id", lambda conv: {"conv-1": "agent-9"}.get(conv, conv))
    events = []

    class Ctx:
        def emit_to_session(self, sid, event, payload):
            events.append((sid, event, payload))
            return True

    monkeypatch.setattr(plugin, "_PRESET_CTX", Ctx())
    state = plugin.preset_state_rpc({}, session_id="conv-1")
    assert state["current"] is None and state["presets"] == [{"name": "daily", "description": "chat"}]
    assert state["session_id"] == "conv-1"
    result = plugin.preset_set_rpc({"name": "Daily"}, session_id="conv-1")
    assert result["ok"] is True and result["current"] == "daily"
    assert rt.store.get("agent-9") == "daily"  # stored under the agent's id, which the model requests use
    assert events == [("conv-1", "preset.changed", {"current": "daily"})]
    bad = plugin.preset_set_rpc({"name": "nope"}, session_id="conv-1")
    assert bad["ok"] is False and "No preset named" in bad["message"]
    none = plugin.preset_set_rpc({"name": "daily"}, session_id=None)
    assert none["ok"] is False and "no session" in none["message"]
    off = plugin.preset_set_rpc({"name": "off"}, session_id="conv-1")
    assert off["ok"] is True and off["current"] is None


class _Reg:
    def get_registered_toolset_names(self):
        return ["web"]

    def get_tool_names_for_toolset(self, name):
        return ["web_search"] if name == "web" else []

    def get_entry(self, name):
        return object() if name == "web_search" else None


def test_register_adds_preset_rpcs():
    rpcs = {}

    class RpcCtx(Ctx):
        def register_rpc(self, name, fn):
            rpcs[name] = fn

    plugin.register(RpcCtx())
    assert set(rpcs) == {"preset.state", "preset.set", "preset.catalog", "preset.save", "preset.reset", "preset.default"}


def test_agent_session_id_falls_back_without_gateway():
    assert plugin._agent_session_id("conv-x") == "conv-x"
    assert plugin._agent_session_id("") == ""
