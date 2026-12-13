"""Tool presets: config, filtering, per-chat state, blocking, command."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("htr_presets_test", ROOT / "presets.py")
assert spec is not None and spec.loader is not None
presets = importlib.util.module_from_spec(spec)
sys.modules["htr_presets_test"] = presets
spec.loader.exec_module(presets)


class Entry:
    def __init__(self, toolset):
        self.toolset = toolset


class FakeRegistry:
    TOOLSETS: ClassVar[dict[str, list[str]]] = {
        "web": ["web_search", "web_extract"],
        "terminal": ["terminal", "process_manage"],
        "file": ["read_file", "write_file", "patch", "search_files"],
        "memory": ["memory"],
        "clarify": ["clarify"],
        "skills": ["skill_view", "skills_list"],
        "todo": ["todo_list"],
        "browser": ["browser_navigate"],
    }

    def get_registered_toolset_names(self):
        return list(self.TOOLSETS)

    def get_tool_names_for_toolset(self, name):
        return list(self.TOOLSETS.get(name, []))

    def get_entry(self, name):
        for ts, tools in self.TOOLSETS.items():
            if name in tools:
                return Entry(ts)
        return None


CFG = {
    "global": {
        "presets": {
            "daily": {"description": "chat", "toolsets": ["web"]},
            "coding": {"toolsets": ["terminal", "file", "web"]},
            "research": {"toolsets": ["web", "browser"], "tools": ["read_file"]},
        },
    },
    "profiles": {"p1": {"default_preset": "daily"}},
}


def chat_tools(*names, marker_last=False):
    items = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in names]
    if marker_last:
        items[-1]["cache_control"] = {"type": "ephemeral"}
    return items


ALL = ["web_search", "web_extract", "terminal", "process_manage", "read_file", "write_file",
       "patch", "search_files", "memory", "clarify", "skill_view", "skills_list", "todo_list",
       "browser_navigate"]


def make_runtime(tmp_path, cfg=CFG, profile="default", kill=False):
    store = presets.SessionPresets(lambda: tmp_path)
    return presets.PresetRuntime(
        load_cfg=lambda: cfg,
        profile_name=lambda: profile,
        kill_switch_off=lambda: kill,
        store=store,
        resolver_fn=lambda: presets.Resolver(FakeRegistry()),
    )


# ----------------------------------------------------------------- config


def test_user_named_presets_load_and_profile_overrides_global():
    cfg = {
        "global": {"presets": {"Daily": {"toolsets": ["web"]}, "coding": {"toolsets": ["terminal"]}}},
        "profiles": {"p": {"presets": {"coding": {"toolsets": ["file"]}, "my-research_2": {"tools": ["x"]}}}},
    }
    pc = presets.load_preset_config(cfg, "p")
    assert pc.names() == ["daily", "coding", "my-research_2"]
    assert pc.presets["coding"]["toolsets"] == ["file"]
    assert pc.warnings == []


@pytest.mark.parametrize("bad", ["off", "none", "clear", "list", "status", "has space", "-lead", "x" * 33, "ünï"])
def test_bad_preset_names_are_rejected_with_a_warning(bad):
    pc = presets.load_preset_config({"global": {"presets": {bad: {"toolsets": ["web"]}}}}, "p")
    assert pc.presets == {}
    assert any("preset names" in w for w in pc.warnings)


def test_empty_preset_and_unknown_default_warn():
    cfg = {"global": {"presets": {"empty": {"description": "x"}}, "default_preset": "nope"}}
    pc = presets.load_preset_config(cfg, "p")
    assert pc.presets == {}
    assert pc.default is None
    assert len(pc.warnings) == 2


def test_always_include_defaults_and_can_be_overridden():
    assert presets.load_preset_config(CFG, "p").always_include == ["clarify", "memory", "skills", "todo"]
    cfg = {"global": {**CFG["global"], "preset_always_include": []}}
    assert presets.load_preset_config(cfg, "p").always_include == []


def test_resolver_reports_missing_toolsets_and_tools():
    r = presets.Resolver(FakeRegistry())
    preset = {"toolsets": ["web", "nosuch"], "tools": ["read_file", "ghost"], "exclude_tools": ["web_extract"]}
    allowed, missing = r.allowed(preset, ["memory"])
    assert allowed == {"web_search", "read_file", "memory"}
    assert missing == ["toolset 'nosuch'", "tool 'ghost'"]


# ----------------------------------------------------------------- filter


def is_reg(name):
    return FakeRegistry().get_entry(name) is not None


def test_filter_chat_completions_shape_keeps_order_and_unknown_tools():
    req = {"model": "m", "tools": chat_tools("terminal", "web_search", "provider_x", "memory")}
    out, note = presets.filter_request(req, {"web_search", "memory"}, is_reg)
    assert [t["function"]["name"] for t in out["tools"]] == ["web_search", "provider_x", "memory"]
    assert note == "removed 1 tool(s)"
    assert len(req["tools"]) == 4  # input not mutated


def test_filter_anthropic_and_responses_shapes():
    anthropic = {"tools": [{"name": "terminal", "input_schema": {}}, {"name": "web_search", "input_schema": {}}]}
    out, _ = presets.filter_request(anthropic, {"web_search"}, is_reg)
    assert [t["name"] for t in out["tools"]] == ["web_search"]
    responses = {"tools": [{"type": "function", "name": "terminal"}, {"type": "function", "name": "memory"}]}
    out, _ = presets.filter_request(responses, {"memory"}, is_reg)
    assert [t["name"] for t in out["tools"]] == ["memory"]


def test_filter_gemini_declaration_groups():
    req = {"tools": [{"function_declarations": [{"name": "terminal"}, {"name": "memory"}]}]}
    out, _ = presets.filter_request(req, {"memory"}, is_reg)
    assert out["tools"] == [{"function_declarations": [{"name": "memory"}]}]


def test_filter_moves_cache_marker_from_removed_last_tool():
    req = {"tools": chat_tools("memory", "terminal", marker_last=True)}
    out, _ = presets.filter_request(req, {"memory"}, is_reg)
    assert out["tools"][-1]["cache_control"] == {"type": "ephemeral"}


def test_filter_drops_all_tools_when_none_allowed_and_no_tool_history():
    req = {"messages": [{"role": "user", "content": "hi"}], "tools": chat_tools("terminal"),
           "tool_choice": "auto", "parallel_tool_calls": True}
    out, note = presets.filter_request(req, {"memory"}, is_reg)
    assert "tools" not in out and "tool_choice" not in out and "parallel_tool_calls" not in out
    assert note == "removed all 1 tool(s)"


@pytest.mark.parametrize("history", [
    [{"role": "assistant", "tool_calls": [{"id": "1"}]}, {"role": "tool", "tool_call_id": "1", "content": "x"}],
    [{"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "terminal", "input": {}}]}],
    [{"role": "user", "content": [{"toolResult": {"toolUseId": "1"}}]}],
    [{"type": "custom_tool_call", "call_id": "1", "name": "x"}],
])
def test_filter_keeps_tools_when_history_has_tool_calls(history):
    req = {"messages": history, "tools": chat_tools("terminal")}
    out, note = presets.filter_request(req, {"memory"}, is_reg)
    assert out is None and "history has tool calls" in note


def test_filter_respects_forced_tool():
    forced = {"tools": chat_tools("terminal", "memory"),
              "tool_choice": {"type": "function", "function": {"name": "terminal"}}}
    out, note = presets.filter_request(forced, {"memory"}, is_reg)
    assert out is None and "forces" in note


# ------------------------------------------------------------------ store


def test_store_persists_carries_and_survives_new_instance(tmp_path):
    s = presets.SessionPresets(lambda: tmp_path)
    s.set("a", "coding")
    assert s.carry("a", "b") is True
    fresh = presets.SessionPresets(lambda: tmp_path)
    assert fresh.get("b") == "coding"
    data = json.loads((tmp_path / presets.STATE_FILE_NAME).read_text())
    assert data["sessions"] == {"a": "coding", "b": "coding"}
    fresh.set("a", None)
    assert s.get("a") is None  # other instance sees the change (mtime reload)


# ---------------------------------------------------------------- runtime


def test_command_sets_preset_and_middleware_filters(tmp_path):
    rt = make_runtime(tmp_path)
    msg = rt.command(" daily", session_id="s1")
    assert "'daily' tool preset" in msg
    res = rt.llm_request_middleware(request={"tools": chat_tools(*ALL)}, session_id="s1", platform="cli")
    names = [t["function"]["name"] for t in res["request"]["tools"]]
    assert names == ["web_search", "web_extract", "memory", "clarify", "skill_view", "skills_list", "todo_list"]
    # another chat is untouched
    assert rt.llm_request_middleware(request={"tools": chat_tools(*ALL)}, session_id="s2") is None


def test_unknown_preset_and_no_session(tmp_path):
    rt = make_runtime(tmp_path)
    assert "No preset named 'nope'" in rt.command("nope", session_id="s1")
    assert "no session yet" in rt.command("daily", session_id="")


def test_pre_tool_call_blocks_and_names_presets_to_switch_to(tmp_path):
    rt = make_runtime(tmp_path)
    rt.command("daily", session_id="s1")
    rt.llm_request_middleware(request={"tools": chat_tools(*ALL)}, session_id="s1")
    blocked = rt.pre_tool_call(tool_name="terminal", session_id="s1")
    assert blocked["action"] == "block"
    assert "/router preset coding" in blocked["message"]
    assert "research" not in blocked["message"]
    assert rt.pre_tool_call(tool_name="web_search", session_id="s1") is None
    assert rt.pre_tool_call(tool_name="memory", session_id="s1") is None  # always-included
    assert rt.pre_tool_call(tool_name="unregistered_mcp_x", session_id="s1") is None
    assert rt.pre_tool_call(tool_name="terminal", session_id="other") is None


def test_block_points_to_the_preset_that_has_the_tool(tmp_path):
    rt = make_runtime(tmp_path)
    rt.command("daily", session_id="s1")
    msg = rt.pre_tool_call(tool_name="browser_navigate", session_id="s1")["message"]
    assert "/router preset research" in msg
    msg = rt.pre_tool_call(tool_name="patch", session_id="s1")["message"]
    assert "/router preset coding" in msg and "research" not in msg


def test_block_when_no_preset_has_the_tool_suggests_off(tmp_path):
    cfg = {"global": {"presets": {"daily": {"toolsets": ["web"]}}}}
    rt = make_runtime(tmp_path, cfg=cfg)
    rt.command("daily", session_id="s1")
    msg = rt.pre_tool_call(tool_name="terminal", session_id="s1")["message"]
    assert "/router preset off" in msg


def test_default_pins_new_chats_only_and_off_overrides(tmp_path):
    rt = make_runtime(tmp_path, profile="p1")  # p1: default_preset daily
    first = {"messages": [{"role": "user", "content": "hi"}], "tools": chat_tools(*ALL)}
    later = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                          {"role": "user", "content": "c"}], "tools": chat_tools(*ALL)}
    assert rt.llm_request_middleware(request=first, session_id="new-chat", platform="cli") is not None
    assert rt.store.get("new-chat") == "daily"  # pinned at the first message
    assert rt.llm_request_middleware(request=later, session_id="old-chat", platform="cli") is None
    assert rt.llm_request_middleware(request=first, session_id="cron-run", platform="cron") is None
    rt.command("off", session_id="new-chat")
    assert rt.preset_for("new-chat", "cli") is None


def test_subagent_runs_under_parent_preset(tmp_path):
    # delegate_task must not widen the preset: the child inherits the parent's.
    rt = make_runtime(tmp_path)
    rt.command("daily", session_id="parent")
    rt.on_subagent_start(child_session_id="child-1", parent_session_id="parent")
    assert rt.preset_for("child-1", "cli") == "daily"
    res = rt.llm_request_middleware(request={"tools": chat_tools(*ALL)}, session_id="child-1")
    assert "terminal" not in [t["function"]["name"] for t in res["request"]["tools"]]
    assert rt.pre_tool_call(tool_name="browser_navigate", session_id="child-1")["action"] == "block"
    rt.on_subagent_start(child_session_id="grandchild", parent_session_id="child-1")
    assert rt.preset_for("grandchild") == "daily"


def test_subagent_of_chat_without_preset_gets_none(tmp_path):
    rt = make_runtime(tmp_path)
    rt.on_subagent_start(child_session_id="child-1", parent_session_id="parent")
    assert rt.preset_for("child-1", "cli") is None
    assert rt.llm_request_middleware(request={"tools": chat_tools(*ALL)}, session_id="child-1") is None


def test_exclude_tools_applies_to_unregistered_names(tmp_path):
    cfg = {"global": {"presets": {"daily": {"toolsets": ["web"], "exclude_tools": ["connectors__gmail__send"]}}}}
    rt = make_runtime(tmp_path, cfg=cfg)
    rt.command("daily", session_id="s1")
    req = {"tools": chat_tools("web_search", "connectors__gmail__send", "connectors__gmail__read")}
    names = [t["function"]["name"] for t in rt.llm_request_middleware(request=req, session_id="s1")["request"]["tools"]]
    assert names == ["web_search", "connectors__gmail__read"]
    assert rt.pre_tool_call(tool_name="connectors__gmail__send", session_id="s1")["action"] == "block"
    assert rt.pre_tool_call(tool_name="connectors__gmail__read", session_id="s1") is None


def test_filter_bedrock_tool_config_keeps_cache_point():
    req = {"toolConfig": {"tools": [
        {"toolSpec": {"name": "terminal"}}, {"toolSpec": {"name": "memory"}}, {"cachePoint": {"type": "default"}},
    ]}}
    out, note = presets.filter_request(req, {"memory"}, is_reg)
    assert out["toolConfig"]["tools"] == [{"toolSpec": {"name": "memory"}}, {"cachePoint": {"type": "default"}}]
    assert note == "removed 1 tool(s)"


def test_bulk_delete_removes_all_deleted_ids(tmp_path):
    rt = make_runtime(tmp_path)
    for sid in ("a", "b", "c"):
        rt.command("coding", session_id=sid)
    rt.on_session_delete(session_id="a", deleted_ids=["a", "b"])
    assert (rt.store.get("a"), rt.store.get("b"), rt.store.get("c")) == (None, None, "coding")


def test_explicit_off_survives_a_default_pinned_before_first_prompt(tmp_path):
    rt = make_runtime(tmp_path)
    rt.command("off", session_id="draft")
    other = make_runtime(tmp_path, profile="p1")
    assert other.llm_request_middleware(request=_first_turn(), session_id="draft") is None
    assert other.store.get("draft") == "off"


def test_default_does_not_replace_a_choice_made_after_the_initial_read(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, profile="p1")
    other = make_runtime(tmp_path)
    original = rt.store.get

    def stale_read(sid):
        old = original(sid)
        monkeypatch.setattr(rt.store, "get", original)
        other.command("coding", session_id=sid)
        return old

    monkeypatch.setattr(rt.store, "get", stale_read)
    rt.llm_request_middleware(request=_first_turn(), session_id="draft")
    assert rt.store.get("draft") == "coding"


def _writer(path, n, prefix):
    s = presets.SessionPresets(lambda: Path(path))
    for i in range(n):
        s.set(f"{prefix}-{i}", "coding")


def test_concurrent_processes_do_not_lose_updates(tmp_path):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(str(tmp_path), 25, p)) for p in ("x", "y", "z")]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    data = json.loads((tmp_path / presets.STATE_FILE_NAME).read_text())
    assert len(data["sessions"]) == 75


def test_compaction_carries_preset_to_continuation_session(tmp_path):
    rt = make_runtime(tmp_path)
    rt.command("coding", session_id="old")
    rt.on_post_compaction(session_id="new", old_session_id="old", kind="auto")
    assert rt.preset_for("new") == "coding"
    assert rt.pre_tool_call(tool_name="browser_navigate", session_id="new")["action"] == "block"


def test_session_delete_forgets_preset(tmp_path):
    rt = make_runtime(tmp_path)
    rt.command("coding", session_id="s1")
    rt.on_session_delete(session_id="s1")
    assert rt.store.get("s1") is None


def test_kill_switch_turns_presets_off(tmp_path):
    rt = make_runtime(tmp_path, kill=True)
    assert "off" in rt.command("daily", session_id="s1")
    rt.store.set("s1", "daily")
    assert rt.llm_request_middleware(request={"tools": chat_tools(*ALL)}, session_id="s1") is None
    assert rt.pre_tool_call(tool_name="terminal", session_id="s1") is None


def test_removed_preset_falls_back_to_full_list(tmp_path):
    rt = make_runtime(tmp_path)
    rt.store.set("s1", "gone")
    assert rt.llm_request_middleware(request={"tools": chat_tools(*ALL)}, session_id="s1") is None


def test_describe_lists_presets_and_marks_current(tmp_path):
    rt = make_runtime(tmp_path, profile="p1")
    rt.command("coding", session_id="s1")
    text = rt.describe("s1")
    assert "Tool preset for this chat: coding." in text
    assert "coding (this chat)" in text
    assert "New chats start on: daily." in text


def test_middleware_failure_never_breaks_a_turn(tmp_path):
    def boom():
        raise RuntimeError("registry gone")

    rt = presets.PresetRuntime(
        load_cfg=lambda: CFG, profile_name=lambda: "default", kill_switch_off=lambda: False,
        store=presets.SessionPresets(lambda: tmp_path), resolver_fn=boom,
    )
    rt.store.set("s1", "daily")
    assert rt.llm_request_middleware(request={"tools": chat_tools(*ALL)}, session_id="s1") is None
    assert rt.pre_tool_call(tool_name="terminal", session_id="s1") is None


def test_child_follows_parent_through_compaction_and_gets_child_hint(tmp_path):
    rt = make_runtime(tmp_path)
    rt.command("daily", session_id="p-old")
    rt.on_subagent_start(child_session_id="kid", parent_session_id="p-old")
    rt.on_post_compaction(session_id="p-new", old_session_id="p-old")
    rt.command("coding", session_id="p-new")
    assert rt.preset_for("kid") == "coding"
    rt.command("daily", session_id="p-new")
    msg = rt.pre_tool_call(tool_name="terminal", session_id="kid")["message"]
    assert msg.split(". ")[1].startswith("Report back that the user needs to switch")


def test_bedrock_forced_tool_outside_preset_leaves_request():
    req = {"toolConfig": {"tools": [{"toolSpec": {"name": "terminal"}}, {"toolSpec": {"name": "memory"}}],
                          "toolChoice": {"tool": {"name": "terminal"}}}}
    out, note = presets.filter_request(req, {"memory"}, is_reg)
    assert out is None and "forces" in note


def test_allowed_cache_is_per_profile(tmp_path):
    prof = {"name": "a"}
    rt = presets.PresetRuntime(
        load_cfg=lambda: CFG, profile_name=lambda: prof["name"], kill_switch_off=lambda: False,
        store=presets.SessionPresets(lambda: tmp_path), resolver_fn=lambda: presets.Resolver(FakeRegistry()),
    )
    cfg = rt.config()
    rt._allowed(cfg, "daily", presets.Resolver(FakeRegistry()))
    prof["name"] = "b"
    rt._allowed(cfg, "daily", presets.Resolver(FakeRegistry()))
    assert {k[0] for k in rt._allowed_cache} == {"a", "b"}


# ---------------------------------------------------------------- editor


def test_editor_catalog_lists_toolsets_and_presets(tmp_path):
    rt = make_runtime(tmp_path)
    cat = rt.catalog()
    assert cat["source"] == "config"
    assert [p["name"] for p in cat["presets"]] == ["daily", "coding", "research"]
    names = [t["name"] for t in cat["toolsets"]]
    assert "web" in names and "router_recovery" not in names
    assert next(t for t in cat["toolsets"] if t["name"] == "web")["tools"] == ["web_extract", "web_search"]


def test_editor_save_replaces_config_presets_and_persists(tmp_path):
    rt = make_runtime(tmp_path)
    result = rt.save_presets({
        "presets": [
            {"name": "Chat", "description": "talk", "toolsets": ["web"]},
            {"name": "dev", "toolsets": ["terminal", "file"], "exclude_tools": ["patch"]},
        ],
        "default_preset": "chat",
    })
    assert result["ok"] is True and result["source"] == "editor"
    assert [p["name"] for p in result["presets"]] == ["chat", "dev"]
    assert result["default_preset"] == "chat"
    fresh = make_runtime(tmp_path)  # another process reads the saved file
    assert fresh.config().names() == ["chat", "dev"]
    assert fresh.state("")["default"] == "chat"
    assert (tmp_path / presets.OVERRIDE_FILE_NAME).read_text().startswith("# Tool presets saved")


def test_editor_save_rejects_bad_input_and_writes_nothing(tmp_path):
    rt = make_runtime(tmp_path)
    bad = rt.save_presets({"presets": [
        {"name": "has space", "toolsets": ["web"]},
        {"name": "dup", "toolsets": ["web"]},
        {"name": "dup", "toolsets": ["web"]},
        {"name": "empty"},
        {"name": "ghost", "toolsets": ["nosuch"]},
    ], "default_preset": "missing"})
    assert bad["ok"] is False
    text = " | ".join(bad["errors"])
    for needle in ("preset names", "used twice", "no toolsets", "unknown toolset", "default_preset"):
        assert needle in text, needle
    assert not (tmp_path / presets.OVERRIDE_FILE_NAME).exists()


def test_editor_rename_and_delete_follow_pinned_chats(tmp_path):
    rt = make_runtime(tmp_path)
    rt.command("coding", session_id="s1")
    rt.command("research", session_id="s2")
    rt.save_presets({
        "presets": [{"name": "dev", "toolsets": ["terminal"]}, {"name": "daily", "toolsets": ["web"]}],
        "renames": {"coding": "dev"},
    })
    assert rt.store.get("s1") == "dev"
    assert rt.store.get("s2") is None  # research was deleted: back to the full list


def test_editor_reset_goes_back_to_config(tmp_path):
    rt = make_runtime(tmp_path)
    rt.save_presets({"presets": [{"name": "solo", "toolsets": ["web"]}]})
    assert rt.config().names() == ["solo"]
    out = rt.reset_presets()
    assert out["removed"] is True and out["source"] == "config"
    assert rt.config().names() == ["daily", "coding", "research"]


def test_broken_editor_file_falls_back_to_config(tmp_path):
    (tmp_path / presets.OVERRIDE_FILE_NAME).write_text("presets: [unclosed\n")
    rt = make_runtime(tmp_path)
    assert rt.config().names() == ["daily", "coding", "research"]


def test_editor_presets_override_profile_presets_too():
    cfg = {"global": {"presets": {"a": {"toolsets": ["web"]}}},
           "profiles": {"p": {"presets": {"b": {"toolsets": ["web"]}}, "default_preset": "b", "enabled": True}}}
    pc = presets.load_preset_config(cfg, "p", {"presets": {"c": {"toolsets": ["web"]}}})
    assert pc.names() == ["c"] and pc.default is None


# ------------------------------------------------------------ new-chat pick


def _first_turn(text="hi"):
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": text}],
            "tools": chat_tools(*ALL)}


@pytest.mark.parametrize("choice", ["coding", "off"])
def test_new_chat_choice_is_session_bound_even_when_another_chat_sends_first(tmp_path, choice):
    rt = make_runtime(tmp_path, profile="p1")
    rt.command(choice, session_id="draft-a")
    # Another process may handle the first actual model request.
    other = make_runtime(tmp_path, profile="p1")
    result = other.llm_request_middleware(request=_first_turn(), session_id="draft-b", platform="local")
    assert "terminal" not in [t["function"]["name"] for t in result["request"]["tools"]]
    assert other.store.get("draft-b") == "daily"
    result = other.llm_request_middleware(request=_first_turn(), session_id="draft-a", platform="local")
    assert other.store.get("draft-a") == choice
    if choice == "off":
        assert result is None  # unchanged full request, not the pinned daily default
    else:
        assert "terminal" in [t["function"]["name"] for t in result["request"]["tools"]]
    assert other.blocks("draft-a", "terminal") is None
    assert other.blocks("draft-b", "terminal")


def test_legacy_pending_choice_never_applies_to_a_new_chat(tmp_path):
    rt = make_runtime(tmp_path, profile="p1")
    rt.store.set("__new_chat__", "coding|9999999999")
    assert not rt.set_for_session("", "coding")["ok"]
    assert not rt.set_for_session("", "off")["ok"]
    rt.llm_request_middleware(request=_first_turn(), session_id="another", platform="local")
    assert rt.store.get("another") == "daily"


def test_is_first_turn_shapes():
    assert presets.is_first_turn({"messages": [{"role": "user", "content": "x"}]})
    assert not presets.is_first_turn({"messages": [{"role": "user"}, {"role": "assistant"}, {"role": "user"}]})
    assert presets.is_first_turn({"input": [{"role": "user", "content": "x"}]})
    assert not presets.is_first_turn({})


def test_anthropic_oauth_wire_names_are_filtered():
    # Anthropic subscription requests rename tools: mcp__<name>, memory -> context_notes.
    req = {"tools": [{"name": "mcp__terminal"}, {"name": "mcp__web_search"}, {"name": "mcp__context_notes"},
                     {"name": "mcp__tool_search"}, {"name": "mcp__clarify", "cache_control": {"type": "ephemeral"}}]}
    out, note = presets.filter_request(req, {"web_search", "memory"}, is_reg)
    assert [t["name"] for t in out["tools"]] == ["mcp__web_search", "mcp__context_notes", "mcp__tool_search"]
    assert out["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert note == "removed 2 tool(s)"
    forced = {"tools": req["tools"], "tool_choice": {"type": "tool", "name": "mcp__terminal"}}
    assert presets.filter_request(forced, {"web_search"}, is_reg)[0] is None


def test_hermes_tool_name_mapping():
    assert presets.hermes_tool_name("mcp__web_search", is_reg) == "web_search"
    assert presets.hermes_tool_name("mcp__context_notes", is_reg) == "memory"
    assert presets.hermes_tool_name("web_search", is_reg) == "web_search"
    assert presets.hermes_tool_name("mcp__unknown", is_reg) == "mcp__unknown"


def test_set_default_from_button_saves_for_profile(tmp_path):
    rt = make_runtime(tmp_path)
    rt.command("coding", session_id="existing")
    out = rt.set_default("research")
    assert out["ok"] is True and out["default"] == "research" and "start on 'research'" in out["message"]
    assert [p["name"] for p in out["presets"]] == ["daily", "coding", "research"]  # presets kept
    assert make_runtime(tmp_path).config().default == "research"  # sticks (saved file)
    assert rt.preset_for("existing") == "coding"  # existing chats unchanged
    first = {"messages": [{"role": "user", "content": "hi"}], "tools": chat_tools(*ALL)}
    rt.llm_request_middleware(request=first, session_id="fresh", platform="local")
    assert rt.store.get("fresh") == "research"
    assert rt.set_default("off")["default"] is None
    assert rt.set_default("nope")["ok"] is False
