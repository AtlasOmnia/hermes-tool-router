"""Named tool presets: the user picks which tools a chat sends to the model.

A preset is a user-named list of toolsets/tools in config.yaml. ``/router preset
<name>`` pins it to the calling chat; ``default_preset`` pins one to every new
chat. While a preset is active:

* ``llm_request`` middleware removes every registered tool outside the preset
  from the provider request (Hermes' order is kept, so the request prefix stays
  stable for prompt/KV caches);
* ``pre_tool_call`` blocks a call to a tool outside the preset and tells the
  model which preset(s) would allow it, so it can ask the user to switch.

The model can never widen a preset itself. Presets work whether or not
automatic routing is on; the ``HERMES_TOKEN_ROUTER_ENABLED=off`` kill switch
turns them off too. Skills are untouched.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time

try:  # POSIX advisory lock for gateway + CLI writers; Windows falls back to the thread lock
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None
from collections import OrderedDict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PLUGIN_DATA_NAME = "hermes-token-router"
STATE_FILE_NAME = "presets-state.json"
OFF = "off"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
DEFAULT_ALWAYS_INCLUDE = ("clarify", "memory", "skills", "todo")
# Sessions that never get the default preset (they did not start as a chat).
NO_DEFAULT_PLATFORMS = frozenset({"cron"})
_MAX_TRACKED = 65536


# --------------------------------------------------------------------- config


class PresetConfig:
    """Validated presets for one profile."""

    def __init__(
        self,
        presets: dict[str, dict[str, Any]],
        default: str | None,
        always_include: list[str],
        warnings: list[str],
    ):
        self.presets = presets
        self.default = default
        self.always_include = always_include
        self.warnings = warnings

    def names(self) -> list[str]:
        return list(self.presets)


def _str_list(value: Any, where: str, warnings: list[str]) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        warnings.append(f"{where}: expected a list, ignored")
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        else:
            warnings.append(f"{where}: ignored a non-text entry")
    return out


PRESET_KEYS = ("presets", "default_preset", "preset_always_include")


def apply_overrides(cfg: dict | None, profile_name: str, overrides: dict | None) -> dict:
    """Presets saved from the desktop editor replace every preset setting in config.yaml."""
    cfg = cfg or {}
    if not isinstance(overrides, dict):
        return cfg
    global_cfg = {k: v for k, v in (cfg.get("global") or {}).items() if k not in PRESET_KEYS}
    global_cfg.update({k: overrides[k] for k in PRESET_KEYS if k in overrides})
    profiles = dict(cfg.get("profiles") or {})
    if profile_name and isinstance(profiles.get(profile_name), dict):
        profiles[profile_name] = {k: v for k, v in profiles[profile_name].items() if k not in PRESET_KEYS}
    return {**cfg, "global": global_cfg, "profiles": profiles}


def load_preset_config(
    cfg: dict | None, profile_name: str, overrides: dict | None = None
) -> PresetConfig:
    """Merge ``global.presets`` with ``profiles.<name>.presets`` (profile wins per name).

    ``overrides`` (the editor's saved presets) replaces all of them when present.
    """
    cfg = apply_overrides(cfg, profile_name, overrides)
    global_cfg = cfg.get("global") or {}
    profile_cfg = ((cfg.get("profiles") or {}).get(profile_name) or {}) if profile_name else {}
    warnings: list[str] = []

    raw: dict[str, Any] = {}
    for scope_name, scope in (("global", global_cfg), (f"profiles.{profile_name}", profile_cfg)):
        block = scope.get("presets") if isinstance(scope, dict) else None
        if block is None:
            continue
        if not isinstance(block, dict):
            warnings.append(f"{scope_name}.presets: expected a mapping of preset names, ignored")
            continue
        for name, body in block.items():
            raw[str(name)] = (scope_name, body)

    presets: dict[str, dict[str, Any]] = {}
    for name, (scope_name, body) in raw.items():
        key = name.strip().lower()
        where = f"{scope_name}.presets.{name}"
        if not NAME_RE.match(key) or key in {OFF, "none", "clear", "list", "status"}:
            warnings.append(
                f"{where}: preset names use a-z, 0-9, '-' or '_' (up to 32; off, none, clear, list and status are reserved); ignored"
            )
            continue
        if body is None:
            body = {}
        if not isinstance(body, dict):
            warnings.append(f"{where}: expected toolsets/tools settings, ignored")
            continue
        toolsets = _str_list(body.get("toolsets"), f"{where}.toolsets", warnings)
        tools = _str_list(body.get("tools"), f"{where}.tools", warnings)
        exclude = _str_list(body.get("exclude_tools"), f"{where}.exclude_tools", warnings)
        if not toolsets and not tools:
            warnings.append(f"{where}: lists no toolsets or tools; ignored")
            continue
        desc = body.get("description")
        presets[key] = {
            "name": key,
            "description": desc.strip() if isinstance(desc, str) else "",
            "toolsets": toolsets,
            "tools": tools,
            "exclude_tools": exclude,
        }

    always_raw = profile_cfg.get("preset_always_include", global_cfg.get("preset_always_include"))
    if always_raw is None:
        always = list(DEFAULT_ALWAYS_INCLUDE)
    else:
        always = _str_list(always_raw, "preset_always_include", warnings)

    default_raw = profile_cfg.get("default_preset", global_cfg.get("default_preset"))
    default: str | None = None
    if isinstance(default_raw, str) and default_raw.strip():
        candidate = default_raw.strip().lower()
        if candidate in presets:
            default = candidate
        else:
            warnings.append(f"default_preset '{default_raw}' is not a defined preset; ignored")
    return PresetConfig(presets, default, always, warnings)


# ------------------------------------------------------------------- registry


class Resolver:
    """Turns a preset into tool names using Hermes' live registry."""

    def __init__(self, registry: Any):
        self._registry = registry

    def toolsets(self) -> set[str]:
        return set(self._registry.get_registered_toolset_names() or [])

    def tools_for_toolset(self, name: str) -> set[str]:
        return set(self._registry.get_tool_names_for_toolset(name) or [])

    def is_registered(self, tool_name: str) -> bool:
        try:
            return self._registry.get_entry(tool_name) is not None
        except Exception:  # noqa: BLE001
            return False

    def allowed(self, preset: dict[str, Any], always: Iterable[str]) -> tuple[set[str], list[str]]:
        known = self.toolsets()
        allowed: set[str] = set()
        missing: list[str] = []
        for ts in list(always) + list(preset["toolsets"]):
            if ts in known:
                allowed |= self.tools_for_toolset(ts)
            elif ts not in always:
                missing.append(f"toolset '{ts}'")
        for tool in preset["tools"]:
            if self.is_registered(tool):
                allowed.add(tool)
            else:
                missing.append(f"tool '{tool}'")
        allowed -= set(preset["exclude_tools"])
        return allowed, missing

    def is_restricted(self, tool_name: str, preset: dict[str, Any]) -> bool:
        """Names the preset governs: every registered tool, plus any name it excludes."""
        return tool_name in preset["exclude_tools"] or self.is_registered(tool_name)


def live_resolver() -> Resolver:
    from tools.registry import registry

    return Resolver(registry)


# ---------------------------------------------------------------------- state


def default_data_dir() -> Path:
    try:
        from plugins.plugin_storage import plugin_data_dir

        return Path(plugin_data_dir(PLUGIN_DATA_NAME))
    except ImportError:
        home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
        path = Path(home) / "plugin-data" / PLUGIN_DATA_NAME
        path.mkdir(parents=True, exist_ok=True)
        return path


class SessionPresets:
    """Per-chat choices in ``<profile>/plugin-data/hermes-token-router/presets-state.json``.

    Values are a preset name or ``"off"`` (explicitly no preset, overriding the
    default). The file is re-read when another process changed it.
    """

    def __init__(self, data_dir_fn: Callable[[], Path] = default_data_dir):
        self._data_dir_fn = data_dir_fn
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[Any, dict[str, str]]] = {}

    def _path(self) -> Path:
        return Path(self._data_dir_fn()) / STATE_FILE_NAME

    def _read(self, path: Path) -> dict[str, str]:
        try:
            st = path.stat()
            mtime = (st.st_mtime_ns, st.st_ino, st.st_size)
        except FileNotFoundError:
            return {}
        cached = self._cache.get(str(path))
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            sessions = data.get("sessions") if isinstance(data, dict) else None
            result = {str(k): str(v) for k, v in (sessions or {}).items() if isinstance(v, str)}
        except (OSError, ValueError) as exc:
            logger.warning("%s: unreadable preset state %s: %s", PLUGIN_DATA_NAME, path, exc)
            result = {}
        self._cache[str(path)] = (mtime, result)
        return result

    def _write(self, path: Path, sessions: dict[str, str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".presets-", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"version": 1, "sessions": sessions}, fh, indent=1, sort_keys=True)
            os.replace(tmp, path)
        except BaseException:
            with _suppress():
                os.unlink(tmp)
            raise
        self._cache.pop(str(path), None)

    def _file_lock(self, path: Path):
        """Cross-process lock around read-modify-write (gateway and CLI share the file)."""
        lock_path = path.with_name(path.name + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        return _FileLock(lock_path)

    def get(self, session_id: str) -> str | None:
        if not session_id:
            return None
        with self._lock:
            return self._read(self._path()).get(session_id)

    def set(self, session_id: str, value: str | None) -> None:
        self.update({session_id: value})

    def update(self, changes: dict[str, str | None], *, only_missing: bool = False) -> bool:
        """Apply several set/delete changes in one locked write."""
        with self._lock:
            path = self._path()
            with self._file_lock(path):
                self._cache.pop(str(path), None)
                sessions = dict(self._read(path))
                before = dict(sessions)
                for session_id, value in changes.items():
                    if not session_id or (only_missing and session_id in sessions):
                        continue
                    if value is None:
                        sessions.pop(session_id, None)
                    else:
                        sessions[session_id] = value
                if sessions != before:
                    self._write(path, sessions)
                    return True
                return False

    def remap(self, names: dict[str, str | None]) -> int:
        """Follow preset renames (old -> new) and forget deleted presets (old -> None)."""
        if not names:
            return 0
        with self._lock:
            path = self._path()
            with self._file_lock(path):
                self._cache.pop(str(path), None)
                sessions = dict(self._read(path))
                changed = 0
                for sid, value in list(sessions.items()):
                    if value in names:
                        changed += 1
                        if names[value] is None:
                            del sessions[sid]
                        else:
                            sessions[sid] = names[value]
                if changed:
                    self._write(path, sessions)
                return changed

    def carry(self, old_session_id: str, new_session_id: str) -> bool:
        """Copy a choice to the session that continues ``old_session_id`` (compression)."""
        if not old_session_id or not new_session_id or old_session_id == new_session_id:
            return False
        with self._lock:
            path = self._path()
            with self._file_lock(path):
                self._cache.pop(str(path), None)
                sessions = dict(self._read(path))
                value = sessions.get(old_session_id)
                if value is None or sessions.get(new_session_id) == value:
                    return False
                sessions[new_session_id] = value
                self._write(path, sessions)
                return True


OVERRIDE_FILE_NAME = "presets.yaml"


class PresetOverrides:
    """Presets saved from the desktop editor: ``<profile>/plugin-data/hermes-token-router/presets.yaml``.

    Lives outside the plugin folder, so plugin updates never overwrite it. When the
    file exists it replaces every preset setting in config.yaml; deleting it (the
    editor's "Use config.yaml") goes back to config.yaml.
    """

    def __init__(self, data_dir_fn: Callable[[], Path] = default_data_dir):
        self._data_dir_fn = data_dir_fn
        self._lock = threading.Lock()

    def path(self) -> Path:
        return Path(self._data_dir_fn()) / OVERRIDE_FILE_NAME

    def key(self) -> Any:
        try:
            st = self.path().stat()
        except FileNotFoundError:
            return None
        return (str(self.path()), st.st_mtime_ns, st.st_size)

    def load(self) -> dict | None:
        path = self.path()
        if not path.exists():
            return None
        try:
            import yaml

            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - a broken file falls back to config.yaml
            logger.warning("%s: unreadable %s, using config.yaml presets: %s", PLUGIN_DATA_NAME, path, exc)
            return None
        return data if isinstance(data, dict) else None

    def save(self, data: dict) -> None:
        import yaml

        path = self.path()
        with self._lock, _FileLock(path.with_name(path.name + ".lock")):
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".presets-yaml-", dir=str(path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write("# Tool presets saved from the Hermes desktop editor.\n")
                    fh.write("# Replaces the presets in the router's config.yaml while this file exists.\n")
                    yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
                os.replace(tmp, path)
            except BaseException:
                with _suppress():
                    os.unlink(tmp)
                raise

    def clear(self) -> bool:
        with self._lock:
            try:
                self.path().unlink()
                return True
            except FileNotFoundError:
                return False


class _FileLock:
    def __init__(self, path: Path):
        self._path = path
        self._fh = None

    def __enter__(self):
        if fcntl is not None:
            self._fh = open(self._path, "a+")  # held for the with-block
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if self._fh is not None:
            with _suppress():
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            self._fh.close()
            self._fh = None
        return False


class _suppress:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return True


# ------------------------------------------------------------ request filter


def _tool_item_name(item: Any) -> str | None:
    if not isinstance(item, dict):
        return None
    fn = item.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    if isinstance(item.get("name"), str):
        return item["name"]
    return None


def _forced_tool_name(tool_choice: Any) -> str | None:
    if isinstance(tool_choice, dict):
        tool = tool_choice.get("tool")  # Bedrock Converse toolChoice
        if isinstance(tool, dict) and isinstance(tool.get("name"), str):
            return tool["name"]
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return fn["name"]
        if isinstance(tool_choice.get("name"), str):
            return tool_choice["name"]
    return None


def _filter_list(
    items: list[Any], keep: Callable[[str], bool]
) -> tuple[list[Any], int, bool]:
    """Filter a provider tools list. Returns (kept, removed_count, moved_cache_marker)."""
    kept: list[Any] = []
    removed = 0
    lost_marker: Any = None
    for item in items:
        # Gemini-style {"function_declarations": [...]} groups.
        if isinstance(item, dict) and isinstance(item.get("function_declarations"), list):
            inner = [d for d in item["function_declarations"] if keep(_tool_item_name(d) or "")]
            removed += len(item["function_declarations"]) - len(inner)
            if inner:
                kept.append({**item, "function_declarations": inner})
            continue
        name = _tool_item_name(item)
        if name is None or keep(name):
            kept.append(item)
            continue
        removed += 1
        if isinstance(item, dict) and "cache_control" in item:
            lost_marker = item["cache_control"]
    moved = False
    last = kept[-1] if kept else None
    if lost_marker is not None and isinstance(last, dict) and "cache_control" not in last:
        kept[-1] = {**last, "cache_control": lost_marker}
        moved = True
    return kept, removed, moved


_TOOL_HISTORY_KEYS = frozenset({"tool_calls", "tool_call_id", "toolUse", "toolResult"})
_TOOL_HISTORY_TYPES = frozenset({
    "tool_use", "tool_result", "function_call", "function_call_output",
    "custom_tool_call", "custom_tool_call_output", "local_shell_call", "local_shell_call_output",
    "computer_call", "computer_call_output", "mcp_call", "mcp_list_tools", "mcp_approval_request",
})


def _history_has_tool_traffic(request: dict[str, Any]) -> bool:
    """True when earlier tool calls/results are in the conversation (some providers then require tools)."""
    for key in ("messages", "input", "contents"):
        items = request.get(key)
        if not isinstance(items, list):
            continue
        for msg in items:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "tool" or msg.get("type") in _TOOL_HISTORY_TYPES:
                return True
            if any(msg.get(k) for k in _TOOL_HISTORY_KEYS):
                return True
            content = msg.get("content") or msg.get("parts")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and (
                        block.get("type") in _TOOL_HISTORY_TYPES
                        or any(k in block for k in ("toolUse", "toolResult", "functionCall", "functionResponse"))
                    ):
                        return True
    return False


def _drop_all_tools(request: dict[str, Any], removed: int) -> tuple[dict[str, Any] | None, str]:
    """Every tool is outside the preset: send none, unless the history needs a tools list."""
    if _history_has_tool_traffic(request):
        return None, (
            f"all {removed} tool(s) are outside the preset but the history has tool calls; "
            "left unchanged (calls are still blocked)"
        )
    new_request = {k: v for k, v in request.items() if k not in ("tools", "tool_choice", "parallel_tool_calls", "toolConfig")}
    return new_request, f"removed all {removed} tool(s)"


def is_first_turn(request: dict[str, Any]) -> bool:
    """True when the request carries exactly one user message and no tool traffic yet."""
    if _history_has_tool_traffic(request):
        return False
    for key in ("messages", "input", "contents"):
        items = request.get(key)
        if isinstance(items, list):
            users = [m for m in items if isinstance(m, dict) and m.get("role") == "user"]
            return len(users) == 1
    return False


def _bedrock_name(item: Any) -> str | None:
    spec = item.get("toolSpec") if isinstance(item, dict) else None
    return spec.get("name") if isinstance(spec, dict) and isinstance(spec.get("name"), str) else None


# Anthropic subscription (OAuth) requests carry tools under wire names: ``mcp__<name>``, with
# two aliases (agent/anthropic_adapter.py _OAUTH_TOOL_NAME_ALIASES). Map them back so the
# preset recognises them; Hermes reverses the same mapping for the model's calls.
_WIRE_PREFIX = "mcp__"
_WIRE_ALIASES = {"chat_history_lookup": "session_search", "context_notes": "memory"}


def hermes_tool_name(name: str, is_registered: Callable[[str], bool]) -> str:
    """The registered Hermes name behind a provider tool name (itself when unknown)."""
    if not name or is_registered(name) or not name.startswith(_WIRE_PREFIX):
        return name
    bare = name[len(_WIRE_PREFIX):]
    for candidate in (_WIRE_ALIASES.get(bare), bare, "mcp_" + bare, name):
        if candidate and is_registered(candidate):
            return candidate
    return name


def filter_request(
    request: dict[str, Any],
    allowed: set[str],
    is_registered: Callable[[str], bool],
    excluded: Iterable[str] = (),
) -> tuple[dict[str, Any] | None, str]:
    """Return (new_request, note) or (None, reason) when the request stays as it is.

    Registered Hermes tools outside ``allowed`` and any name in ``excluded`` are
    removed; other names the router does not recognise (provider server tools,
    renamed bridge tools, connectors) are kept. Never sends an empty tools list: when
    nothing is left the tools are dropped, unless earlier tool calls in the history
    make some providers require a tools list (then the request is left as it is and
    the ``pre_tool_call`` guard still blocks the calls).
    Handles ``tools`` (chat completions, Anthropic, Responses, Gemini groups) and
    Bedrock Converse ``toolConfig.tools`` (``cachePoint`` entries kept).
    """
    excluded = set(excluded)

    def keep(wire: str) -> bool:
        name = hermes_tool_name(wire, is_registered)
        if name in excluded or wire in excluded:
            return False
        return name in allowed or not is_registered(name)

    tool_config = request.get("toolConfig")
    forced = _forced_tool_name(request.get("tool_choice")) or (
        _forced_tool_name(tool_config.get("toolChoice")) if isinstance(tool_config, dict) else None
    )
    if forced and not keep(forced):
        return None, f"request forces tool '{forced}' outside the preset; left unchanged"

    tools = request.get("tools")
    if isinstance(tools, list) and tools:
        kept, removed, _moved = _filter_list(tools, keep)
        if removed == 0:
            return None, "nothing to remove"
        if not kept:
            return _drop_all_tools(request, removed)
        new_request = dict(request)
        new_request["tools"] = kept
        return new_request, f"removed {removed} tool(s)"

    bedrock = tool_config.get("tools") if isinstance(tool_config, dict) else None
    if isinstance(bedrock, list) and bedrock:
        kept = [t for t in bedrock if _bedrock_name(t) is None or keep(_bedrock_name(t))]
        removed = len(bedrock) - len(kept)
        if removed == 0:
            return None, "nothing to remove"
        if not any(_bedrock_name(t) for t in kept):
            return _drop_all_tools(request, removed)
        new_request = dict(request)
        new_request["toolConfig"] = {**tool_config, "tools": kept}
        return new_request, f"removed {removed} tool(s)"
    return None, "no tools in request"


# ------------------------------------------------------------------- runtime


class PresetRuntime:
    """Glue between Hermes hooks and the pieces above (one per plugin load)."""

    def __init__(
        self,
        load_cfg: Callable[[], dict],
        profile_name: Callable[[], str],
        kill_switch_off: Callable[[], bool],
        store: SessionPresets | None = None,
        resolver_fn: Callable[[], Resolver] = live_resolver,
        cfg_cache_key: Callable[[], Any] | None = None,
        overrides: PresetOverrides | None = None,
        describe_toolset: Callable[[str], str] | None = None,
    ):
        self._load_cfg = load_cfg
        self._profile_name = profile_name
        self._kill_switch_off = kill_switch_off
        self.store = store or SessionPresets()
        self._resolver_fn = resolver_fn
        self._cfg_cache_key = cfg_cache_key
        self.overrides = overrides or PresetOverrides(self.store._data_dir_fn)
        self._describe_toolset = describe_toolset or (lambda name: "")
        self._lock = threading.Lock()
        # session_id -> preset name in force at its last model request ("" = none)
        self._effective: OrderedDict[str, str] = OrderedDict()
        # subagent child session -> parent session (children inherit the parent's preset)
        self._children: OrderedDict[str, str] = OrderedDict()
        self._platforms: OrderedDict[str, str] = OrderedDict()
        self._cfg_cache: dict[Any, PresetConfig] = {}
        self._allowed_cache: dict[Any, tuple[float, set[str], list[str]]] = {}

    # -- helpers
    def config(self) -> PresetConfig:
        profile = self._profile_name()
        key = None
        if self._cfg_cache_key is not None:
            try:
                key = (profile, self._cfg_cache_key(), self.overrides.key())
            except Exception:  # noqa: BLE001
                key = None
        if key is not None and key in self._cfg_cache:
            return self._cfg_cache[key]
        cfg = load_preset_config(self._load_cfg(), profile, self.overrides.load())
        if key is not None:
            with self._lock:
                if len(self._cfg_cache) > 32:
                    self._cfg_cache.clear()
                self._cfg_cache[key] = cfg
        return cfg

    def _allowed(self, cfg: PresetConfig, name: str, resolver: Resolver) -> tuple[set[str], list[str]]:
        """Allowed tool names for a preset; cached briefly (plugins can add tools at runtime)."""
        body = cfg.presets[name]
        key = (self._profile_name(), name, tuple(body["toolsets"]), tuple(body["tools"]), tuple(body["exclude_tools"]),
               tuple(cfg.always_include))
        now = time.monotonic()
        hit = self._allowed_cache.get(key)
        if hit is not None and now - hit[0] < 5.0:
            return hit[1], hit[2]
        allowed, missing = resolver.allowed(cfg.presets[name], cfg.always_include)
        with self._lock:
            if len(self._allowed_cache) > 256:
                self._allowed_cache.clear()
            self._allowed_cache[key] = (now, allowed, missing)
        return allowed, missing

    def _remember(self, mapping: OrderedDict, key: str, value: Any) -> None:
        with self._lock:
            mapping[key] = value
            mapping.move_to_end(key)
            while len(mapping) > _MAX_TRACKED:
                mapping.popitem(last=False)

    def preset_for(
        self, session_id: str, platform: str = "", cfg: PresetConfig | None = None, _depth: int = 0
    ) -> str | None:
        """Preset name in force for a session, or None."""
        if not session_id or self._kill_switch_off():
            return None
        cfg = cfg or self.config()
        with self._lock:
            parent = self._children.get(session_id)
        if parent is not None:
            # A subagent runs under its parent's preset (delegate_task must not widen it).
            return self.preset_for(parent, cfg=cfg, _depth=_depth + 1) if _depth < 8 else None
        stored = self.store.get(session_id)
        if stored == OFF:
            return None
        if stored:
            return stored if stored in cfg.presets else None
        # The default preset is pinned to a chat at its first message (_claim_new_chat), so
        # changing the default never changes chats that already exist.
        return None

    def blocks(self, session_id: str, tool_name: str, platform: str = "") -> str | None:
        """Block message when the session's preset does not allow ``tool_name``, else None."""
        if not tool_name or not session_id or self._kill_switch_off():
            return None
        with self._lock:
            name = self._effective.get(session_id)
        if name is None:
            # No model request seen in this process yet: decide from state/config.
            name = self.preset_for(session_id, platform) or ""
        if not name:
            return None
        cfg = self.config()
        preset = cfg.presets.get(name)
        if preset is None:
            return None
        resolver = self._resolver_fn()
        if not resolver.is_restricted(tool_name, preset):
            return None
        allowed, _ = self._allowed(cfg, name, resolver)
        if tool_name in allowed and tool_name not in preset["exclude_tools"]:
            return None
        others = [
            other
            for other, body in cfg.presets.items()
            if other != name
            and tool_name not in body["exclude_tools"]
            and tool_name in self._allowed(cfg, other, resolver)[0]
        ]
        with self._lock:
            is_child = session_id in self._children
        who = "Report back that the user needs to" if is_child else "Ask the user to"
        if others:
            hint = f"{who} switch with " + " or ".join(f"/router preset {o}" for o in others)
        else:
            hint = f"No preset includes it; {who.lower()} turn presets off with /router preset off"
        return (
            f"'{tool_name}' is not in this chat's '{name}' tool preset, so it was not run. "
            f"{hint}. Do not try to work around this."
        )

    # -- hooks
    def _claim_new_chat(self, session_id: str, platform: str, request: dict[str, Any], cfg: PresetConfig) -> None:
        """Apply the default only if no session-specific command has won."""
        with self._lock:
            if session_id in self._children or session_id in self._effective:
                return
        if platform in NO_DEFAULT_PLATFORMS or self._kill_switch_off():
            return
        if self.store.get(session_id) is not None or not is_first_turn(request):
            return
        # Another process may have set the choice since the initial read.
        if cfg.default and self.store.update({session_id: cfg.default}, only_missing=True):
            logger.info("%s: default preset %s applied to new session=%s", PLUGIN_DATA_NAME, cfg.default, session_id)

    def llm_request_middleware(self, request: dict[str, Any] | None = None, **ctx: Any):
        session_id = str(ctx.get("session_id") or "")
        if not isinstance(request, dict) or not session_id:
            return None
        try:
            platform = str(ctx.get("platform") or "")
            if platform:
                self._remember(self._platforms, session_id, platform)
            cfg = self.config()
            self._claim_new_chat(session_id, platform, request, cfg)
            name = self.preset_for(session_id, platform, cfg)
            self._remember(self._effective, session_id, name or "")
            if not name:
                return None
            resolver = self._resolver_fn()
            allowed, _missing = self._allowed(cfg, name, resolver)
            new_request, note = filter_request(
                request, allowed, resolver.is_registered, cfg.presets[name]["exclude_tools"]
            )
        except Exception as exc:  # noqa: BLE001 - a preset problem must never break a turn
            logger.warning("%s: preset filter skipped: %s", PLUGIN_DATA_NAME, exc)
            return None
        if new_request is None:
            level = logging.INFO if "left unchanged" in note else logging.DEBUG
            logger.log(level, "%s: preset %s session=%s: %s", PLUGIN_DATA_NAME, name, session_id, note)
            return None
        logger.info("%s: preset %s session=%s %s", PLUGIN_DATA_NAME, name, session_id, note)
        return {"request": new_request, "source": PLUGIN_DATA_NAME, "reason": f"tool preset '{name}'"}

    def pre_tool_call(self, **kwargs: Any) -> dict[str, Any] | None:
        try:
            message = self.blocks(
                str(kwargs.get("session_id") or ""),
                str(kwargs.get("tool_name") or ""),
                str(kwargs.get("platform") or ""),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s: preset guard skipped: %s", PLUGIN_DATA_NAME, exc)
            return None
        return {"action": "block", "message": message} if message else None

    def on_subagent_start(self, **kwargs: Any) -> None:
        child = str(kwargs.get("child_session_id") or "")
        parent = str(kwargs.get("parent_session_id") or "")
        if child:
            self._remember(self._children, child, parent)

    def on_post_compaction(self, **kwargs: Any) -> None:
        old, new = str(kwargs.get("old_session_id") or ""), str(kwargs.get("session_id") or "")
        if not old or not new or old == new:
            return
        try:
            if self.store.carry(old, new):
                logger.info("%s: preset carried over compaction %s -> %s", PLUGIN_DATA_NAME, old, new)
            with self._lock:
                for mapping in (self._effective, self._children, self._platforms):
                    if old in mapping:
                        mapping[new] = mapping[old]
                # running subagents of the compacted chat follow it to its new id
                for child, parent in list(self._children.items()):
                    if parent == old:
                        self._children[child] = new
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: preset carry-over failed: %s", PLUGIN_DATA_NAME, exc)

    def on_session_delete(self, **kwargs: Any) -> None:
        ids = {str(kwargs.get("session_id") or "")}
        extra = kwargs.get("deleted_ids")
        if isinstance(extra, (list, tuple, set, frozenset)):
            ids |= {str(i) for i in extra if i}
        ids.discard("")
        if not ids:
            return
        try:
            self.store.update({i: None for i in ids})
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s: preset cleanup skipped: %s", PLUGIN_DATA_NAME, exc)
        with self._lock:
            for i in ids:
                for mapping in (self._effective, self._children, self._platforms):
                    mapping.pop(i, None)

    # -- desktop picker (plugin RPC: plugin.<id>.preset.state / preset.set)
    def state(self, session_id: str = "") -> dict[str, Any]:
        """Picker state for one chat (``session_id`` empty = a new chat not started yet)."""
        cfg = self.config()
        off = self._kill_switch_off()
        current = None if off or not session_id else self.preset_for(session_id, cfg=cfg)
        return {
            "available": not off,
            "session_id": session_id or None,
            "current": current,
            "default": cfg.default,
            "presets": [
                {"name": name, "description": body["description"]} for name, body in cfg.presets.items()
            ],
            "warnings": list(cfg.warnings),
        }

    def set_for_session(self, session_id: str, name: str) -> dict[str, Any]:
        """Never queue a choice for an unidentified future chat."""
        message = self.command(name, session_id=session_id)
        result = self.state(session_id)
        result["message"] = message
        result["ok"] = bool(session_id) and result["current"] == (None if name in {OFF, "none", "clear"} else name)
        return result

    # -- desktop editor (plugin RPC: preset.catalog / preset.save / preset.reset)
    HIDDEN_TOOLSETS = frozenset({"router_recovery"})

    def catalog(self) -> dict[str, Any]:
        """Everything the editor shows: presets, the profile's toolsets, where presets come from."""
        cfg = self.config()
        resolver = self._resolver_fn()
        toolsets = []
        for name in sorted(resolver.toolsets() - self.HIDDEN_TOOLSETS):
            tools = sorted(resolver.tools_for_toolset(name))
            if not tools:
                continue
            try:
                desc = self._describe_toolset(name) or ""
            except Exception:  # noqa: BLE001
                desc = ""
            toolsets.append({"name": name, "description": desc, "tools": tools})
        return {
            "available": not self._kill_switch_off(),
            "source": "editor" if self.overrides.key() is not None else "config",
            "presets": [
                {
                    "name": name,
                    "description": body["description"],
                    "toolsets": list(body["toolsets"]),
                    "tools": list(body["tools"]),
                    "exclude_tools": list(body["exclude_tools"]),
                }
                for name, body in cfg.presets.items()
            ],
            "default_preset": cfg.default,
            "always_include": list(cfg.always_include),
            "toolsets": toolsets,
            "warnings": list(cfg.warnings),
        }

    def save_presets(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and save the editor's presets; nothing is written when anything is wrong."""
        errors: list[str] = []
        items = payload.get("presets")
        if not isinstance(items, list):
            return {"ok": False, "errors": ["presets must be a list"]}
        block: dict[str, dict[str, Any]] = {}
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"preset {index + 1}: not a preset")
                continue
            name = str(item.get("name") or "").strip().lower()
            if not name:
                errors.append(f"preset {index + 1}: needs a name")
                continue
            if name in block:
                errors.append(f"'{name}' is used twice")
                continue
            entry: dict[str, Any] = {}
            desc = str(item.get("description") or "").strip()
            if desc:
                entry["description"] = desc
            for key in ("toolsets", "tools", "exclude_tools"):
                values = [str(v).strip() for v in (item.get(key) or []) if str(v).strip()]
                if values:
                    entry[key] = list(dict.fromkeys(values))
            block[name] = entry
        data: dict[str, Any] = {"presets": block}
        default = payload.get("default_preset")
        data["default_preset"] = str(default).strip().lower() if default else None
        always = payload.get("always_include")
        if isinstance(always, list):
            data["preset_always_include"] = [str(v).strip() for v in always if str(v).strip()]
        else:
            data["preset_always_include"] = list(self.config().always_include)
        candidate = load_preset_config({}, "", data)
        errors.extend(candidate.warnings)
        known = self._resolver_fn().toolsets()
        for name, body in block.items():
            unknown = [ts for ts in body.get("toolsets", []) if ts not in known]
            if unknown:
                errors.append(f"'{name}': unknown toolset(s) {', '.join(unknown)}")
        if errors:
            return {"ok": False, "errors": errors}
        renames = payload.get("renames") if isinstance(payload.get("renames"), dict) else {}
        remap: dict[str, str | None] = {}
        for old in [p["name"] for p in self.catalog()["presets"]]:
            new = str(renames.get(old) or "").strip().lower() or old
            if new != old or old not in block:
                remap[old] = new if new in block else None
        self.overrides.save(data)
        moved = self.store.remap(remap)
        with self._lock:
            self._cfg_cache.clear()
            self._allowed_cache.clear()
            for sid, value in list(self._effective.items()):
                if value in remap:
                    self._effective[sid] = remap[value] or ""
        result = self.catalog()
        result.update(ok=True, chats_updated=moved)
        return result

    def set_default(self, name: str) -> dict[str, Any]:
        """Make ``name`` (or ``off`` = none) the profile's default for new chats.

        Saved like the editor does, so the editor and the Tools button share one setting.
        """
        name = (name or "").strip().lower()
        cat = self.catalog()
        target = None if name in {OFF, "none", "clear", ""} else name
        if target and target not in {p["name"] for p in cat["presets"]}:
            return {"ok": False, "errors": [f"No preset named '{name}'."], **self.state("")}
        result = self.save_presets({
            "presets": cat["presets"],
            "default_preset": target,
            "always_include": cat["always_include"],
        })
        if result.get("ok"):
            result.update(self.state(""))
            result["message"] = (
                f"New chats in this profile start on '{target}'." if target else "New chats start with all tools."
            )
        return result

    def reset_presets(self) -> dict[str, Any]:
        """Forget the editor's presets and use config.yaml again."""
        removed = self.overrides.clear()
        with self._lock:
            self._cfg_cache.clear()
            self._allowed_cache.clear()
        result = self.catalog()
        result.update(ok=True, removed=removed)
        return result

    # -- /router preset
    def command(self, args: str, session_id: str = "") -> str:
        if self._kill_switch_off():
            return "Tool presets are off: HERMES_TOKEN_ROUTER_ENABLED is set to off for this process."
        cfg = self.config()
        arg = (args or "").strip().lower()
        if arg in {"", "list", "status"}:
            return self.describe(session_id, cfg)
        if not session_id:
            return (
                "This chat has no session yet. Send a first message, then run /router preset "
                f"{arg}. (Set default_preset in config.yaml to start every new chat on a preset.)"
            )
        if arg in {OFF, "none", "clear"}:
            # A default can be pinned between the command and the first model request.
            self.store.set(session_id, OFF)
            self._remember(self._effective, session_id, "")
            return "Tool preset off for this chat: it gets the full tool list from the next message."
        if arg not in cfg.presets:
            names = ", ".join(cfg.names()) or "none defined"
            return f"No preset named '{arg}'. Presets: {names}."
        self.store.set(session_id, arg)
        self._remember(self._effective, session_id, arg)
        allowed, missing = self._allowed(cfg, arg, self._resolver_fn())
        msg = f"This chat now uses the '{arg}' tool preset (up to {len(allowed)} tools) from the next message."
        if missing:
            msg += " Not available here, skipped: " + ", ".join(missing) + "."
        return msg

    def describe(self, session_id: str = "", cfg: PresetConfig | None = None) -> str:
        cfg = cfg or self.config()
        if not cfg.presets:
            text = "No tool presets defined. Add them under presets: in the router's config.yaml."
        else:
            current = self.preset_for(session_id, cfg=cfg) if session_id else None
            lines = [f"Tool preset for this chat: {current or 'none (full tool list)'}."]
            if cfg.default:
                lines.append(f"New chats start on: {cfg.default}.")
            lines.append("Presets:")
            for name, body in cfg.presets.items():
                mark = " (this chat)" if name == current else ""
                desc = f" - {body['description']}" if body["description"] else ""
                lines.append(f"  {name}{mark}{desc}")
            lines.append("Use /router preset <name> or /router preset off.")
            text = "\n".join(lines)
        if cfg.warnings:
            text += "\nConfig warnings: " + "; ".join(cfg.warnings)
        return text
