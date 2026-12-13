# Hermes Tool Router

> Part of the AtlasOmnia Hermes Agent toolset → [hermesagenttools.com/hermes-agent/](https://hermesagenttools.com/hermes-agent/)

Choose which tools Hermes sends to the model for each chat. Use your own presets, let the optional router narrow the list on the first turn, or combine both. **0.3.0 is experimental.**

> Test on a separate Hermes profile first. Do not install an experimental router directly on a primary profile.

## How it works

<p align="center">
  <img src="docs/tool-router-flow.svg" alt="In Desktop Tools, daily is pinned for new chats and coding is selected for this chat. All tools overrides the default. Optional first-turn routing can narrow the tool list further and recover allowed tools later." width="100%">
</p>

A **preset** sets the tool list for one chat. **Automatic routing** is optional: it uses the first prompt to narrow that list when confident. If a later turn needs a tool the preset allows, the router can bring it back. `/router off` stops automatic routing; `/router preset off` clears the preset for this chat.

## Tool presets: pick the tools for a chat

### Desktop walkthrough

In **Capabilities → Plugins**, rescan and enable the plugin and its **Desktop** component. Open a chat in a profile running the router.

**1. Choose tools for this chat.** Click **Tools** beside the model picker, then click **coding**. The checkmark moves from **All tools** to **coding**. On a fresh draft, wait for the preset command to finish before sending your first prompt.

<img src="docs/screenshots/choose.png" width="320" alt="Tools: all menu with All tools checked. The coding row includes terminal, files and code.">

**2. Set a different default for new chats.** Reopen **Tools** and click the pin to the right of **daily**. The pin marks the profile default; the checkmark still shows **coding** for this chat. Pin **All tools** to clear the default, or click the **All tools** row to clear just this chat’s preset. Neither action turns off automatic routing.

<img src="docs/screenshots/pin.png" width="320" alt="The daily row is pinned and marked default, while coding is checked and the button reads Tools: coding.">

**3. Customize a preset.** Click **Edit presets…**, select **daily** or **New preset**, then check the toolsets you want. For example, keep **cronjob** checked for reminders. Click **Save**. Changes apply from the next message.

<img src="docs/screenshots/edit.png" width="612" alt="Tool presets editor showing daily, Start new chats on this preset checked, cronjob selected and the Save button at the bottom right.">

*Captured with the plugin and Hermes Desktop components in an isolated demo profile. Available toolsets vary by installation.*

### Slash commands

Use these commands instead of the picker on older desktops or in the CLI:

```text
/router preset            # list presets and show this chat’s choice
/router preset coding     # use coding in this chat
/router preset off        # remove this chat’s preset
```

### Preset configuration

The editor saves to `<profile>/plugin-data/hermes-token-router/presets.yaml`. This file overrides preset settings in `config.yaml` and survives plugin updates. Renaming a preset moves its chats to the new name. Deleting one removes that preset from its chats. **Use config.yaml** deletes the editor’s override file.

Presets are yours to name and fill in, in the plugin's config.yaml (the shipped `daily`, `research` and `coding` are examples to rename, edit or delete):

```yaml
global:
  presets:
    daily:
      description: Everyday chat - web, reminders, looking at images
      toolsets: [web, vision, cronjob, session_search]
    coding:
      toolsets: [terminal, file, code_execution, web, delegation, session_search]
      tools: []            # optional single tools to add
      exclude_tools: []    # optional tools to drop (also works for connector/MCP tool names)
  default_preset: null     # or a preset name: every new chat starts on it
  preset_always_include: [clarify, memory, skills, todo]
```

Names start with a letter or digit and use `a-z`, `0-9`, `-` and `_` (up to 32 characters). `off`, `none`, `clear`, `list` and `status` are reserved. A profile can override `presets`, `default_preset` and `preset_always_include` under `profiles.<name>`; `hermes tools` lists your toolset names.

- **Per chat, and it sticks.** The choice is saved with the chat (`<profile>/plugin-data/hermes-token-router/presets-state.json`), survives restarts and follows the chat through context compression. Other chats are not affected.
- **Tool-call checks.** A call to a tool outside the preset is blocked and the model is told which preset has it (for example "Ask the user to switch with /router preset coding"), so it can ask you. Subagents started with `delegate_task` run under the same preset (and are told to report back rather than ask you), and the router's automatic recovery never re-adds a tool the preset blocks.
- **Works without automatic routing.** Presets apply even with routing `enabled: false`; with routing on, routing works inside the preset. `HERMES_TOKEN_ROUTER_ENABLED=0` turns presets off too.
- **Cache friendly.** Filtering preserves tool order. Switching presets or expanding a routed toolset can invalidate a prompt cache.
- **Skills are untouched.** The skills list in the system prompt stays as it is; `skills` is in `preset_always_include` so the model can still open them.

Limits:

- Presets reduce prompt size, not permissions. They rely on Hermes request middleware and pre-tool hooks; errors can leave a request or call unfiltered. Use host permissions for access control.

- A preset governs Hermes-registered tools and any name you list in `exclude_tools`. Tools Hermes does not register itself (provider server tools, connector tools reached through `tool_call`) stay available unless you exclude them by name.
- With Hermes tool search active, the `tool_search` catalog can still list tools outside the preset; calling them is blocked.
- `code_execution` (and `terminal`) can run arbitrary commands, so a preset that includes them is not a sandbox.
- New chats from `/new`, a branched chat and cron runs do not inherit a chat's preset; they start on `default_preset` (cron runs never do). One-shot `hermes -z` runs cannot take slash commands; use `default_preset`.
- With automatic routing on and the chat narrowed to fewer tools, a call to a tool outside both is rejected by Hermes as "does not exist in this session" before the preset guard runs, so the model sees the available tools but not the switch hint.
- If every tool in a request is outside the preset, no tools are sent. Once the chat already has tool calls in its history, some providers require a tools list, so that request is sent unfiltered (logged at INFO); calls are still blocked.
- Tools a provider override adds through `extra_body.tools` are not filtered.
- If another plugin also rewrites the model request (`llm_request` middleware), Hermes keeps the last plugin's version, which can undo the tool filtering (calls stay blocked). No bundled plugin does this today.

Measured on a fresh Hermes install (default CLI tools, a fake model server recording the real requests; tokens estimated at 4 characters each):

| Chat | Tools sent | Tool definitions | Est. tokens |
|---|---|---|---|
| No preset | 18 | 31,781 chars | ~7,900 |
| `coding` | 16 | 27,658 chars | ~6,900 |
| `daily` | 10 | 13,314 chars | ~3,300 (-58%) |

Savings vary with enabled tools, presets and the provider. These are request sizes, not a measurement with a local model.

## Recommended: add a fast OpenRouter classifier

The router works without an API key, but deterministic rules cannot recognize every request. When a request is ambiguous, the safe fallback is to send the entire tool catalog to the main model. That preserves capability but gives up much of the speed and token benefit.

> **For the best routing quality and responsiveness, connect a fast OpenRouter classifier.** For ambiguous first-turn requests, model classification is typically more accurate than deterministic-only routing: it can recognize intent that rules miss, select a smaller and more relevant tool surface, and help the main model choose the correct tools. Avoiding full-catalog fallbacks often reduces first-response latency and input-token cost.

OpenRouter is used only for the small first-turn classification request; it does not replace your main Hermes model. The router still fails open to the complete toolset if the classifier is unavailable, slow, malformed, or below the confidence threshold.

### OpenRouter quick setup

1. Create an [OpenRouter API key](https://openrouter.ai/settings/keys).
2. Add it to the environment used by Hermes:

   ```bash
   export OPENROUTER_API_KEY="your-openrouter-api-key"
   ```

3. Enable model-driven routing in `config.yaml`:

   ```yaml
   global:
     deterministic_rules_enabled: false
     confidence_threshold: 0.90
     router_hard_timeout_ms: 2000
     fail_open: true
     classifier:
       enabled: true
       provider: openrouter
       model: google/gemini-3.5-flash-lite
   ```

`google/gemini-3.5-flash-lite` is a verified low-latency example for this bounded JSON classification task. Model speed and behavior change over time, so benchmark the exact model and timeout before a production rollout. If you prefer rule-first routing, leave `deterministic_rules_enabled: true`; OpenRouter will then be used only when the deterministic policy returns no decision.

The classifier adds one short network request, so it is not a universal latency guarantee. The gain comes when better routing avoids sending a much larger tool schema to the main model.

## Automatic routing design

- **First-turn routing:** deterministic intent classification narrows the live tool surface before the first provider request through stock Hermes hooks.
- **Session-sticky surface:** later turns reuse the initial surface instead of reclassifying and shrinking it.
- **Monotonic recovery:** requested toolsets are added permanently for the session.
- **Fail open:** uncertainty, invalid classifier output, missing confidence, timeout, registry mismatch, or unsupported runtime keeps the full tool surface. Protected definitions additionally remain bounded by the immutable host-admission envelope; invalid policy denies new additions rather than broadening.
- **Optional classifier:** external model routing is disabled by default. Deterministic misses fall back immediately with no network call.
- **Dynamic recovery:** `request_toolset` is generated from the live toolset registry and can request multiple toolsets. The registry is used for ordinary compatibility and discoverability only; protected definitions are recovered exclusively from the exact per-agent/session envelope.
- **Hermes tool search:** when Hermes defers tools behind its `tool_search`/`tool_describe`/`tool_call` bridge, narrowing keeps the bridge and keeps the bridge-only toolsets enabled, so deferred tools stay reachable; the catalog tells the model to search there. Protected capability stays inside the envelope: a fully deferred protected toolset is not re-enabled (unreachable while narrowed), and a `pre_tool_call` guard blocks any uncaptured tool of a protected toolset reached through `tool_call`. A toolset with some tools captured and others deferred is listed with its captured tools only; its deferred tools stay unreachable while narrowed (safe side).
- **Worker-thread hooks:** current Hermes runs `pre_llm_call` on a timeout worker thread. The agent is found by exact `session_id`: own stack, then the stored reference (re-validated), then other live threads (`agent` locals before `self`); two distinct matches are treated as ambiguous and nothing is bound. An explicit `agent` argument wins when its session matches.
- **Disabled means hands-off:** a disabled router never captures or restores a surface it did not narrow, so tools the host adds mid-session survive. If it narrowed earlier in the session and is then disabled, it restores the exact captured surface; the narrowed state (and the protected-tool guard) is cleared only when that restore succeeds, and a failed restore is retried on the next turn. Restores assign the captured `enabled_toolsets` exactly. Known limits: that one-time restore drops tools the host added while the session was narrowed; re-enabling later in the same session does not narrow again (the restored full surface is sticky).
- **Session end:** a narrowed session is restored at `on_session_end` and its routing state reset, so a reused agent object starts fresh. If the restore fails, the session keeps its admission, narrowed markers and agent reference: the protected-tool guard stays engaged, a narrowed surface is never recaptured as fresh authority, and a later session end or disabled turn retries the restore.
- **Skills stay reachable:** `skill_view` and `skills_list` are kept whenever the host captured them (not for a protected, unpinned skills toolset), because Hermes lists skills in the system prompt and tells the model to load them.
- **`request_toolset` results:** `reason` is the machine outcome (`READY`, `NO_AUTHORITY`, `UNRESOLVED_TOOL`, ...); the model's own justification is echoed as `request_reason`. Exact registered toolset names are matched before case folding.
- **Late hooks:** Hermes abandons (does not cancel) a timed-out hook. Every mutation a hook makes (route, fallback restore, admission binding, post-tool expansion, bookkeeping) is checked under a per-agent lock immediately before it is applied, and discarded if the session ended, the agent was reused for another session, the bound admission changed, or more than half of Hermes's normalized `plugins.hook_callback_timeout` (default 30 s, max 600 s; no limit when 0) has passed since the hook started. Slow work runs outside the lock, so session end never waits on a stalled hook.
- **Failed session-end restore:** in-flight hooks of that session are revoked, while the admission and guard stay in place and the restore is retried at the next session end or turn. If Hermes reuses the agent first, the router routes nothing for the new session and keeps guarding protected tools with the old policy. The quarantine is released only by restoring the old envelope, and that is attempted only while the agent still shows exactly the surface the router last committed (every definition and `enabled_toolsets`); any other change, including a partial addition, is treated as ambiguous and left untouched. A quarantine that does not clear logs one warning per session; the supported recovery is to discard that agent (a fresh agent is unaffected). Session-end teardown itself runs under the same fence and deadline, so an abandoned teardown never touches a reused agent. If a teardown expires before recording retirement, the still-bound admission of the old session is adopted as the quarantine on reuse, so the guard stays engaged.
- **Concurrent recovery:** expansions are prepared outside the lock against a surface revision and recomputed if another change landed first, so two recoveries never drop each other's tools.
- **Chinese requests:** clear Chinese action requests route deterministically; ambiguous or negated ones ("不要运行测试", "帮我看看这个") abstain and keep the full surface.
- **Guard limits:** the protected-tool guard resolves ownership through the Hermes registry; unregistered names (for example `connectors__*` connector batches, which are remote services rather than local toolsets) and registry lookup errors are allowed through.
- **Capability awareness:** after narrowing, the session's `request_toolset` carries a compact, deterministic capability catalog in its description: every toolset owning definitions in the admitted envelope (what the agent would have with the router off), each with a one-line description, plus an instruction to answer "what can you do?" from that catalog and load a toolset before use. When only part of a toolset was admitted, the entry names the admitted tools instead (`kanban (limited to: kanban_show)`) so a subset is not described as the whole toolset. Past 60 entries, names are still listed without descriptions; nothing is silently dropped. Size grows with the number of admitted toolsets: about 360 tokens for 18 toolsets and roughly 500 for 30, versus the full schema it replaces. It is an agent-local copy (the shared registry schema is unchanged), built once at the first route and kept byte-stable across sticky turns and recovery expansions. A fallback or disable that restores the exact captured surface also restores the captured `request_toolset` (or removes it), by design. Standalone questions about the assistant's own tools ("what can you do?", "list your tools") are classified as `capability_inquiry` and keep the small surface; anything that also carries a task keeps its normal routing. Yes/no questions such as "can you take screenshots?" are deliberately not special-cased (they are often polite requests); the catalog still answers them. If the host protects or pins `request_toolset`, its captured definition is left byte-exact and no catalog is added. Known limit: a toolset removed from the registry after capture can be listed but not loaded by name.

## Critical compatibility fact

First-turn token savings work through either an early Hermes surface hook or the stock `pre_llm_call` compatibility path. In current Hermes, `pre_llm_call` runs after the initial preflight estimate but before the actual provider request is assembled and before the loop's request-pressure estimate; mutating `agent.tools` there still reduces the transmitted tool schemas. The tradeoff is that the plugin must recover the live agent through compatibility logic unless Hermes passes it explicitly. Current Hermes runs `pre_llm_call` on a timeout worker thread; releases before #16 looked only at the calling thread's stack, found no agent there, and silently routed nothing. Upgrade if an installed copy shows no token savings.

Run diagnostics:

```bash
python diagnostics.py
```

Exit code `0` means a routing path is available before the provider request. Exit code `2` means the current runtime must not claim first-turn savings. The report separately states whether routing happens before the initial preflight estimate.

Automatic execution recovery uses Hermes's generic `tool_request` middleware. When the model emits a registry-known tool that was pruned, the middleware expands its owning toolset before normal validation and dispatch, then the original call continues through ordinary requirement checks and approvals. `request_toolset` remains the visible fallback.

### No Hermes core patch required

The tested implementation is plugin-only. Current Hermes already provides both extension points needed for provider-request reduction and automatic tool recovery. There is no router edit in Hermes core and no router entry in `apply-patches.sh`. An optional earlier hook could reduce internal preflight work, but it is not required for the measured request savings or successful tool execution.

See [docs/compatibility.md](docs/compatibility.md).

## Install on a test profile

From a Git checkout, with a fresh test profile and an empty plugin destination:

```bash
hermes profile create router-test --clone
mkdir -p ~/.hermes/profiles/router-test/plugins/hermes-token-router
git archive HEAD | tar -x -C ~/.hermes/profiles/router-test/plugins/hermes-token-router
```

Enable the plugin in the test profile, then set `profiles.router-test.enabled: true` in the plugin's `config.yaml`. Start a fresh session after configuration changes.

## Configuration

Automatic routing is disabled by default. Presets are available independently, with no preset selected by default. Important v2 settings:

```yaml
global:
  enabled: false
  floor_toolsets: []
  deterministic_rules_enabled: true
  confidence_threshold: 0.90
  fail_open: true
  classifier:
    enabled: false
```

The router does not read routing_scope, expansion_mode, or shrink_mid_session; first-turn routing, session stickiness, and monotonic recovery are fixed runtime behavior in v0.2, not user-configurable modes.

The classifier remains opt-in because network latency, model behavior, and cost vary by deployment. For users prioritizing routing quality and fewer full-tool fallbacks, the OpenRouter setup above is recommended. When the classifier is disabled, unresolved deterministic requests safely keep all tools. Direct DeepSeek is the default hosted classifier when no provider is selected; OpenRouter is used only when explicitly configured. A local OpenAI-compatible endpoint can be configured as:

```yaml
classifier:
  enabled: true
  provider: custom
  model: router-local
  base_url: http://127.0.0.1:1234/v1
  api_key_env: null  # or an environment-variable name when authentication is required
```

Reasoning-template local models (Qwen3-style templates, MiniCPM, DeepSeek-R1 distills on llama.cpp `--jinja`) can answer into `reasoning_content` and leave `content` empty, which fails the strict classifier contract open every turn. Pass per-request body fields to the classifier call:

```yaml
classifier:
  disable_thinking: true        # sugar for chat_template_kwargs: {enable_thinking: false}
  extra_body:                   # optional; merged on top, forwarded verbatim
    chat_template_kwargs: {enable_thinking: false}
```

Only set these for servers that accept them; an unknown field rejected by the provider fails open like any other classifier error.

### Profiles under a multiplexed gateway

Each turn resolves the router profile from the agent (`agent._profile_name` / `agent_identity`), then from the host's per-turn profile binding (the context-local `HERMES_HOME` override that gateway and desktop/`tui_gateway` backends set while serving a profile), and only then from `HERMES_PROFILE` / `HERMES_HOME`. A backend serving several profiles therefore applies each served profile's own `profiles:` entry instead of the launch profile's.

The plugin may be installed in the launch home and in a profile at the same time. `pyproject.toml` deliberately has no `[build-system]` table, so Hermes' dependency manager treats each copy as a metadata-only member with a per-home name; with one, both copies claimed the name `hermes-tool-router`, the dependency lock failed, and Hermes disabled the profile copy (`plugins.disabled`), leaving that profile's sessions unrouted. If an older copy was disabled this way, re-enable it with `hermes --profile <name> plugins enable hermes-token-router` after updating.

Since the plugin is no longer built into Hermes' dependency environment, it is not importable as the `hermes_token_router_plugin` entry point there. A profile that enables the router without its own `plugins/hermes-token-router` directory used to load it through that entry point and now reports `No module named 'hermes_token_router_plugin'`. Give such a profile a copy, or a symlink to the launch-home copy (`ln -s ~/.hermes/plugins/hermes-token-router ~/.hermes/profiles/<name>/plugins/`). Symlinks resolve to one dependency member, so they never collide. A `pip install` of this repository still provides the entry point.

### Diagnostics

Every committed surface logs one INFO line (`surface committed session=... profile=... predicted=... tools=... toolsets=...`). Set `global.debug_logging: true` to also write every bail-out reason to a rotating `router-debug.log` in the plugin directory (2 MB x 3); host logging is unchanged.

Keep plugin backups outside `plugins/`: a `plugins/<name>.bak-*` directory containing `plugin.yaml` is discovered as a separate live plugin and runs its hooks.

## Turning routing on and off

`/router` switches routing for the running Hermes process without a model call and without changing config.yaml:

- `/router off` stops routing; a session the router narrowed gets its full tool list back on the next turn.
- `/router on` routes sessions that have not been routed yet, from their next turn. A session that was restored to the full list stays full until it ends.
- `/router reset` follows config.yaml again; `/router status` shows the effective state and each source (config.yaml, environment, `/router`).

Precedence: `HERMES_TOKEN_ROUTER_ENABLED=0` is a kill switch that `/router on` cannot override; otherwise `/router` beats config.yaml. Turning a config-disabled profile on with `/router on` uses that profile's configured settings (floors, bypass thresholds, classifier). In a messaging gateway, the command is subject to Hermes's slash-command access policy (`allow_admin_from` / `user_allowed_commands`); without that policy any user who can message the gateway can switch routing for every session it serves. A route already in progress when `/router off` arrives may still commit; the next turn restores it.

It works in the interactive CLI, the desktop app / TUI and messaging gateways (Hermes dispatches plugin slash commands there before the model). It does **not** work in one-shot `hermes -z "..."` runs, which send the text to the model. The switch is per process: in a gateway or desktop process it applies to every session that process serves, and a restart returns to config.yaml. For a permanent change edit `enabled` in config.yaml, set `HERMES_TOKEN_ROUTER_ENABLED=0` (forces off), or `hermes plugins disable hermes-token-router` (takes effect on restart).

## Development

```bash
python3 -m py_compile *.py tests/*.py benchmarks/*.py
python3 -m pytest
python3 benchmarks/run.py
python3 -m build
# Desktop tests (Node 24; no running Hermes app required)
deps=$(mktemp -d)
npm install --prefix "$deps" --ignore-scripts --no-save react@19.2.4 react-dom@19.2.4 jsdom@27.4.0
HERMES_DESKTOP_NODE_MODULES="$deps/node_modules" node --test desktop/plugin.test.mjs
```

The committed 506-record corpus is a synthetic regression suite. It validates deterministic contracts; it does not replace live full-tools-versus-routed E2E testing.

## Current measured schema reduction

Against the live 39-tool Hermes registry, Hermes's own rough request estimator measured:

- `web`: 18,627 → 490 tokens (**97.37% reduction**)
- `file,terminal`: 18,627 → 3,207 tokens (**82.78% reduction**)
- `browser,web`: 18,627 → 3,364 tokens (**81.94% reduction**)

See [`docs/baselines/v0.2-rc1.md`](docs/baselines/v0.2-rc1.md) for commands and caveats. These are estimator results, not provider billing receipts.

## Live test-profile A/B validation

A paired full-tools-versus-routed evaluation using `openai/gpt-5.4-mini` produced:

- **10/10** safe-core cases passed;
- **100%** required-toolset recall;
- **100%** exact route accuracy;
- **100%** tool-call success and answer accuracy;
- **61.60%** average reduction in actual first-provider-request tokens across the no-tool, terminal, and web pairs;
- **94.239983** autoresearch score.

The run used stock Hermes hooks and no core patch. See [`docs/live-evaluation-v0.2-rc1.md`](docs/live-evaluation-v0.2-rc1.md) for the corpus, methodology, commands, raw token counts, and scope limitations.

## Router on/off smoke test (2026-10-14)

A paired run after #16 on a cloned test profile, deterministic rules only, Claude Opus as the main model. Each prompt ran once with the router off and once on.

| | Router off | Router on | Change |
|---|---:|---:|---:|
| Starting prompt, average of 3 no-tool prompts | 29,185 tokens | 18,775 tokens | **−36%** |
| Read a file (2 calls) | 58,318 | 40,162 | −31% |
| Run a shell command (2 calls) | 59,379 | 40,123 | −32% |
| Web search (2 calls off, 3 on) | 62,286 | 62,268 | 0% |
| List scheduled jobs (3 calls off, 2 on) | 96,786 | 42,324 | −56% |
| **All seven tasks** | **364,325** | **241,203** | **−34%** |

On a larger profile with more toolsets and integrations, the same "What can you do?" starting prompt went from 58,608 to 24,813 tokens (−58%). Answers were equivalent in every pair. Figures are provider-reported input tokens (fresh + cache read + cache write) summed over the whole task; they are token counts, not cost, from one run per prompt. Details and caveats: [`docs/smoke-test-2026-10-14.md`](docs/smoke-test-2026-10-14.md).

## Current release gates

A stable release must demonstrate:

- at least 70% median first-turn schema-token reduction;
- at least 99.5% required-toolset recall and 100% critical-class recall;
- no unrecovered registered-tool failures in E2E testing;
- no task-success regression against the full-tool baseline;
- cache-stable serialized tool schemas after routing or the last expansion.

No quantitative production claim should be made until a versioned live validation report satisfies those gates.

## First-run onboarding

A first-run onboarding skill ships with this repo: [`skills/hermes-tool-router-onboarding/SKILL.md`](skills/hermes-tool-router-onboarding/SKILL.md). On a fresh profile's first interaction, the agent should load it to explain what the router does, offer the optional classifier API key exactly once, and walk through verification. No API key is required — the router is fully functional with deterministic rules and fail-open behavior out of the box; the classifier is strictly optional, opt-in, confidence-gated, and fail-open.

## Rev 6 host-admission and recovery contract

The standalone router preserves Hermes's final authorization role while enforcing a local no-broadening rule for protected definitions. A protected ceiling is the exact protected surface admitted by the host for one agent/session. A pinned floor is the exact admitted subset that must remain visible. Every pin is protected, but direct-orchestrator protected tools remain optional unless explicitly pinned. Protected definitions retain their complete captured OpenAI schemas and original envelope order; they are never manufactured from the global registry.

Trusted admission metadata is accepted only from the `hermes_token_router_admission` hook keyword and `_hermes_token_router_admission` agent attribute. Its exact version-1 shape is:

```json
{
  "schema_version": 1,
  "protected_toolsets": ["..."],
  "pinned_tool_names": ["..."]
}
```

`MISSING/MISSING` is a valid empty-policy compatibility case. Explicit `None`, booleans, malformed/unknown keys, empty or whitespace-padded identifiers, duplicates, and conflicting channels are invalid. Identifiers are not normalized. The adapter builds one immutable ordered owner snapshot from untouched input, evaluates worker identity once, composes the policy, and binds one result to the agent-attached `RouterState`. Same-session calls reuse that result by identity; disable/re-enable retains it and session end clears it. The process-global legacy state is never capability authority.

A worker is recognized only when both `HERMES_KANBAN_TASK` is nonempty and Hermes reports a dispatcher-owned worker. Complete owner mapping pins every incoming definition owned by the worker toolset. Predicate, registry, or owner uncertainty is `SAFE_NO_PRUNE`. Direct orchestrators can use only their host-admitted protected subset. Specialists, delegated children, inherited non-dispatcher contexts, and cron do not gain worker authority from inherited environment. A valid explicit pin for a present owner-unmapped definition protects that exact name; absent siblings remain denied. No exact four-name policy is hard-coded.

When untouched host provenance is unavailable, an attachable valid-policy call is `NO_AUTHORITY`: it preserves the current surface, denies protected additions, and permits append-only ordinary compatibility. The first ordinary append persists an immutable contamination marker before assignment; later same-session callers may append ordinary definitions but can never capture or promote an envelope. Invalid policy is transient `NO_AUTHORITY_INVALID_POLICY`: it preserves all fields, denies every new addition, performs no owner/definition lookup, creates no clean marker, and retains an existing marker. An unattachable agent is installed-only; capture-invalid input permits no expansion.

Route, visible request, `tool_request` middleware, post-tool recovery, and fallback share deterministic admitted/denied/installed results. Mixed ordinary/protected requests may report ordinary additions plus explicit protected denial. Total protected denial is side-effect-free. Candidate validation precedes coordinated setters, and any partial-assignment failure restores the exact pre-call schemas, order, state fields, counters, fallback/retry markers, and lifecycle-slot identity. Retry is allowed only after exact admitted installation. The empty-message path binds admission before returning and performs no classifier, available-toolset, definition-retrieval, recovery-control, retry, or recapture work. Local synthetic tests are contract evidence only, not live runtime acceptance or production rollout.

## License

MIT.
