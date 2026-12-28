# Agent Spec JSON — Field Reference

An agent spec is a JSON file that describes how agentknit should connect to a model, dispatch tools, and enforce usage limits.  Files are conventionally named `agent_spec_<identifier>.json` and are produced by [llmprobe](https://github.com/monperrus/llmprobe) or written by hand.

---

## Top-level fields

### Identity

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | yes | Model identifier sent to the API (e.g. `"qwen/qwen3-8b"`).  For a subprocess backend this may be the path to the binary, but prefer putting the `run://` URI in `endpoint` and keeping a real model name here — see below. |
| `endpoint` | string | no | Base URL of the OpenAI-compatible API (default: OpenRouter).  Use a `run://` URI (e.g. `"run:///path/to/binary"`) to invoke a local subprocess instead of an HTTP endpoint. |
| `status` | string | no | Informational label (e.g. `"default"`, `"experimental"`).  Not used by the runtime. |
| `comment` | string | no | Human-readable note.  Shown as the error message when `disabled` is `true`. |
| `disabled` | boolean | no | If `true`, the agent refuses to start and raises `AgentSpecDisabledError`. |
| `command` | array of strings | no | Argument vector for a `run://` backend, e.g. `["my-shim", "--model", "grok-4.6"]`.  Lets a spec parameterise its subprocess instead of the launcher exporting a process-wide environment variable.  Defaults to the bare path from the `run://` URI. |
| `command_env` | object | no | Extra environment variables for a `run://` child process only; `os.environ` is left untouched. |
| `command_timeout` | number | no | Seconds one completion may take (default 300). Bounds a `run://` subprocess and, for an HTTP endpoint, the model time of one response: time spent waiting for the provider (a 429 or quota window) is added on top, and a retry is dropped when its delay no longer fits what is left. The cap also bounds the wait for the provider's first byte, which the client `request_timeout` (per socket read, default 300) does not: a provider that answers nothing is stopped at the cap. When the cap is hit, the turn ends with an error that reports the retries, the provider waits and the text received so far, and says to retry with `/c` or to raise this value; when the spec was loaded from a file, the error names that file as the one to edit. |

A `run://` backend accepts the URI in **either** `model` or `endpoint`, and the
choice decides the session's identity:

```jsonc
// path becomes the identity: status line and logs read
// "_home_user_bin_my-shim.py", and the real model appears nowhere
{"model": "run:///home/user/bin/my-shim.py"}

// preferred: the model names itself, the endpoint carries the transport
{"model": "composer-2.5", "endpoint": "run:///home/user/bin/my-shim.py"}
```

The second form keeps `Model: composer-2.5` in the header and files logs and
session snapshots under `composer-2.5/`. Combine it with `command` to pass the
model on to the subprocess:

```jsonc
{
  "model": "composer-2.5",
  "endpoint": "run:///home/user/bin/my-shim.py",
  "command": ["/home/user/bin/my-shim.py", "--model", "composer-2.5"]
}
```

### Tool schema

| Field | Type | Required | Description |
|---|---|---|---|
| `tool_specs` | array | yes | OpenAI-compatible tool definitions — the list of `{"type": "function", "function": {...}}` objects sent to the model.  Entries of type `"custom"` (custom/freeform tools, see [Custom tool calls](#custom-tool-calls)) are forwarded verbatim. |
| `tools` | array of strings | no | Ordered list of Python function names from `tool_library.TOOL_LIBRARY`. Each entry is paired with the tool spec at the same index. |
| `tool_dispatch` | object | no | Legacy explicit dispatch mapping (see [Tool dispatch](#tool-dispatch) below).  Prefer `tools` for new specs. |
| `aliases` | object | no | Maps alias names to canonical tool names already present in `tool_dispatch`.  Both the tool schema and dispatch table are expanded at session start so aliases behave identically to the original tool. |

### Behaviour

| Field | Type | Required | Description |
|---|---|---|---|
| `behaviour` | object | no | Agent behaviour knobs (see [Behaviour object](#behaviour-object)). |
| `options` | array of strings | no | Extra feature flags (see [Options](#options)). |
| `max_output_tokens` | integer | no | Override the default `max_tokens` value sent with every API request. |
| `reports_prompt_tokens` | boolean | no | Set `false` when the backend never reports an input token count (some non-OpenAI protocols carry none).  Prefix caching is then unverifiable rather than broken: strict cache proof stands down with a one-off `cache_unmeasurable` event instead of aborting, and stays armed for every other provider.  Prefer this over `--no-strict-cache-proof`, which disables the check wholesale. |
| `reports_cache_on_hit_only` | boolean | no | Set `true` when the backend sends its cache fields only on a cache hit and omits them on a miss (e.g. Kimi).  A response without them then counts as 0 cached tokens instead of missing accounting: a first call that misses does not abort, and later misses still emit `cache_proof_missing`. |
| `context_window` | integer | no | Declared context window size of the model in tokens.  The default denominator for the token-awareness countdown (see [Token awareness](#token-awareness)) and the base of the default compaction trigger: a spec that names no `compaction_trigger_tokens` compacts at 80 % of this window (`400,000` when the spec names no window either, so `320,000`).  A spec for an endpoint whose real window is smaller than `400,000` must declare it, or compaction waits for the provider's rejection.  Also settable via the `--context-window N` CLI flag, applied on top of the loaded spec (works with `run://` models without a spec file). |

### Token awareness

Model-facing token awareness (see [Token Awareness in Coding Agents](https://www.monperrus.net/martin/token-awareness)): the *true* token count, injected into the model's own context so it can pace itself and checkpoint before compaction.  Three injections, all derived exclusively from the server-reported `usage.prompt_tokens` — never padded or fabricated:

1. Session start: the system prompt gains `<budget:token_budget>{budget}</budget:token_budget>` plus a capacity-framed persistence instruction ("when it fills, agentknit automatically compacts … this is normal operation, not a deadline").
2. After every Nth LLM call (default every call), the next tool-result message is suffixed with `<system_warning>Token usage: {prompt}/{budget}; {remaining} remaining</system_warning>` — Claude-API semantics, without creating extra messages.  Turns that end with a plain-text reply get nothing.
3. When `remaining` crosses below `token_awareness_reminder_tokens` (edge-triggered), a `<context_window_reminder>` checkpoint protocol is appended once: write progress notes, keep working, compaction is normal.  It re-arms after remaining rises back above the threshold (post-compaction, the countdown re-opens naturally). A text-only reply that arrives while that reminder is unanswered is the notes, not a final answer: the turn does not end there. The notes stay in the history, a `checkpoint_notes` event (`text`) is emitted, and one user message asks the model to continue. A second text-only reply ends the turn as a normal final answer, so this cannot loop.

| Field | Type | Required | Description |
|---|---|---|---|
| `token_awareness_enabled` | boolean | no | Master switch (default `true`).  When `false` none of the three injections happens. |
| `token_awareness_budget_tokens` | integer | no | Countdown denominator declared in the system prompt.  Resolution order: explicit value → `context_window` → `compaction_trigger_tokens` (80 % of the context window by default, `320,000` for a spec that declares neither) — always a true, operative number. |
| `token_awareness_reminder_tokens` | integer | no | Remaining-tokens threshold that fires the checkpoint reminder (default `6144`, matching Codex's `reminder_threshold_tokens`). |
| `token_awareness_update_every` | integer | no | Inject the countdown every Nth LLM call (default `1`). |

All four are also accepted as keyword arguments to `init_session` / `run_task` / `run`.  A `token_budget` event (`used`, `budget`, `remaining`, `below_reminder_threshold`) is emitted alongside `usage`, and usage log records gain `token_budget_remaining`.

### Time awareness

Model-facing time awareness: *measured* wall-clock readings injected into the model's own context, so it works from a lived distribution of how long things take in this repo on this machine instead of a trained-on prior about how long they take for humans.  Two injections, both from real clock readings — never estimated:

1. Every turn opens with a timing line suffixed onto the submitted prompt: `<session_time>session elapsed: 14m22s · last tool: 340ms · wall since your previous message: 1m31s</session_time>`.  Readings that don't exist yet (first turn) say `n/a` rather than inventing a number.  "Your previous message" is the model's own last reply, so the third number is how long the human took to answer.
2. Every tool result is stamped with the measured span of the call that produced it: `<tool_time start="2026-09-16T14:22:31.120+02:00" end="2026-09-16T14:22:31.460+02:00" duration="340ms" />`.  This covers every tool, `exec_shell` included — no per-tool wrapping needed.  A call that never ran (malformed arguments, hook denial) gets no stamp.

The system prompt gains a paragraph explaining both markers, framed like the token countdown: time is information, not pressure — nothing expires, and a long elapsed time is never a reason to rush or stop early.

| Field | Type | Required | Description |
|---|---|---|---|
| `time_awareness_enabled` | boolean | no | Master switch (default `true`).  When `false` neither injection happens and the system prompt says nothing about timing. |
| `time_awareness_tool_timestamps` | boolean | no | Stamp tool results with `<tool_time …>` (default `true`).  Turning it off keeps the per-turn timing line. |

Both are also accepted as keyword arguments to `init_session`.  The `tool_result` event and its log record gain `started_at`, `ended_at` and `duration_ms`, so a journal replays the session's real timing distribution.  "Session elapsed" is anchored on `session_start_ts` and survives a resume: a session resumed a day later reports itself as a day old, because it is.

### Situational awareness

All six senses from [Situational Awareness for Coding Agents](https://www.monperrus.net/martin/situational-awareness-coding-agents), in article order — user, system, git, time, token, change:

- **user** — the user dossier layer (`~/.claude/CLAUDE.md`) and the identity line in the environment block.
- **system** — the environment block lines (working directory, OS, CPU/RAM, date, scratchpad, model, harness).
- **git** — the git status block in the environment block.
- **time** — the two injections described in [Time awareness](#time-awareness).
- **token** — the three injections described in [Token awareness](#token-awareness).
- **change** — a `<ground_moved>` note opening the next turn when the repository moved between turns: files this session read or wrote through its tools changed on disk outside those tool calls, or the git state (branch, HEAD, working tree) changed.  Provenance is honest: a listed file demonstrably changed outside the session's tool calls, but *who* wrote it cannot be determined from a stat — the note says so instead of guessing "user or linter".

At session start the console prints a one-line checklist per sense (`👤 user awareness: ✅`, …; `❌` when disabled), each sense leading with its emoji (👤 user, 💻 system, 🌿 git, 🕐 time, 🪙 token, 🔄 change), emitted as an `awareness_checklist` event (`status`: map of sense → bool).  A `ground_moved` event (`git_changed`, `files`) accompanies each note.

| Field | Type | Required | Description |
|---|---|---|---|
| `user_awareness_enabled` | boolean | no | Dossier + identity line (default `true`). |
| `system_awareness_enabled` | boolean | no | Environment block lines, minus the git block (default `true`). |
| `git_awareness_enabled` | boolean | no | Git status block inside the environment block (default `true`). |
| `time_awareness_enabled` | boolean | no | See [Time awareness](#time-awareness). |
| `token_awareness_enabled` | boolean | no | See [Token awareness](#token-awareness). |
| `change_awareness_enabled` | boolean | no | Per-turn `<ground_moved>` note (default `true`). |

All are also accepted as keyword arguments to `init_session` / `run_task` / `run` / `run_agent` / `run_repl`, and on the CLI as `--no-user-awareness`, `--no-system-awareness`, `--no-git-awareness`, `--no-time-awareness`, `--no-token-awareness`, `--no-change-awareness`.  Snapshot metadata records the six switches under `metadata.awareness`; change-awareness runtime state (git digest, per-file stat watch) is intentionally not snapshotted — a resumed session re-baselines on its first turn.

| `provider` | string | no | OpenRouter provider hint pinned for the session. |
| `provider_api_support` | object | no | Capability map written by llmprobe; `provider_api_support.streaming.supported` enables streaming. |

### Authentication

| Field | Type | Required | Description |
|---|---|---|---|
| `auth` | string | no | Authentication scheme.  `"opencode-github-copilot"` uses the OpenCode GitHub Copilot token flow; omit for standard API key auth. |
| `key_env` | string | no | Name of the environment variable that holds the API key (e.g. `"MISTRAL_API_KEY"`). |
| `keyring_service` | string | no | Keyring service name for retrieving the API key via the system keyring. |
| `keyring_username` | string | no | Keyring username.  Also used (uppercased, `-` → `_`) as a fallback env var name when the keyring lookup fails. |

Key resolution order: `keyring_service`+`keyring_username` → `key_env` → `API_KEY` → `OPENROUTER_API_KEY`.  Specify one key source only (`key_env` **xor** `keyring_service`+`keyring_username`); the first matching source wins, and session snapshots record only that single source.  A configured source that yields no key raises `AuthenticationError` instead of falling through.  For `openrouter.ai` endpoints the key is `OPENROUTER_API_KEY` and it runs the balance-check/rotation flow (`agentknit.keys`); `API_KEY` is not consulted, so a machine holding both does not divert OpenRouter traffic. For any other endpoint `API_KEY` is read as a plain key, then `OPENROUTER_API_KEY` for wrappers that exported it as the generic channel before `API_KEY` existed; prefer `API_KEY`, which names no provider. If none resolves, the spec must define `key_env` or `keyring_service`+`keyring_username`.

### Pricing limits

| Field | Type | Required | Description |
|---|---|---|---|
| `max_input_token_price_per_million` | number | no | Abort if the live input price (fetched from OpenRouter or Azure) exceeds this value in USD. |
| `max_output_token_price_per_million` | number | no | Abort if the live output price exceeds this value in USD. |

### Rate limiting

| Field | Type | Required | Description |
|---|---|---|---|
| `max_rpm` | integer | no | Client-side requests-per-minute cap passed to the OpenAI client constructor (e.g. `40` for NVIDIA NIM free tier). |

### Tools

| Field | Type | Required | Description |
|---|---|---|---|
| `tool_ttl_seconds` | integer | no | Time-to-live budget (seconds) for one synchronous tool execution. The synchronous shell tool (`exec_shell`) is capped a little below this (TTL − 20 s, minimum 1 s) so a timed-out command still leaves a margin to stream partial output back. When unset, the built-in default TTL is 600 s, i.e. `exec_shell` runs at most 580 s. |

### Durability

| Field | Type | Required | Description |
|---|---|---|---|
| `durable` | boolean | no | Enable the write-ahead journal (default `true`). Every message append, tool call and tool result inside a turn is fsync'd to `<session_id>_journal.jsonl` as it happens, so a crashed session recovers to the exact point of failure: completed tool results are re-injected instead of re-run, and in-flight tool calls with unknown side effects are flagged for verification. `false` falls back to turn-boundary snapshots only. |

---

## Behaviour object

```json
"behaviour": {
  "call_delivery_mode": "structured_tool_calls"
}
```

| Key | Values | Description |
|---|---|---|
| `call_delivery_mode` | `"structured_tool_calls"` (default) / `"inline"` | `"structured_tool_calls"` uses the API's native function-calling mechanism.  `"inline"` injects a text-based tool schema into the system prompt and parses tool calls from the model's plain-text output. |
| `hooks` | object / string / array | Claude Code / Codex-compatible lifecycle hooks: an inline hooks config (event map or full `{"hooks": {...}}` shape), a path to a `hooks.json`-shaped file, or a list of either. Layers merge additively with `<git-root>/.agentknit/hooks.json` and `~/.agentknit/hooks.json`. See the Hooks section of the README for the event set and the exit-code / JSON output contract. |
| `hooks_enabled` | boolean, default `true` | Master switch for all hooks, whatever their source. Also settable as a top-level spec key, an `init_session`/`run_task` kwarg, and the CLI's `--no-hooks`. |
| `resume_rejects_stale_tool_call_ids` | boolean, default `false` | Set `true` only for providers that reject tool-call IDs minted in a previous API session on resume (HTTP 400 "Upstream request failed" — seen on opencode.ai / deepseek-v4-flash-free). When `true`, resumed history has its `tool_calls` / tool results flattened into a neutral `prior tool use: name(args) -> ok` summary line instead of being replayed as structured messages. Leave `false` (the default) so resumed history keeps real structured tool calls — flattening unconditionally teaches the model that tool results are plain text it can write itself, which it will then fabricate (see [issue #25](https://github.com/monperrus/agentknit/issues/25)). |

---

## Tool dispatch

Each key in `tool_dispatch` is a tool name matching an entry in `tool_specs`.

```json
"tool_dispatch": {
  "read_file": {
    "python_function": "t_read",
    "param_map": {}
  },
  "str_replace": {
    "python_function": "t_update",
    "param_map": { "old_str": "old", "new_str": "new" }
  }
}
```

| Key | Type | Description |
|---|---|---|
| `python_function` | string | Name of the Python callable in `tool_library.TOOL_LIBRARY` to invoke. |
| `param_map` | object | Maps model-facing argument names to Python keyword argument names.  Use `{}` for identity. |

### Custom tool calls

Responses may carry custom tool calls
(`{"type": "custom", "custom": {"name": ..., "input": "<raw text>"}}` —
OpenAI custom tools / grammar-constrained output). These are dispatched
**without JSON decoding**: the Python function receives a single `input: str`
keyword argument holding the raw text. Function calls (`type == "function"`)
are unaffected.

```python
def t_grammar(input: str) -> tuple[str, dict]:
    ...
```

Custom calls are re-serialized in their original shape in the assistant
history, so multi-turn conversations with grammar tools round-trip.

### Declaring custom tools in Python

Custom tools can be declared with `Tool(custom_format=...)` instead of
hand-writing specs. No JSON Schema is synthesized; the format object is
forwarded verbatim (both the flat Responses form and the chat-completions
`{"type": "grammar", "grammar": {...}}` nesting work):

```python
from agentknit import Tool, build_tool_spec, register_tools_in_library

tools = [Tool(
    name="apply_patch",
    description="Apply a patch that adds, updates, moves or deletes files.",
    fn=t_apply_patch,                      # fn(input: str) -> (str, dict)
    custom_format={"type": "grammar", "syntax": "lark", "definition": GRAMMAR},
)]
register_tools_in_library(tools)
schema, dispatch = build_tool_spec(tools)
# schema[0] == {"type": "custom", "name": "apply_patch", "description": ...,
#               "format": {...}}
```

With `format: {"type": "grammar"}` the endpoint does constrained decoding —
malformed tool calls become structurally impossible.

---

## Options

String flags in the `options` array enable provider-specific workarounds:

| Value | Effect |
|---|---|
| `"exclude-prompt_cache_key"` | Omits the `prompt_cache_key` field from `extra_body` in every API request.  Required for providers (e.g. NVIDIA NIM, Google's OpenAI-compatible endpoint) that reject unknown `extra_body` fields. |
| `"exclude-user"` | Omits the `user` field from every API request.  Required for providers (e.g. Mistral) that reject it. |

When the schema names an `inference_db` entry, that entry's own
`options` array is merged in (the spec's values first, then the entry's not
already listed): the flag is a property of the endpoint, so it lives in the
endpoint database rather than in every spec that points at it.

---

## Minimal example

```json
{
  "model": "qwen/qwen3-8b",
  "endpoint": "https://openrouter.ai/api/v1",
  "tool_specs": [
    {
      "type": "function",
      "function": {
        "name": "exec_shell",
        "description": "Execute a shell command and return stdout, stderr, and exit code.",
        "parameters": {
          "type": "object",
          "properties": { "command": { "type": "string" } },
          "required": ["command"]
        }
      }
    }
  ],
  "tools": ["t_run"],
  "behaviour": { "call_delivery_mode": "structured_tool_calls" }
}
```
