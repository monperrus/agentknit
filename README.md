# agentknit

Coding agent framework for any `/chat/completion` endpoint.

Features:
* Reads a [JSON spec](specification.md) to dispatches tool calls (read_file, write_file, execute_bash, …) to tool implementations.
* Grammar-constrained custom tools for endpoint-side constrained decoding
* Fail-closed strict cache-proof mode for saving your $$$$$
* Rich event system (`tool_call`, `content_delta`, `usage`, …) for logging/TUI/dashboards
* Automatic context compaction keeps long sessions inside the token budget
* Model-facing [token awareness](https://www.monperrus.net/martin/token-awareness): a true countdown in the model's context, with a checkpoint reminder before compaction
* Model-facing time awareness: every turn opens with `session elapsed · last tool · wall since your previous message`, and every tool result is stamped with its ISO-8601 start/end/duration
* All six [situational-awareness](https://www.monperrus.net/martin/situational-awareness-coding-agents) senses — user, system, git, time, token, change — injected at session start, each reported on the console with a leading emoji (`👤 user awareness: ✅`) and individually switchable (`--no-time-awareness`, …)
* Bare mode (`--bare`, `init_session(bare=True)`): no agentknit prompting and no awareness at all — the model sees only `--system-prompt-supplement`, the task and raw tool results
* Bubblewrap-sandboxed tool execution for untrusted replay workloads
* `rtk` integration cuts shell tool output tokens by 60–90%

## Install

```
pip install agentknit
```

### Programmatic

```python
from agentknit import load_specification, run_task

schema = load_specification("qwen3-8b.json", "https://openrouter.ai/api/v1")
result = run_task(schema, "List the files in /tmp")
print(result.final_reply)
```

To load a pre-written spec file directly (no name-based lookup, no probing), pass
`spec_path=`:

```python
schema = load_specification(
    "deepseek-v4-flash-free",
    "run:///home/user/bin/completions.py",
    spec_path="/home/user/.config/agentknit/agent_spec.json",
)
```

### Quick scripts with direct tools

For small agents, use `run_agent()` to provide the model connection and
`Tool` definitions directly. It builds the internal schema and registers the
tool callables for you. Each call dispatches to its own callables, so
concurrent `run_agent` calls may pass tools whose functions share a name
(e.g. closures bound to different directories):

```python
from pathlib import Path

from agentknit import Tool, run_agent


def list_files(path: str) -> tuple[str, dict]:
    return ", ".join(p.name for p in Path(path).iterdir()), {"result": "ok"}


result = run_agent(
    task="List the files in /tmp",
    model="deepseek-v4-flash-free",
    endpoint="https://opencode.ai/zen/v1",
    auth="opencode-github-copilot",
    tools=[Tool("list_files", "List a directory", list_files)],
)
print(result.final_reply)
```

### Injecting a custom client

All entry points — `run_task`, `run_agent`, `run` and `run_repl`/`run_async_repl` — accept
an optional `client=`. Pass your own `OpenAI`- or `SubprocessOpenAI`-compatible
object (sandbox client, wrapper, instrumented subclass) instead of the one
`create_client` builds from the spec:

```python
from agentknit import load_specification, run_repl
from mybridge import GrammarOpenAI   # subclass of SubprocessOpenAI

client = GrammarOpenAI("./completions.sh")
agentknit.run_repl(load_specification("run://grammar"), client=client)
```

The same client can be reused for `init_session` + `run_turn` one-shot calls
in the same script — no monkey-patching of `create_client`.

### Turns not typed by the operator

When a turn comes from a supervisor, a launcher, another agent session or an
automated producer (cron, inbox, wake-up), say so with `sender`:

```python
run_turn(client, model, session, "Go on with step 3.",
         sender={"kind": "supervisor", "name": "kimi-k3"})
```

`kind` is one of `SENDER_KINDS` (`human`, `supervisor`, `launcher`, `peer`,
`hook`). Unless it is `human`, the model reads
`[This turn is from the supervisor kimi-k3, not typed by the operator.]` above
the task. The sender is recorded in the `UserPromptSubmit` hook payload, the
journal's `turn_start` and the log's `user` record. No `sender` means the
operator, as before.


## Strict Cache Proof

`agentknit` now runs in strict cache-proof mode by default.

The **first** LLM call of a session must return explicit server-side cache
accounting (a cache-proof field or a cache write). If it does not, caching
cannot work at all and the run aborts — cheaply, before anything else has
been paid for. This is fail-closed by design: models that cannot prove cache
reuse should be treated as unsupported for cache-sensitive workloads.

After the first call, a response with no cache accounting (or no cache hit
on a prompt above the provider's minimum cacheable size) no longer aborts:
the turn's tokens are already paid, so the run continues automatically and
emits a temporary `cache_proof_missing` warning instead. UIs can surface it
in a status bar via `session["_cache_status"]` (`"missing"` while the
warning is active, back to `"ok"` on the next observed cache hit).

The usage layer normalizes several provider response shapes into one check,
including:

- `usage.prompt_tokens_details.cached_tokens`
- `usage.cache_read_input_tokens`
- `usage.cache_read_tokens`
- cache-write fields such as `cache_creation_input_tokens` and `cache_write_tokens`

Programmatic calls accept `strict_cache_proof=True` by default:

```python
result = run_task(schema, "List the files in /tmp", strict_cache_proof=True)
```

CLI usage is also strict by default. To opt out explicitly:

```bash
agent-probe <model> --no-strict-cache-proof
```

#### Provider minimum cacheable prompt size

Some providers cache nothing below a documented minimum prompt size —
e.g. Anthropic Claude Haiku requires roughly 4096 input tokens before any
caching kicks in, while GPT-5.6-class models cache from roughly 1024 tokens.
A short prompt that legitimately misses the cache would otherwise trip
strict cache-proof mode and abort the run with `CacheProofError`.

Set `min_cacheable_tokens` (prompt-token floor) to tell agentknit that a
zero-cache-hit response is *expected*, not a failure, whenever the current
call's prompt is below that floor:

```python
result = run_task(schema, "Hello", min_cacheable_tokens=4096)
```

Or in the agent spec JSON:

```json
{
  "model": "...",
  "min_cacheable_tokens": 4096
}
```

Or from the CLI:

```bash
agent-probe <model> --min-cacheable-tokens 4096
```

Defaults to `0` (no minimum) — any zero-cache-hit call after the first is
still treated as a genuine cache miss unless you configure this.

#### Providers that report caching only on a hit

Kimi sends `cached_tokens` when a prompt hits the cache and omits the field on
a miss, whatever the prompt size. The first call of a session is a miss unless a
recent session left a shared prefix (system prompt, tools) warm,
so it carries no cache accounting although caching works. Declare it in the
agent spec JSON:

```json
{
  "model": "...",
  "reports_cache_on_hit_only": true
}
```

An absent field then counts as 0 cached tokens: the first call passes, and a
miss on a later call still emits `cache_proof_missing`. A response with no
usage at all still aborts the first call.

### Defining tools with `Tool` & `build_tool_spec`

Declare tools using the `Tool` dataclass and convert them into the schema/dispatch
pair that the agent loop expects with `build_tool_spec`:

```python
from agentknit import Tool, build_tool_spec, register_tools_in_library
from agentknit.tool_library import TOOL_LIBRARY


def t_read(path: str) -> tuple[str, dict]:
    """Read and return the contents of a file."""
    return Path(path).read_text(), {"result": "ok"}


def t_write(path: str, content: str) -> tuple[str, dict]:
    """Write content to a file."""
    Path(path).write_text(content)
    return f"wrote {len(content)} bytes", {"result": "ok"}


tools = [
    Tool("read_file", "Read a file", t_read,
         parameters={"type": "object",
                     "properties": {"path": {"type": "string"}},
                     "required": ["path"]}),
    Tool("write_file", "Write a file", t_write,
         parameters={"type": "object",
                     "properties": {"path": {"type": "string"},
                                    "content": {"type": "string"}},
                     "required": ["path", "content"]}),
]

# Build the OpenAI-compatible schema and dispatch dict
schema, dispatch = build_tool_spec(tools)

# Register the callables so the dispatch loop can find them
register_tools_in_library(tools)

# Now schema and dispatch can be used with init_session / run_task
```

#### Custom (grammar-constrained) tools

`Tool(custom_format=...)` declares an OpenAI **custom tool**: the argument is
raw text, optionally constrained by a grammar for endpoint-side constrained
decoding — no JSON Schema is synthesized:

```python
tools = [Tool(
    "apply_patch",
    "Apply a patch that adds, updates, moves or deletes files.",
    t_apply_patch,                # fn(input: str) -> (str, dict)
    custom_format={"type": "grammar", "syntax": "lark", "definition": GRAMMAR},
)]
schema, dispatch = build_tool_spec(tools)
# schema[0] == {"type": "custom", "name": "apply_patch", ..., "format": {...}}
```

The model's raw text arrives as the single `input` keyword argument.

The `Tool` dataclass also supports `param_map` for translating model-facing
argument names to Python keyword argument names:

```python
tools = [
    Tool("read_file", "Read a file", t_read,
         param_map={"file_path": "path"}),
]
```

### Tool library

The framework ships with a built-in set of tools (`read_file`, `write_file`,
`str_replace`, `exec_shell`). The previous name `execute_shell_command` is
still accepted as an alias. `str_replace` requires the file to have been read
first and unchanged since that read. By default `old_str` must match exactly
once (an ambiguous edit is refused); pass `replace_all: true` to replace every
occurrence.

`tool_library` also carries `list_dir`, `glob` and `search_files`, plus a few
older functions kept for compatibility. `CANONICAL_TOOLS` maps each tool name
to the implementation to use, and `SUPERSEDED_TOOLS` maps the rest to their
replacement:

```python
from agentknit import CANONICAL_TOOLS, SUPERSEDED_TOOLS

CANONICAL_TOOLS["search_files"]     # 't_search'
SUPERSEDED_TOOLS["t_find_files"]    # 't_glob'
```

### Using the tool runtime from another host

The sections above have agentknit drive the model. The opposite arrangement
works too: something else runs the conversation — Claude Code over MCP, an
editor over ACP, your own loop — and agentknit supplies only the tools.

Two public functions cover it. `default_tool_spec()` returns the built-in
tools as a `(schema, dispatch)` pair, and `dispatch()` runs one call:

```python
from agentknit import default_tool_spec, dispatch

schema, tool_dispatch = default_tool_spec()   # publish schema to your host

text, meta = dispatch("read_file", {"path": "README.md"}, tool_dispatch)
if not meta.get("ok", True):
    ...                                       # meta["error"] has the message
```

`text` is written for the model and starts with `ERROR: ` on failure; code
should test `meta.get("ok", True)` rather than that prefix. To publish more
than the default four, read their descriptions straight from the docstrings
instead of keeping a second copy:

```python
from agentknit import extract_tool_specs_from_module, tool_spec_to_schema, tool_library

specs = extract_tool_specs_from_module(tool_library)
schema = [tool_spec_to_schema(spec) for spec in specs.values()]
tool_dispatch = {
    spec["name"]: {"python_function": fn_name, "param_map": spec["param_map"]}
    for fn_name, spec in specs.items()
}
```

One thing to set up front: `exec_shell` and `search_files` echo their
subprocess output live, to stdout by default. If your host speaks a protocol
on stdout, move that stream before the first tool call:

```python
import sys
from agentknit import set_tool_output_stream

set_tool_output_stream(sys.stderr)
```

Likewise `ask_user` / `ask_user_question` prompt on stdin. When the user is
elsewhere (a chat, a phone), route the question to them:

```python
from agentknit import set_ask_user_handler

set_ask_user_handler(lambda question, options: my_chat.ask(question))
```

`options` is the list of choices (empty for a free answer); an exception from
the handler becomes a failed tool call. `None` restores the stdin prompt.

A worked example is [agentknit-over-mcp](https://github.com/monperrus/agentknit-over-mcp),
which publishes this runtime as an MCP server.

### Runtime tool management (`/tool`)

In the REPL the toolset is not fixed at startup — `/tool` lists and mutates it:

```
/tool                    # or /tool list — active ✓, inactive ✗, available
/tool activate <name>    # add a tool back (removed, library function or alias)
/tool remove <name>      # drop a tool for the rest of the session
```

`/tool remove` also retires the tool's dispatch entry, so the model can no
longer call a tool it cannot see; the spec is parked and restored verbatim by
`/tool activate`. `activate` also brings in any `TOOL_LIBRARY` function (e.g.
`/tool activate t_glob` — schema inferred from the signature when no
`Tool spec:` docstring exists) and resolves legacy aliases
(`execute_shell_command` → `exec_shell`). Interactive tools such as
`t_ask_user` are hidden in `--non-interactive` sessions.

### Background shell tools (`nohup` / `nohup_query` / `nohup_wait`)

`agentknit.async_toolkit` provides bounded background execution on top of the
low-level `t_execute_async` / `t_query_exec` primitives: stdout/stderr are
captured to files, stdin is exposed as a FIFO, and execution is wrapped in
`timeout(1)`. The tool definitions and implementations both live there — add
them to a spec with one call:

```python
import agentknit
from agentknit.async_toolkit import enable_nohup

schema = agentknit.load_specification(MODEL, ENDPOINT)
enable_nohup(schema)   # appends nohup + nohup_query + nohup_wait specs and dispatch entries
```

It is idempotent and supports both schema shapes (`tools` list or pre-built
`tool_dispatch`). The default bound is 10 minutes (`NOHUP_TIMEOUT_MIN`).

Async tools always come with three:

| Tool | Role |
|---|---|
| `nohup` | Start a shell command in the background, bounded by `timeout` × `unit` (`s`/`m`/`h`/`d`/`w`, default 10m). Returns `tool_exec_id`, the `pid`, and the local stdin (FIFO)/stdout/stderr paths. `wait_before_s` starts the command N seconds later (the `timeout` budget counts from the start, not from the delay). |
| `nohup_query` | Poll one execution by `tool_exec_id`; inlines stdout/stderr when both fit in 4 KiB, otherwise reports file sizes. |
| `nohup_wait` | `nohup_wait(tool_exec_id, howmuch, unit)` waits for **one** background execution instead of busy-polling; `howmuch` × `unit` (`s`/`m`/`h`/`d`/`w`) is an optional budget. Returns as soon as the exec completes (returncode, output paths, last lines of stdout/stderr, inline output when small). If the budget expires first, it reports `completed: false` plus the CPU and I/O activity of the still-running process so you can tell progress from a hang. Execs finishing meanwhile are listed under `also_completed`. |

`nohup_wait` is the tool to call right after `nohup`: it blocks until the given
`tool_exec_id` finishes (or the optional `howmuch` budget expires) and returns
the result, so short commands need no `nohup_query` round trip. Waits are
capped at `WAIT_FOR_MAX_SECONDS` (3600) per call; split longer waits into
several calls.

To run a command later — e.g. re-check CI in 5 minutes — pass
`wait_before_s=300`: the `nohup` call returns immediately with the
`tool_exec_id`, the command starts after the delay, the `timeout(1)` budget
applies only once it runs, and `nohup_wait` reports it as usual.

A long `nohup_wait` never freezes the conversation. In the REPL, typing a line
while the agent is waiting cuts the wait short: the call comes back with
`completed: false` and `interrupted_by: "user_input"`, the model ends its turn,
and your message runs as the next turn while the command keeps running in the
background. When that command finishes, the model is pinged — the completion is
delivered as a `[background]` notice, either prepended to your next message or,
if you are idle at the prompt, as a turn of its own. Programmatic embedders get
the same two halves via `async_toolkit.wait_interrupt_hook` (a predicate that
cuts waits short) and `async_toolkit.drain_completions()` /
`completion_notice()` (what to feed the model afterwards).

### Multi-line input in the REPL

Enter always submits — terminals send the same byte for Enter with
Shift/Ctrl/Alt held, so those combos cannot be intercepted in a plain
terminal REPL. Two supported ways to get a newline into a turn:

- **Paste** multiline text: consecutive lines are coalesced into one turn
  (the reader drains until stdin is briefly idle).
- **Backslash continuation**, shell-style: end the line with `\` and keep
  typing; the backslash is replaced by a newline when the turn is submitted.

The banner reminds you of both (`Enter submits. Newline: paste … or end a
line with '\' to continue`).

Two consecutive `nohup_query` calls for the same still-running
`tool_exec_id` get a response pointing at
`nohup_wait(tool_exec_id, howmuch, unit)`, which returns as soon as the
execution finishes. The redirect lifts as
soon as anything else happens — another exec is polled, a new command is
started, or the execution completes.

### Sandboxed tool execution (Linux)

Direct local tool dispatch remains the default. For untrusted replay workloads,
pass a `BubblewrapToolExecutor` to keep file and shell tools in an isolated
workspace while the controller retains the model credential and network access:

```python
from pathlib import Path
from agentknit import BubblewrapToolExecutor, SandboxPolicy, run_task

executor = BubblewrapToolExecutor(SandboxPolicy(
    workspace=Path("/tmp/replay-worktree"),
    network="none",
    environment={"PATH": "/usr/bin:/bin"},
))
result = run_task(schema, task, tool_executor=executor)
```

The Bubblewrap executor supports the built-in file tools and synchronous shell
commands. It rejects custom Python and asynchronous tools unless they provide a
sandbox adapter; it never falls back to local execution. Paths are restricted
to the workspace and the selected sandbox policy is recorded in the session log.


## Event System

agentknit emits events during agent execution so you can build logging
frameworks, GUI/TUI integrations, streaming dashboards, or custom monitoring
on top of the framework.

### Subscribing to events

Use `subscribe(session, event_type, handler)` to register a handler for a
specific event type:

```python
from agentknit import subscribe, init_session, run_turn, create_client

schema = load_specification("qwen/qwen3-8b", "https://openrouter.ai/api/v1", False)
client = create_client(schema)
session = init_session(schema)

# Log every tool call
subscribe(session, "tool_call", lambda event_type, data: print(f"[tool] {data['name']}"))

# Stream content deltas in real-time
subscribe(session, "content_delta", lambda event_type, data: print(data.get("text", ""), end=""))

# Track token usage
subscribe(session, "usage", lambda event_type, data: print(f"[tokens] {data}"))

# React to errors
subscribe(session, "error", lambda event_type, data: print(f"[error] {data['text']}"))
```

`init_session()` returns a `Session` — a `TypedDict`, i.e. a plain `dict` at
runtime, with typed, IDE-completable keys (`session["messages"]`,
`session["usage_totals"]`, …). Import it from the package when you want the
annotations in your own code:

```python
from agentknit import Session, init_session

session: Session = init_session(schema)
```

The `on` function is a convenience alias for `subscribe`:
```python
from agentknit import on

on(session, "tool_call", my_handler)
```

Multiple handlers can be registered for the same event type; they are called
in registration order.

### Unsubscribing

```python
from agentknit import unsubscribe

unsubscribe(session, "tool_call", my_handler)
```

### Generic handler

The lower-level `EventCallback` can be passed to `init_session()` via the
`on_event` keyword and receives *all* events:

```python
from agentknit import EventCallback

def my_handler(event_type: str, data: dict) -> None:
    print(f"[{event_type}] {data.get('fmt', data)}")

session = init_session(schema, on_event=my_handler)
```

Per-event-type handlers registered via `subscribe` are called *before* the
generic `on_event` handler.

### Full list of event types

| Event type | When it fires | Data keys |
|---|---|---|
| `tool_call` | Before dispatching a tool | `name`, `args`, `call_id`, `ts`, `fmt` |
| `tool_result` | After receiving tool result | `name`, `result`, `streamed`, `call_id`, `files`, `diff_summary`, `started_at`, `ended_at`, `duration_ms`, `fmt` |
| `content_delta` | Streaming text chunk from the model | `text`, `first`, `no_newline`, `fmt` |
| `reasoning_delta` | Streaming reasoning trace | `text`, `first`, `no_newline`, `fmt` |
| `content_stream_end` | End of a streaming content sequence | `no_newline`, `fmt` |
| `reasoning_stream_end` | End of a streaming reasoning sequence; emitted *before* `content_stream_end` when both streamed, since reasoning precedes content in the SSE stream | `no_newline`, `fmt` |
| `usage` | Per-turn token usage report | `prompt`, `completion`, `total`, `cached`, `cache_write`, `reasoning`, `fmt` |
| `session_usage` | Cumulative session usage at final answer | `prompt`, `completion`, `total`, `cached`, `cache_write`, `reasoning`, `fmt` |
| `error` | API or dispatch error | `text`, `error_class`, `http_status`, `error_code`, `error_message`, `elapsed_s`, `adapter`, `fmt` |
| `final_answer` | Agent produces its final reply | `text`, `fmt` |
| `checkpoint_notes` | A text-only reply answered the token-awareness checkpoint reminder; the turn continues instead of ending | `text`, `fmt` |
| `token_limit` | Token budget exceeded | `used`, `limit`, `fmt` |
| `loop_detected` | The same tool-call cycle was repeated with the same results | `repetitions`, `period`, `tool_names`, `diagnostic`, `fmt` |
| `loop_handoff_started` | A handoff prompt is about to be requested to leave the loop | `restart`, `max_restarts`, `fmt` |
| `loop_handoff` | The history was cleared; the turn goes on from the handoff prompt | `handoff`, `restart`, `max_restarts`, `cleared_messages`, `fmt` |
| `loop_handoff_failed` | No restart; the turn ends on the loop diagnostic | `reason`, `fmt` |
| `session_resumed` | Session history was loaded from disk | `session_id`, `messages_loaded`, `fmt` |
| `provider_pinned` | OpenRouter provider was locked for the session | `provider`, `fmt` |
| `compaction` | Context was compacted into a summary | `summary`, `compacted_turns`, `fmt` |
| `step_reduced` | A `step_reducer` replaced a tool step in the history | `raw_messages`, `kept_messages`, `raw_chars`, `kept_chars`, `final_reply`, `fmt` |
| `cache_cold` | Resumed turn missed the (expired) prefix cache | `age`, `fmt` |
| `journal_recovered` | A resumed session was rebuilt from the durable journal | `entries_replayed`, `messages_loaded`, `pending`, `mid_turn`, `fmt` |
| `rate_limit_wait` | Before sleeping through a retryable HTTP 429 | `delay`, `resume_at`, `fmt` |
| `awareness_checklist` | Startup situational-awareness report, one line per sense | `status`, `fmt` |
| `ground_moved` | The repository moved between turns; note injected into the next turn | `git_changed`, `files`, `fmt` |

Every event data dict includes a `"fmt"` key containing a pre-formatted ANSI
string suitable for direct printing to a terminal — this is what the default
handler uses.  Custom handlers may ignore `"fmt"` and use the other keys
instead.

`call_id` pairs a `tool_call` with its `tool_result` (parallel calls can
interleave); it is the API tool-call id and the `tool_use_id` hooks receive.

The `tool_result` event includes additional metadata for file-writing tools:

- **`files`** — a list of file paths that were created or modified by the tool
  call (e.g. `["src/main.py"]`).  `None` for tools that don't touch files.
- **`diff_summary`** — a dict with `path`, `added` (lines added), and `removed`
  (lines removed) so consumers can display summaries like `+5 -2 src/main.py`
  without re-reading the file.  `None` for non-file tools.

Example::

    subscribe(session, "tool_result", lambda et, data: print(
        f"Files changed: {data.get('files')}  "
        f"Diff: {data.get('diff_summary')}"
    ))

## Hooks (Claude Code / Codex compatible)

agentknit implements the **common core of the Claude Code and Codex CLI hook
conventions**: same `hooks.json` config shape, same matcher semantics, same
JSON-on-stdin input, same exit-code + JSON-on-stdout output contract. A
`hooks.json` written for either tool works unmodified — drop it in
`~/.agentknit/hooks.json` (user), `<git-root>/.agentknit/hooks.json`
(project), the spec's `behaviour.hooks`, the `hooks=` kwarg of
`init_session`/`run_task`/`run`/`run_agent`, or the CLI's `--hooks PATH`
(repeatable; layers merge additively).

```json
{"hooks": {"PreToolUse": [{"matcher": "Bash",
  "hooks": [{"type": "command", "command": "~/.local/bin/guard.sh",
             "timeout": 30}]}]}}
```

### Hooks directory — presence is the registration

No JSON is required at all. A `hooks/` directory next to `hooks.json` in either
layer (`~/.agentknit/hooks/`, `<git-root>/.agentknit/hooks/`) is scanned, and an
executable script found there *is* a registered hook — there is nothing else to
keep in sync:

```
~/.agentknit/hooks/notify-stop.py           # event inferred from the name → Stop
~/.agentknit/hooks/Stop/notify.py           # explicit event directory
~/.agentknit/hooks/PreToolUse/Bash/guard.sh # … with a matcher
```

The event comes from an exact (case- and separator-insensitive) name match, else
the longest event name the file name ends with — `notify-subagent-stop.py` is a
`SubagentStop` hook, not a `Stop` one. Scripts run in exec form (no shell), so a
path with spaces is fine. Hidden files, `*.disabled` and `__pycache__` are
ignored; a file whose event cannot be inferred, or that is not executable, is
reported as a startup warning and **not** registered, so it can never fail at
dispatch time with exit 127. Directory and `hooks.json` layers merge additively,
and a script named by both is registered once: two command hooks on the same
event and matcher whose commands resolve to the same file are one hook (shell
one-liners and Python hooks are never deduplicated).

Any path passed as a hooks source — `--hooks PATH`, the `hooks=` kwarg — is
scanned this way when it is a directory, or parsed as JSON when it is a file.
The scan is available on its own too:

```python
from agentknit import discover_hook_dir

entries, warnings = discover_hook_dir("~/.agentknit/hooks")
```

Events fired: `SessionStart`, `SessionEnd`, `UserPromptSubmit`,
`PreToolUse`, `PostToolUse`, `Stop`, `PreCompact`, `PostCompact`,
`Interrupt`. Claude-only events (`PermissionRequest`, `SubagentStart`,
`SubagentStop`, `Notification`) load without errors but never fire until the
matching lifecycle point exists. Tool names are reported with their
Claude-canonical aliases (`exec_shell`→`Bash`, `str_replace`→`Edit`,
`read_file`→`Read`, …) and matchers are tested against both names;
`updatedInput` accepts Claude argument names (`file_path`, `old_string`,
…) and translates them to agentknit's.

Output contract (both ecosystems): exit 0 silent = no decision; exit 0 +
JSON on stdout = structured control (`permissionDecision` allow/deny/ask,
`updatedInput`, `additionalContext`, `decision: "block"` + `reason`,
`continue: false`, `systemMessage`); **exit 2 = blocking** with stderr as
the reason; any other exit code, timeout, or invalid output = non-blocking
error and the operation proceeds (fail open). `PreToolUse` deny/exit-2
blocks the call (the reason becomes the tool result); `"ask"` pauses for
user confirmation in the REPL and degrades to deny under `--non-interactive`;
`PostToolUse` block replaces the tool result; `Stop` block continues the
turn with the reason as a new user message (guarded by `stop_hook_active`);
`UserPromptSubmit` block rejects the prompt. Model-visible hook text is
capped at 10,000 chars with spill-to-disk (`additionalContextLimit`
configurable per handler).

**Strict script ≡ Python symmetry**: both front-ends go through one
normalizer, so a hook script and the same logic as a Python function are
proven equivalent by tests. Register Python hooks with:

```python
from agentknit import register_hook, load_hooks, HookBlock

register_hook(session, "PreToolUse",
              lambda p: {"hookSpecificOutput": {
                  "hookEventName": "PreToolUse",
                  "permissionDecision": "deny",
                  "permissionDecisionReason": "read-only session"}},
              matcher="Bash")

def stop_hook(payload):
    raise HookBlock("run the tests first")   # exit-2 equivalent

register_hook(session, "Stop", stop_hook)
```

A Python hook returns `None` (silent), a `dict` (JSON outcome) or a `str`
(plain stdout); raising `HookBlock` is exit 2; any other exception is a
non-blocking error. Hooks are the **control plane**; the `subscribe` event
system remains the **observation plane** (hooks run first and may
rewrite/block; the `tool_call` event then fires with post-rewrite args).
New events: `hook_warning` (systemMessage + errors), `hook_status`
(`statusMessage` while a hook runs). `/hooks` in the REPL lists configured
hooks and their sources; `--no-hooks` / `hooks_enabled: false` disables
everything.

Deliberate deviations from the upstream defaults: handler timeout defaults
to 60 s (not Codex's 600 s), no trust/hash review flow (agentknit is a
library — trust belongs to the embedder), and `mcp_tool`/`prompt`/`agent`
handler types are parsed but skipped with a warning.

## Context Compaction

Long sessions automatically compact when the prompt token budget is exceeded.
The oldest portion of the conversation is summarized by the model into a
continuation-oriented summary that preserves coding state (objectives, files
touched, errors, next steps). The summary replaces the compacted prefix, while
the most recent turns remain in raw form.

Compaction is **enabled by default** and configured via the agent spec or
programmatic arguments.  A spec that names no `compaction_trigger_tokens`
compacts at 80 % of its `context_window` (`400,000` tokens when it names no
window either, so a `320,000`-token trigger): declare the real
`context_window` of an endpoint whose window is smaller, or name the trigger.

```python
from agentknit import run_task

result = run_task(
    schema,
    "Implement feature X",
    compaction_enabled=True,
    compaction_trigger_tokens=100_000,   # trigger when prompt tokens reach this
    compaction_target_tokens=20_000,     # max tokens for the summary call
    compaction_keep_last_turns=2,        # raw turns to keep after compaction
)
```

Or in the agent spec JSON:

```json
{
  "model": "...",
  "compaction_enabled": true,
  "compaction_trigger_tokens": 100000,
  "compaction_target_tokens": 20000,
  "compaction_keep_last_turns": 2
}
```

The summary message is tagged with `"compacted_summary": true` so consumers
can distinguish compacted state from raw conversation turns. It is suffixed
with a `<post_compaction>` notice telling the model the token countdown has
reset and it has context headroom again — otherwise it keeps behaving as if
the window were still nearly full. Compaction events are emitted as
`"compaction"` events and logged to the session trace.

### Loop detection and handoff

A model that repeats the same tool calls and gets the same results is stopped
after `loop_detection_max_repeats` repetitions, and the `⛔ Loop detected`
error is shown (`loop_detected` event). The turn then goes on by itself: the
model writes a handoff prompt, the history is cleared down to the system
prompt, and the same turn continues from the original request plus that
handoff. Background processes are not touched.

The turn ends on the loop error instead when no handoff prompt is obtained or
when a turn has already restarted `loop_handoff_max_restarts` times.

| Agent spec key / `init_session` argument | Default | Meaning |
|---|---|---|
| `loop_detection_enabled` | `true` | Detect loops |
| `loop_detection_max_repeats` | `3` | Consecutive repetitions that count as a loop |
| `loop_detection_window` | `8` | Recent tool steps compared; bounds the longest cycle detected |
| `loop_handoff_enabled` | `true` | Restart from a handoff prompt; `false` ends the turn on the loop error |
| `loop_handoff_max_restarts` | `2` | Restarts allowed per turn |

### Per-step context policy (`step_reducer`)

Compaction acts on the whole history once it is large. A `step_reducer` acts
on every tool step as soon as it completes: it receives the step (the
assistant's tool-call message followed by its results) and returns what stays
in the history in its place. Returning `None` keeps the step unchanged.

Paired with `side_query`, the model can summarize its own step into a bounded
digest. The digest request starts with the same prefix as the step's own
request, so the prompt cache serves it, and the context then grows by at most
`B` tokens per step:

```python
from agentknit import StepReduction, run_task, side_query

B = 200

def digest_step(session, step, *, client, model):
    digest = side_query(client, model, session,
                        f"Summarize this step in at most {B} tokens; "
                        "end with 'DONE: <answer>' if the task is finished.",
                        max_tokens=B, preamble=None, count_usage=True)
    kept = [{"role": "assistant", "content": f"[step digest] {digest}"},
            {"role": "user", "content": "Step recorded. Do the next action."}]
    final = digest.split("DONE:", 1)[1].strip() if "DONE:" in digest else None
    return StepReduction(kept, final_reply=final)   # final_reply ends the turn

result = run_task(schema, "Fix the failing test", step_reducer=digest_step)
```

The replacement must leave the history valid for the next request (end on a
`user` or `tool` message). Reductions are journaled as `reset_messages`
records, so durable recovery replays the reduced history. Each reduction
emits a `step_reduced` event.

`side_query` options used here: `max_tokens` caps that single answer,
`preamble=None` drops the "side question" framing, and `count_usage=True`
adds the call to `usage_totals` and emits a `usage` event with
`purpose="side_query"`.

A host running its own loop on a `Session` can call
`execute_tool_call(session, name, args)`. Unlike `dispatch()`, it runs the
full tool runtime: hooks, journal, events, `tool_executor` sandbox and time
awareness.

## Durable Recovery

Snapshots alone only persist the conversation at *turn boundaries* — a crash
mid-turn loses the whole turn from the transcript, including tool calls whose
side effects (file writes, shell commands, deploys) already happened. Resuming
from the snapshot then makes the model blindly re-run those tools.

By default (`durable=True`) agentknit keeps an append-only, fsync'd
write-ahead journal next to the snapshot:

```
~/.local/share/agent_probe/<model>/<session_id>_journal.jsonl
```

Every state transition inside a turn is journaled *as it happens*:

| Record | Written | Meaning on recovery |
|---|---|---|
| `message` | when a message joins the history | the conversation is rebuildable past the last snapshot |
| `tool_start` | **before** a tool executes | crash before `tool_end` → side effects unknown |
| `tool_end` | **after** the tool returns | result is known; never re-run it |
| `turn_start` / `turn_end` | around each turn | `turn_start` without `turn_end` → crashed mid-turn |
| `reset_messages` | compaction, `/clear`, loop handoff | history replacement is replayed, not lost |

On resume (`--session <id>`) the journal is replayed and takes precedence over
a stale snapshot:

- messages the snapshot never saw are recovered;
- a tool that finished but whose result the model never saw is **not re-run** —
  the recorded result is re-injected into the conversation as a recovery note;
- a tool that was in flight when the process died has *unknown* side effects —
  a recovery note tells the model to verify state (inspect files, read-only
  checks) before re-running anything.

A torn tail write (crash mid-line) is ignored: an incomplete record was never
acknowledged.

Disable with `durable=False` (programmatic), `"durable": false` in the agent
spec JSON, or `--no-durable` on the CLI:

```python
from agentknit import run_task

result = run_task(schema, task, durable=False)
```

### Explicit session directories and durable sinks

Pass `session_dir` to keep one session's journal, snapshot, and event log in
an explicit folder. This enables complete lifecycle capture: initial prompts,
messages, model requests and responses, streaming frames, tool boundaries, and
runtime events are committed before they are sent to a model, tool, renderer,
or subscriber. Every record is fsync'd, except the fragments of a streaming
reply (`model_response_frame`, and `event` records of `*_delta` events): those
are written at once, so a killed process loses none, but a power cut can lose the
ones since the last fsync'd record. The whole reply is fsync'd when it ends.

```python
from agentknit import run_task

result = run_task(schema, task, session_dir="/srv/agent-sessions/job-42")
```

`durable_sink` accepts an object with a synchronous `append(record)` method.
It receives the same ordered records, fragments included, after the built-in
filesystem journal has written them and before downstream consumers run. Raising from `append` stops
the producing operation, so queueing a background write does not satisfy the
contract.

```python
class AuditSink:
    def append(self, record: dict) -> None:
        store_and_fsync(record)

result = run_task(schema, task,
                  session_dir="/srv/agent-sessions/job-42",
                  durable_sink=AuditSink())
```

A `journal_recovered` event is emitted whenever a resume rebuilt state from
the journal.

## Control Socket

Pass `control_socket=True` (SDK) or `--control-socket` (CLI) to bind a
unix-domain-socket control plane for the session, so another process can
inject a message or check busy/idle status without tmux keystrokes or
re-parsing the journal:

```
<session_dir>/control.sock                                          # session_dir given
~/.local/share/agent_probe/<model>/<session_id>_control.sock         # otherwise
```

Wire format: newline-delimited JSON, one request per line, one reply per line.

```python
from agentknit import send_control_message

send_control_message(socket_path, "say hello")
# -> {"ok": True, "id": 1}
send_control_message(socket_path, "status?", sender={"type": "peer", "name": "a1"})
# -> {"ok": True, "id": 2}; the model reads "[agent session a1; ...]" above the message
```

```json
{"cmd": "send", "message": "say hello"}    -> {"ok": true, "id": 1}
{"cmd": "status"}                          -> {"ok": true, "protocol": 1, "busy": false, "pending": 0, "session_id": "..."}
{"cmd": "cancel", "id": 1}                 -> {"ok": true, "id": 1, "cancelled": true}
{"cmd": "result", "id": 1}                 -> {"ok": true, "id": 1, "state": "done", "error": null}
{"cmd": "result", "id": 2}                 -> {"ok": true, "id": 2, "state": "failed", "error": "API error: ..."}
{"cmd": "stop"}                            -> {"ok": true}; the interactive REPL or `agentknit-tui` then exits as `exit` does
```

`done` means the turn ended without error. A turn the engine stops itself
(API error, rate limit, content filter, context overflow, token budget,
loop, missing cache proof) reports `failed` with the error text.

Anything else (bad JSON, unknown `cmd`) gets `{"ok": false, "error": "..."}`;
the connection stays open. `busy`/`pending`/`status` are read from in-memory
state — no file I/O.

A sent message sits in an in-process FIFO inbox until something drains it
with `poll_control_message(session)`. The interactive CLI REPL is the reference
consumer: it polls before each prompt, and while idle at the prompt, runs a
pending message as that turn's task with its sender, and reports the outcome
to `result`. Nothing else drains the inbox automatically — a custom driver
loop must poll it itself. `stop` ends the REPL the same way: the server only
sets a flag, which the REPL checks between turns and while idle, so a running
turn is never interrupted.

Local only: a unix socket, `0600` permissions, no network exposure and no
auth beyond filesystem ownership (mirrors `~/secrets/*`). Off by default —
no thread, no discoverable socket unless you opt in.

`control_socket_enabled`, `control_socket_path`, and the runtime-only
`_control_inbox` / `_control_server` keys are `NotRequired` on `Session`: a
snapshot saved before this feature lacks them, and restoring such a session
just leaves the control socket disabled unless `control_socket=True` is
passed again.

The full protocol — every request and reply, the error replies, when a
queued message runs, the socket's lifecycle and its limits — is specified in
[control-protocol.md](control-protocol.md).

## Session identity in shells

Every shell a tool starts (`exec_shell`, `nohup`/background executions) gets
`AGENTKNIT_SESSION_ID`, `AGENTKNIT_MODEL` and `AGENTKNIT_PID` (the agentknit
process), so a command can address the session that ran it: e.g. the
agent-fleet `wake add --then agentknit:self` wakes this session back (through
its control socket while it runs, else by resuming it). They name the session
whose tool started the shell, an in-process subagent's own included.

## Resuming sessions

While a terminal session runs (stdin and stdout are a tty), `$AGENTKNIT_STATE_HOME/sessions/<pid>.json` (default
`~/.local/state/agentknit`) records it: `pid`, `procStart` (tells a reused pid
apart), `sessionId`, `model`, `cwd`, `argv`, `startedAt`, `journal` (the path
of its write-ahead journal, `/dev/null` when it has none) and, while it has a
control socket, `controlSocket` (the socket's path); the file is removed
when the process exits. A `--non-interactive` session is recorded too when it
has a `--control-socket`, with `nonInteractive: true`: other programs find it
there to send it messages. A record whose process is gone names a session a crash
or power loss killed: `recover-agent-sessions` reopens the interactive ones. The next
terminal session that starts removes the records whose process is gone, so
a crashed session is not listed forever. Same contract as
Claude Code's `~/.claude/sessions/<pid>.json`.

A session is resumed with ``--session <id>`` (CLI) or ``session_id=`` (SDK).
The ``Resume:`` line printed at the end of a run, and the resume command in a
completion timeout error, are built from the program that is running
(``sys.argv[0]``): ``<program> --session <id>`` for a wrapper that pins its
model, ``<program> <model> --session <id>`` for the ``agentknit`` CLI itself.
A session that ran with the control socket gets ``--control-socket`` appended,
so the resumed session has a socket again.
No environment variable overrides the program: a wrapper runs agentknit
in-process, so its own path is the command to resume with.
Resume always continues on the endpoint the session was **created** on, not on
whatever the current `--endpoint` / CLI default resolves to: the endpoint is
recovered from the session's append-only logs (the earliest `session_start`
record), which also protects against a snapshot overwritten by an earlier
resume against a different provider. The recorded key source
(`keyring_service`+`keyring_username` or `key_env`) is restored with it, and
key sources the resumed session never used are dropped. Endpoint request quirks
(`params`/`model_params`, options and deferred-tool mode) are reapplied from a
recorded inference-db entry too: the generic CLI's initial schema does not carry
them, and restoring only the key would still send an invalid temperature. When
the resolved endpoint differs from the requested one, a one-line notice is
printed.

### Resuming with another provider/model

`agentknit <other-model> --session <id>` deliberately switches provider. The
session file is **copied** into the new model's directory and re-stamped —
`metadata.model` / `endpoint` / `auth` describe the new provider, and the old
one is kept in `metadata.ported_from` — so the transcript continues on the
endpoint/key of the model you named, and a later resume of that session binds
to the new provider. The original file is left untouched as the record of
where the history came from.

## inference-db endpoints

An [inference-db](https://github.com/monperrus/inference-db) entry
(`~/.config/inference-db/endpoints.toml`, or `$INFERENCE_DB`) can supply the
endpoint, the key and the provider's request quirks, read with the standard
library only:

```bash
agentknit k3 --inference-db kimi-coding "task"
```

```python
schema = agentknit.load_specification("k3", inference_db="kimi-coding")
# or, on an already loaded schema: schema["inference_db"] = "kimi-coding"
```

The entry decides the endpoint (`url` with `{model}` filled, plus its
`query`), the auth header style (`bearer`, `x-api-key`, `api-key`, `none`),
extra headers, and body fields forced on every request (`params` and
`model_params.<model>`, e.g. Kimi `k3` only accepts `temperature = 1`). The
key comes from the entry's sources in order (keyring, env, JSON file,
command), unless the schema sets `keyring_service`+`keyring_username` or
`key_env` explicitly, which still win. As in inference-db, a `command` is
always run (one that `/bin/sh -n` cannot parse makes loading the entry fail,
naming it); a `described` source is words only, never run, and its
description appears in the "no key found" error, as do a failing command's
exit code and last stderr line; an `oauth` source is not fetched by agentknit;
an unknown source kind is an error naming the entry. The entry id is recorded in the
session's `auth`, so a resume uses it again.

## rtk Integration (optional token savings)

[rtk](https://github.com/rtk-ai/rtk) is a CLI proxy that rewrites shell
command output for 60–90% token savings. When installed, you can opt in by
calling `enable_rtk_rewrite()` once before `run_task()`:

```python
from agentknit import enable_rtk_rewrite, run_task

enable_rtk_rewrite()   # no-op if rtk is not in PATH

result = run_task(schema, "List the files in /tmp")
```

This patches `t_run` and `t_execute_async` in the tool library so every shell
command passes through `rtk rewrite` before execution. It is off by default.
