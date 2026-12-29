#!/usr/bin/env python3
"""
Generic CLI coding agent for any Completions API endpoint.

Run with --help for usage information.

Aliases
───────
The probe JSON may contain an optional top-level `aliases` table:

  "aliases": {
    "execute": "execute_command",
    "run":     "execute_command"
  }

Each entry maps an alias name to an existing tool name in `tool_dispatch`.
At session start both the tool schema (for structured mode) and the dispatch
table are expanded so the alias behaves identically to the canonical tool.
An alias that already has its own `tool_dispatch` entry is left untouched.

Options
───────
The probe JSON may contain an optional top-level `options` array of strings
that modify agent behaviour. Currently supported options:

  "exclude-prompt_cache_key"
    Skip sending the `prompt_cache_key` field in the extra_body of API
    requests. Use this for providers (e.g. NVIDIA NIM) that reject unknown
    extra_body fields. The `user` field (which also carries the cache key)
    is still sent as usual.

  "exclude-user"
    Skip sending the `user` field. Use this for providers (e.g. Mistral) that
    reject it; `prompt_cache_key` is still sent as usual.

No hardcoded provider URLs should be added to the framework code; use the
options mechanism in the agent spec JSON instead.

Events
──────
The framework emits typed events that consumers can subscribe to via the
:func:`subscribe` function (or its alias :func:`on`).  The full list of event
types is documented in the README and in :func:`subscribe`'s docstring.

Event types
~~~~~~~~~~~

``tool_call``
    Before dispatching a tool.  Data: ``name``, ``args``, ``fmt``.
``tool_result``
    After receiving tool result.  Data: ``name``, ``result``, ``streamed``, ``fmt``.
``content_delta``
    Streaming text chunk from the model.  Data: ``text``, ``first``, ``no_newline``, ``fmt``.
``reasoning_delta``
    Streaming reasoning trace from the model.  Data: ``text``, ``first``, ``no_newline``, ``fmt``.
``content_stream_end``
    End of a streaming content sequence.  Data: ``no_newline``, ``fmt``.
``reasoning_stream_end``
    End of a streaming reasoning sequence.  Data: ``no_newline``, ``fmt``.
``usage``
    Per-turn token usage report.  Data: ``prompt``, ``completion``, ``total``,
    ``cached``, ``cache_write``, ``reasoning``, ``fmt``.
``session_usage``
    Cumulative session usage emitted alongside the final answer.  Data:
    ``prompt``, ``completion``, ``total``, ``cached``, ``cache_write``,
    ``reasoning``, ``fmt``.
``error``
    API or dispatch error.  Data: ``text``, ``error_class``, ``http_status``,
    ``error_code``, ``error_message``, ``elapsed_s``, ``adapter``, ``fmt``.
``final_answer``
    The agent produced its final reply.  Data: ``text``, ``fmt``.
``token_limit``
    The token budget was exceeded.  Data: ``used``, ``limit``, ``fmt``.
``loop_detected``
    The model repeated the same tool-call cycle with the same results.  Data:
    ``repetitions``, ``period``, ``tool_names``, ``diagnostic``, ``fmt``.
``loop_handoff_started``
    A handoff prompt is about to be requested to leave the loop.  Data:
    ``restart``, ``max_restarts``, ``fmt``.
``loop_handoff``
    The history was cleared and the turn goes on from the handoff prompt.
    Data: ``handoff``, ``restart``, ``max_restarts``, ``cleared_messages``,
    ``fmt``.
``loop_handoff_failed``
    No restart: the turn ends on the loop diagnostic.  Data: ``reason``,
    ``fmt``.
``session_resumed``
    Session history was loaded from disk (or not found).  Data: ``session_id``,
    ``messages_loaded``, ``source_model`` (optional), ``fmt``.
``provider_pinned``
    OpenRouter provider was locked for the remainder of the session.  Data:
    ``provider``, ``fmt``.
``cache_cold``
    A resumed turn was served with no cache hit because the prefix cache
    had expired (last message older than the session's cache TTL —
    ``CACHE_COLD_GAP_SECONDS`` / ``cache_ttl_seconds``).
    Strict cache-proof enforcement is relaxed for this case.  Data:
    ``age``, ``ttl``, ``fmt``.
``cache_proof_missing``
    A call after the first exposed no cache accounting / no cache hit while
    strict cache mode is on.  The turn continues automatically (the tokens
    are already paid); the warning is meant to be shown temporarily, e.g. in
    a status bar, until a later call reports a cache read or write (which
    sets ``session["_cache_status"]`` back to ``"ok"``).  Data:
    ``cached_tokens`` / ``prompt_tokens`` when available, ``fmt``.
``rate_limit_wait``
    Emitted before sleeping through a retryable HTTP 429.  Data:
    ``delay`` (seconds), ``resume_at`` (ISO timestamp), ``fmt``.

Every data dict contains a ``\"fmt\"`` key with a pre-formatted ANSI string.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime
import json
import os
import queue
import re
import readline  # noqa: F401 — enables arrow keys / history in input()
import select
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, TypeAlias, TypedDict, cast

if TYPE_CHECKING:
    from typing import NotRequired, TextIO
    from .sandbox import ToolExecutor

from . import openai_compat as openai
from .openai_compat import RAISE_CAP_HINT, SubprocessOpenAI, wire_messages

from . import async_toolkit as _async_module
from . import tool_library as _tool_module
from .tool_library import TOOL_LIBRARY, _ASK_USER_FNS, _pf_name
from .tool import Tool, build_tool_spec, register_tools_in_library
from . import _deferred_tools as _deferred
from .exceptions import (
    AgentSpecDisabledError, AgentSpecInvalidError,
    PricingLimitExceededError, AuthenticationError, CacheProofError,
    CompletionTimeoutError, ContextWindowExceededError, RateLimitError,
)
from .slash_commands import REGISTRY as _slash_registry
from .hooks import (
    HookDecision,
    HookEntry,
    canonical_tool_name,
    translate_updated_input,
    load_hooks as _load_hooks,
    run_hooks as _run_hooks,
)
from ._journal import (
    DurableSink,
    SessionJournal,
    new_call_id,
    replay_journal,
)
from ._control import ControlMessage, ControlServer, _control_socket_path
from . import _registry


DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1"
DEFAULT_MAX_TOKENS = 3_000_000
# Per-socket-read bound on the OpenAI client (DNS, connect and read each
# get it). Without this, a request that never gets a response hangs the
# underlying socket call forever — run_turn's cooperative `timeout=` only
# checks between requests, so it cannot preempt one that is already in
# flight. It equals DEFAULT_SUBPROCESS_TIMEOUT, the cap on one whole
# completion, and must not be lower: a non-streaming response arrives as
# one silent wait of its whole duration, so a lower bound would cut every
# completion that takes longer than it and retry it from scratch.
DEFAULT_REQUEST_TIMEOUT_S = 300.0
LOG_BASE = Path.home() / ".local" / "share" / "agent_probe"

# Recovery note injected into the conversation when a resumed session's
# journal shows tool calls that started but never finished (crash mid-tool).
# Their side effects are unknown, so the model must verify rather than redo.
_PENDING_TOOL_NOTE = (
    "SYSTEM RECOVERY NOTE: The previous session crashed while these tool "
    "calls were in flight; their side effects are UNKNOWN:\n{calls}\n"
    "Verify the resulting state (inspect files, re-run read-only checks) "
    "before re-running any of them."
)

# Cap for the unreceived-results recovery note: the note exists to restore
# awareness of a handful of lost results, never to replay raw tool output —
# unbounded results (a long-running session can finish hundreds of calls)
# would otherwise dwarf the resumed context itself.
_UNRECEIVED_RESULTS_MAX_CHARS = 4000
_UNRECEIVED_RESULT_MAX_CHARS = 200


def _agentknit_commit() -> str:
    """Return the agentknit commit id (git HEAD) behind this process.

    Resolved from the package directory's enclosing git repository, so a
    snapshot can be traced back to the exact tool / runtime definitions in
    force when it was written.  Returns ``"unknown"`` when not run from a
    git checkout (e.g. pip-installed wheel).
    """
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent.parent), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip() or "unknown"
    except Exception:
        return "unknown"

# Context window assumed when the agent spec names none: the denominator of
# the token-awareness countdown and, since the compaction trigger defaults to
# a share of it, the ceiling compaction paces against.  400,000 covers the
# large-context endpoints agentknit is driven against; a spec's
# `context_window` or the `--context-window` CLI flag wins over this.
DEFAULT_CONTEXT_WINDOW = 400_000

# Where compaction starts when neither the spec nor the caller names a
# `compaction_trigger_tokens`: this share of the context window (the spec's
# own, else DEFAULT_CONTEXT_WINDOW).  A fixed floor would compact a
# 400,000-token window at a quarter full; a share keeps the two knobs
# consistent for any window.
DEFAULT_COMPACTION_TRIGGER_SHARE = 0.80

# The compaction trigger of a spec that names neither a context window nor
# a `compaction_trigger_tokens`: DEFAULT_COMPACTION_TRIGGER_SHARE of
# DEFAULT_CONTEXT_WINDOW.  It assumes a 400,000-token window, so a spec for
# an endpoint with a smaller one must declare its `context_window` (or the
# trigger itself): past its real window the provider rejects the request and
# compaction only runs on that rejection.
DEFAULT_COMPACTION_TRIGGER_TOKENS = int(DEFAULT_CONTEXT_WINDOW
                                        * DEFAULT_COMPACTION_TRIGGER_SHARE)
DEFAULT_COMPACTION_TARGET_TOKENS = 20_000
DEFAULT_COMPACTION_KEEP_LAST_TURNS = 2

# Prefix-cache "cold resume" threshold.  Provider prefix caches expire after
# a few minutes (OpenAI ~5–10 min, Anthropic 5 min, Kimi 5 min by default).
# If the last message in a resumed session is older than this, the cache has
# almost certainly evaporated through no fault of the caller, so strict
# cache-proof enforcement would spuriously abort the turn.  Such turns are
# marked "cold" and warn instead of failing — see :func:`_enforce_cache_proof`.
CACHE_COLD_GAP_SECONDS = 3600

# Default prefix-cache TTL used when a session doesn't declare
# cache_ttl_seconds.  Mirrors CACHE_COLD_GAP_SECONDS so an undeclared session
# keeps exactly today's cold-resume classification.  Providers with a
# documented TTL should set schema["cache_ttl_seconds"] (or pass
# cache_ttl_seconds=... to init_session/run_task/run) so a resume after the
# real TTL is classified "cold" instead of tripping the stricter
# cache_proof_missing warning: Kimi 5 min (300), DeepSeek's disk cache
# "a few hours to a few days" (21600), z.ai undocumented (leave default).
DEFAULT_CACHE_TTL_SECONDS = CACHE_COLD_GAP_SECONDS

# Default minimum cacheable prompt size (in prompt tokens) used by
# _enforce_cache_proof() when a session doesn't declare its own
# min_cacheable_tokens.  0 means "no minimum" — any zero-cache response after
# the first call is treated as a real cache miss.  Providers enforce their
# own floor below which nothing is cached regardless of prompt content, e.g.
# Anthropic Claude Haiku ~4096 input tokens, GPT-5.6-class models ~1024.
# Set schema["min_cacheable_tokens"] (or pass min_cacheable_tokens=... to
# init_session/run_task/run) to the provider's documented floor so small
# prompts don't spuriously trip strict cache-proof mode.
DEFAULT_MIN_CACHEABLE_TOKENS = 0

# Token awareness (model-facing): inject the true token count into the
# model's own context so it can pace itself and checkpoint before
# compaction.  The default budget is the compaction trigger — literally
# the window the model experiences between compactions, so the number is
# both true and operative.  100k is a "reasonable" budget in TALE's terms
# (their token-elasticity backfires happened at 10–250 tokens).  The
# reminder threshold matches Codex's reminder_threshold_tokens.
DEFAULT_TOKEN_AWARENESS_REMINDER_TOKENS = 6144

_TOKEN_AWARENESS_SYSTEM = (
    "<budget:token_budget>{budget}</budget:token_budget>\n"
    "Your context window holds {budget} tokens; the usage counter after each "
    "tool call shows how full it currently is. When it fills, agentknit "
    "automatically compacts older context into a summary and you continue in "
    "fresh space — this is normal operation, not a deadline. Do not stop "
    "tasks early or take shortcuts due to context capacity; there is always "
    "enough room to finish properly."
)

# Matches an injected token-awareness warning inside a message, for
# stripping stale readings on resume (see _normalise_for_resume).
_TA_WARNING_RE = re.compile(
    r"\n*<system_warning>Token usage:[^<]*(?:</system_warning>)?"
    r"(?:\s*<context_window_reminder>.*?</context_window_reminder>)?",
    re.DOTALL,
)

_TOKEN_AWARENESS_REMINDER = (    "<context_window_reminder>\n"
    "Your context window is nearly full; {remaining} tokens remain before "
    "compaction. Write concise progress notes in your next reply — goal, "
    "decisions, progress, learnings, next steps — then keep working. "
    "Agentknit will compact earlier context into a summary and you continue "
    "in fresh space. Do not stop the task; compaction is normal operation, "
    "not a deadline.\n"
    "</context_window_reminder>"
)

# Sent as a user message after a text-only reply to the checkpoint reminder:
# the notes are recorded, and the task goes on (see _run_turn).
_CHECKPOINT_CONTINUE = (
    "<context_window_reminder>\n"
    "Your progress notes are recorded. Continue the task now: call a tool "
    "or finish it. Do not write the notes again.\n"
    "</context_window_reminder>"
)

# Time awareness (model-facing): inject *measured* wall-clock timings into
# the model's own context, so it works from a lived distribution of how long
# things take in this repo on this machine instead of a trained-on prior
# about how long they take for humans.  Two injections, both derived from
# real clock readings — never estimated:
#   1. a timing line opening every turn (session elapsed · last tool ·
#      wall since the model's previous message);
#   2. an ISO-8601 start/end/duration stamp on every tool result.
# Framing mirrors token awareness: time is information, not pressure — no
# deadline is implied, so elapsed time is never a reason to rush or stop.
_TIME_AWARENESS_SYSTEM = (
    "Wall-clock timing is injected into this session: each of your turns opens "
    "with a <session_time> line (session elapsed · duration of the last tool "
    "call · wall time since your previous message), and every tool result "
    "carries a <tool_time> stamp with its ISO-8601 start, end and duration. "
    "These numbers are measured on this machine, not estimated — use them to "
    "learn how long operations actually take here instead of assuming. Time "
    "passing is information, not pressure: nothing expires, no deadline is "
    "implied, and a long elapsed time is never a reason to rush, take "
    "shortcuts or stop early."
)

# Change awareness (model-facing): when the repository moves between turns —
# files changed outside the session's own tool calls, or the git state
# (branch, commits, working tree) changing — the next turn opens with a
# <ground_moved> note saying what moved.  Provenance is reported honestly:
# a file is listed only when its bytes changed outside this session's tool
# calls, but the actual writer (user, formatter, background process) cannot
# be determined from a stat — the note says so instead of inventing one.
_CHANGE_AWARENESS_SYSTEM = (
    "Change awareness is injected into this session: when the repository "
    "state moves between your turns — files changed outside your tool "
    "calls, or the git state (branch, commits, working tree) changing — "
    "your next turn opens with a <ground_moved> note listing what moved. "
    "Provenance is honest: a file is listed only when it changed outside "
    "this session's tool calls, but the actual writer (the user, a "
    "formatter, a background process) cannot be determined — never assume "
    "which. When a file you rely on is listed, re-read it before editing; "
    "your mental model of it may be stale."
)

# The six situational-awareness types (Martin Monperrus, "Situational
# Awareness for Coding Agents"), in article order.  Each has a config flag
# (schema key + init_session kwarg + --no-<type>-awareness CLI flag) and a
# line in the startup checklist event.
AWARENESS_TYPES: "tuple[str, ...]" = (
    "user", "system", "git", "time", "token", "change",
)

# One emoji per sense, leading its checklist line — the concept at a glance.
AWARENESS_EMOJI: "dict[str, str]" = {
    "user": "👤",
    "system": "💻",
    "git": "🌿",
    "time": "🕐",
    "token": "🪙",
    "change": "🔄",
}

_COMPACTION_PROMPT = (
    "Summarize the conversation above into a dense, structured summary "
    "optimized for continuing a coding task. Preserve all state needed to "
    "keep working without re-reading files.\n\n"
    "Preserve:\n"
    "- The current objective and any user constraints\n"
    "- Files that have been touched and what changes were made\n"
    "- Commands or tools used and their key outcomes\n"
    "- Errors, failing tests, or build failures\n"
    "- Failed hypotheses or dead ends already explored\n"
    "- Unresolved issues or blockers\n"
    "- The immediate next step if one was identified\n\n"
    "Style:\n"
    "- Plain text with clear sections. Be concise but complete.\n"
    "- Summarize outcomes; quote logs only where the exact bytes matter.\n"
    "- Report each fact once. Keep uncertainty expressed as uncertainty.\n"
)

_PRE_COMPACTION_PROMPT = (
    "Context compaction is about to run: the earlier part of this "
    "conversation will soon be replaced by a summary. Before that happens, "
    "write down everything you will need to keep working on this task "
    "afterwards — key facts, decisions made, current state of the work, "
    "important file contents or identifiers, and the immediate next steps. "
    "Anything you do not record now may be lost. Reply briefly once done."
)

# Suffixed onto the summary message content after a successful compaction:
# the model must know the countdown has reset, otherwise it keeps behaving
# as if the context window were still nearly full (rushing, checkpointing,
# stopping early).  The budget number is the session's token-awareness
# budget when known.
_POST_COMPACTION_NOTICE = (
    "\n\n<post_compaction>\n"
    "Compaction has just run: the earlier conversation above was replaced "
    "by this summary, so the token countdown has reset and you have fresh "
    "context headroom again ({budget}). Keep working normally — no need to "
    "rush, checkpoint, or stop early.\n"
    "</post_compaction>"
)

# Asked of a model caught in a tool-call loop, on top of its full history:
# the answer is the only thing it wrote that survives into the clear context.
_LOOP_HANDOFF_PROMPT = (
    "You are stuck: {diagnostic}\n\n"
    "Your context is about to be cleared, and the task restarts from a "
    "handoff prompt. Write that prompt now, as plain text, addressed to an "
    "agent that has seen nothing of this conversation. Do not call any tool. "
    "Include:\n"
    "- The goal, and every constraint or preference the user gave\n"
    "- What is done: files changed, commands run and their outcomes\n"
    "- Processes still running in the background, and how to check them\n"
    "- The calls that were repeated, why they gave nothing new, and that "
    "they must not be retried\n"
    "- A different approach to try first, then the remaining steps\n"
    "Reply with the handoff prompt only."
)

# Opens the clear context after a loop restart.
_LOOP_HANDOFF_MESSAGE = (
    "<loop_handoff>\n"
    "The previous context of this session was caught in a tool-call loop and "
    "was cleared. Files and background processes are as it left them. Continue "
    "the task from the handoff prompt below; do not repeat the calls it names.\n"
    "</loop_handoff>\n\n"
    "{request}Handoff prompt:\n{handoff}"
)

BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YEL = "\033[33m"
RED = "\033[31m"
RESET = "\033[0m"
MAG = "\033[35m"

# readline-safe versions: \x01/\x02 mark zero-width sequences so readline
# computes line length correctly and doesn't corrupt long input lines.
RL_BOLD  = "\x01\033[1m\x02"
RL_RESET = "\x01\033[0m\x02"
PASTE_IDLE_TIMEOUT_S = 0.25
# How often the idle prompt looks for a background event (a finished nohup
# execution) while waiting for the first keystroke.
REPL_WAKE_POLL_S = 0.25
# Banner hint for multi-line input. Enter always submits: terminal
# Shift/Ctrl/Alt+Enter deliver the same \n as plain Enter (the modifier never
# reaches stdin), so a newline comes from paste or from an explicit
# trailing-backslash continuation — the same convention as POSIX shells.
NEWLINE_HINT = ("Enter submits. Newline: paste multiline text (one turn), or "
                "end a line with '\\' to continue on the next line.")

# ── OSC 8 terminal hyperlinks ─────────────────────────────────────────────────

_OSC8_URL_RE = re.compile(r"(https?://\S+)")


def _osc8_url(url: str) -> str:
    return f"\033]8;;{url}\033\\{url}\033]8;;\033\\"


class _Osc8StdoutWrapper:
    """Line-buffered stdout wrapper that rewrites bare URLs as OSC 8 hyperlinks."""

    def __init__(self, wrapped: "TextIO") -> None:
        self._w = wrapped
        self._buf = ""

    def _rewrite(self, text: str) -> str:
        return _OSC8_URL_RE.sub(lambda m: _osc8_url(m.group(1)), text)

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._w.write(self._rewrite(line) + "\n")
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._w.write(self._rewrite(self._buf))
            self._buf = ""
        self._w.flush()

    def __getattr__(self, name: str) -> object:
        return getattr(self._w, name)


def enable_osc8_hyperlinks() -> None:
    """Wrap sys.stdout so bare URLs are rendered as OSC 8 clickable hyperlinks."""
    if not isinstance(sys.stdout, _Osc8StdoutWrapper):
        sys.stdout = _Osc8StdoutWrapper(sys.stdout)


# ── Ctrl-C handling ───────────────────────────────────────────────────────────
# True while run_turn() is executing; False at the REPL prompt.
_in_turn: bool = False


def _terminate_active_proc(grace_s: float = 2.0) -> None:
    """Abort the in-flight subprocess (if any): SIGTERM now, SIGKILL after *grace_s*.

    Sends SIGTERM to the process group immediately and returns without
    blocking; a daemon thread escalates to SIGKILL if the process hasn't
    exited within *grace_s*. Callable from any thread (a signal handler or a
    :class:`CancelToken`), so cancellation never waits on the tool itself.
    """
    proc = _tool_module._active_proc
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
        return

    def _escalate() -> None:
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        except Exception:
            pass

    threading.Thread(target=_escalate, daemon=True).start()


def _sigint_handler(sig: int, frame: object) -> None:
    """SIGINT handler: abort the active subprocess and the turn.

    When the agent is executing a tool (run_turn is active), immediately
    SIGTERM the current subprocess (if any), escalating to SIGKILL after a
    short grace period, then raise KeyboardInterrupt so run_turn unwinds back
    to the REPL without waiting for the tool to finish. When idle at the
    prompt, do nothing.

    Before aborting, Interrupt hooks fire (advisory, 1 s budget): they can
    record the interruption or clean up work a hook started, but cannot
    prevent the interrupt.
    """
    if not _in_turn:
        return
    _active_session = getattr(_sigint_handler, "session", None)
    if _active_session is not None:
        try:
            _fire_hooks(_active_session, "Interrupt",
                        turn_id=(_active_session.get("_hook_state") or {})
                        .get("turn_id"))
        except Exception:
            pass
    _terminate_active_proc()
    raise KeyboardInterrupt()


signal.signal(signal.SIGINT, _sigint_handler)


# ── event system ──────────────────────────────────────────────────────────────

# EventCallback(event_type, data) — the data dict always contains a "fmt" key
# with a pre-formatted ANSI string so simple handlers can just print it.
EventCallback: TypeAlias = Callable[[str, "dict[str, Any]"], None]


@dataclasses.dataclass
class StepReduction:
    """What a :data:`StepReducer` keeps of a step, optionally ending the turn.

    ``messages`` replace the step in the history.  A non-``None``
    ``final_reply`` ends the turn with that text as the final answer, exactly
    as if the model had replied it (Stop hooks and turn-end compaction run).
    """
    messages: "list[dict[str, Any]]"
    final_reply: "str | None" = None


# step_reducer(session, step, *, client, model) — called after each tool step
# (the assistant tool-call message plus its results) is appended.  Return the
# messages to keep in its place (a list or a StepReduction), or None to keep
# the step unchanged.
StepReducer: TypeAlias = Callable[..., "list[dict[str, Any]] | StepReduction | None"]


def _default_event_handler(event_type: str, data: dict[str, Any]) -> None:
    """Print the pre-formatted ANSI string from *data["fmt"]* to stdout/stderr.

    Events with ``no_newline=True`` are printed without a trailing newline
    (used for streaming deltas so the cursor stays on the same line).
    """
    fmt = data.get("fmt")
    if fmt is None:
        return
    if event_type == "token_limit":
        print(fmt, file=sys.stderr)
    elif data.get("no_newline"):
        print(fmt, end="", flush=True)
    else:
        print(fmt)


def _emit(session: Session, event_type: str, **data: Any) -> None:
    """Fire *event_type* through the session's registered event handlers.

    First calls any per-event-type handlers registered via :func:`subscribe`,
    then calls the generic ``on_event`` handler (or the default).

    .. seealso::

        :ref:`event-types` — full list of event types with descriptions.
    """
    # A durable sink is intentionally before every subscriber, including the
    # default terminal renderer.  A sink failure propagates and prevents the
    # event from being consumed.
    _persist_record(session, {"type": "event", "event_type": event_type,
                              "data": data})
    # Call per-event-type handlers first
    handlers = session.get("_event_handlers", {}).get(event_type, [])
    for handler in handlers:
        handler(event_type, data)
    # Then call the generic handler
    handler = session.get("on_event") or _default_event_handler  # type: ignore[truthy-function]
    handler(event_type, data)


def _rate_limit_wait_callback(session: Session) -> "Callable[[float, datetime.datetime, str], None]":
    """Build an ``on_rate_limit_wait`` callback that emits a ``rate_limit_wait`` event."""
    def _on_rate_limit_wait(delay: float, resume_at: datetime.datetime, fmt: str) -> None:
        _emit(session, "rate_limit_wait", delay=delay,
              resume_at=resume_at.astimezone().isoformat(), fmt=fmt)
    return _on_rate_limit_wait


def subscribe(session: Session, event_type: str, handler: EventCallback) -> None:
    """Register an event handler for a specific event type.

    The *handler* will be called with ``(event_type, data)`` whenever an event
    of that type is emitted.  Multiple handlers can be registered for the same
    type; they are called in registration order, before the generic
    ``on_event`` handler passed to :func:`init_session`.

    Example::

        session = init_session(schema)
        subscribe(session, "tool_call", lambda et, d: print(d["fmt"]))
        subscribe(session, "content_delta", lambda et, d: print(d["text"], end=""))

    .. seealso::

        :ref:`event-types` — full list of event types with descriptions.
    """
    if "_event_handlers" not in session:
        session["_event_handlers"] = {}
    session["_event_handlers"].setdefault(event_type, []).append(handler)


def unsubscribe(session: Session, event_type: str, handler: EventCallback) -> None:
    """Unregister a previously registered event handler.

    Does nothing if the *handler* was not registered for *event_type*.
    """
    handlers = session.get("_event_handlers", {}).get(event_type, [])
    if handler in handlers:
        handlers.remove(handler)


# Convenience alias
on = subscribe


# ── api key ──────────────────────────────────────────────────────────────────

def get_api_key() -> str:
    from .keys import ensure_api_key
    return ensure_api_key()


def _get_opencode_token() -> str:
    auth_json = Path.home() / ".local/share/opencode/auth.json"
    import json as _json
    creds = cast(dict[str, Any], _json.loads(auth_json.read_text()))
    gh = creds.get("github-copilot")
    token = str(gh.get("access")) if isinstance(gh, dict) and gh.get("access") else None
    if not token:
        raise AuthenticationError(
            f"No github-copilot.access token found in {auth_json}"
        )
    return token


def safe_model_name(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def _parse_run_uri(endpoint: str) -> str | None:
    """Return binary path if *endpoint* is a run:// URI, else None."""
    if endpoint.startswith("run://"):
        return endpoint[len("run://"):]
    return None


_DEFAULT_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read and return the contents of a file at the specified path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."},
                    "offset": {"type": "integer", "description": "Line number to start reading from (1-indexed)."},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write (or overwrite) a file at the specified path with the given content. "
                "An existing file must be read first and unchanged since that read; "
                "creating a new file needs no read."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."},
                    "content": {"type": "string", "description": "Content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace",
            "description": (
                "Edit an existing file by replacing a specific substring. "
                "The file must be read first and unchanged since. "
                "By default old_str must match exactly once; pass "
                "replace_all=true to replace every occurrence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace every occurrence of old_str instead of only the first (default false).",
                    },
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exec_shell",
            "description": "Execute a shell command and return its stdout, stderr, and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]

_DEFAULT_TOOL_DISPATCH = {
    "read_file":            {"python_function": "t_read",        "param_map": {}},
    "write_file":           {"python_function": "t_write",       "param_map": {}},
    "str_replace":          {"python_function": "t_update",      "param_map": {"old_str": "old", "new_str": "new"}},
    "exec_shell":           {"python_function": "t_run",         "param_map": {}},
}

# Retired tool names still accepted as aliases of their renamed successor.
# Specs and sessions built before the rename keep working: the alias is
# expanded into the canonical dispatch entry at session start.
_LEGACY_TOOL_ALIASES: "dict[str, str]" = {
    "execute_shell_command": "exec_shell",
}
_DEFAULT_TOOLS = [
    "t_read",
    "t_write",
    "t_update",
    "t_run",
]


# ── spec loading ──────────────────────────────────────────────────────────────

def _load_spec_file(path: Path) -> "dict[str, Any]":
    """Read a spec JSON *path*, raising a typed error if unreadable."""
    try:
        with path.open() as f:
            data = cast(dict[str, Any], json.load(f))
    except FileNotFoundError:
        raise AgentSpecInvalidError(
            f"Spec file not found: {path}", model=path.name,
        ) from None
    except json.JSONDecodeError as e:
        raise AgentSpecInvalidError(
            f"Spec file {path} is not valid JSON: {e}", model=path.name,
        ) from None
    print(f"{DIM}Using schema file {path.name}{RESET}")
    return _with_spec_path(data, path)


def _with_spec_path(schema: "dict[str, Any]", path: Path) -> "dict[str, Any]":
    """Record in *schema* the file it was loaded from.

    The path is kept under a private key, so a later error can name the
    file to edit (``command_timeout`` in a completion timeout) instead of
    "the agent spec". A spec built in memory never gets the key.
    """
    schema["_spec_path"] = str(path)
    return schema


def load_specification(model: str, endpoint: str = "", spec_path: str | None = None,
                       inference_db: str | None = None) -> "dict[str, Any]":
    """Load an agent spec for `model`; see :func:`_load_specification`.

    :param inference_db: Optional inference-db entry id. When set, the
        endpoint comes from that entry (``endpoint`` is ignored) and the
        returned schema carries ``inference_db`` plus the entry's quirks
        (auth header, extra headers, forced request params); the key is
        resolved from the entry's sources at client creation.
    """
    if not inference_db:
        return _load_specification(model, endpoint, spec_path)
    from . import inference_db as idb
    entry = idb.load_entry(inference_db)
    schema = _load_specification(model, idb.entry_url(entry, model), spec_path)
    return idb.apply_entry(schema, entry)


def _load_specification(model: str, endpoint: str, spec_path: str | None = None) -> "dict[str, Any]":
    """Load an agent spec for `model`, without ever probing the model itself.

    agentknit only consumes specs — it does not generate them by talking to a
    model. This resolves, in order:

    1. An explicit ``spec_path``: that file is read (absolute, or relative
       to the current working directory) and returned as-is, skipping all
       name-based lookup. Composes with `run://` endpoints.
    2. A ``run://`` URI (in `endpoint` or `model`): looks for a cached
       ``agent_spec_<model>.json`` next to the binary; if absent returns an
       in-memory default spec (structured tool calls, default tool set).
    3. A direct path to a ``.json`` schema file (`model` ending in
       ``.json``): loaded and returned as-is. Relative paths resolve
       against the package root, so prefer ``spec_path``.
    4. A cached spec file for `model`, checked in order under the package
       directory as ``agent_spec_<model>.json``,
       ``inferred_tool_schema_<model>.json``, then
       ``tool_schema_<model>.json``.
    5. A spec file for `model` in the current working directory.
    6. If none exists and `endpoint` is given: returns an in-memory default
       spec.
    7. Otherwise: raises `AgentSpecInvalidError` telling the caller to run
       an external probing tool (e.g. `llmprobe`) to generate a real spec.

    :param model: Model identifier, a `run://` URI, or a path to a `.json`
        spec file.
    :param endpoint: Base URL of the OpenAI-compatible endpoint, or a
        `run://` URI.
    :param spec_path: Optional explicit path to a spec JSON file. When set,
        no API probing or name-based lookup happens.
    :returns: The loaded (or freshly generated default) spec as a dict.
    :raises AgentSpecInvalidError: If ``spec_path`` does not exist or is not
        valid JSON; or if no cached spec exists and `endpoint` is falsy, so
        no default spec can be generated either.
    """
    # Spec JSON files live in the project root (parent of the package directory).
    here = Path(__file__).resolve().parent.parent

    # Explicit spec path: read it, skip every other resolution step.
    if spec_path:
        return _load_spec_file(Path(spec_path).expanduser())

    # run:// URI → subprocess binary; use cached spec or return in-memory default.
    # Accept run:// in either endpoint or model (CLI convenience).
    binary_path = _parse_run_uri(endpoint) or _parse_run_uri(model)
    if binary_path is not None:
        # Normalise: model gets the bare path, endpoint gets the run:// URI.
        run_endpoint = f"run://{binary_path}"
        if _parse_run_uri(model):
            model = binary_path
        endpoint = run_endpoint
        # Check for an existing spec next to the binary.
        spec_dir = Path(binary_path).resolve().parent
        path = spec_dir / f"agent_spec_{safe_model_name(model)}.json"
        if path.exists():
            print(f"{DIM}Using specification from {path.name}{RESET}")
            with path.open() as f:
                return _with_spec_path(cast(dict[str, Any], json.load(f)), path)
        return {
            "model":       model,
            "endpoint":    endpoint,
            "status":      "default",
            "tool_specs":  _DEFAULT_TOOL_SCHEMA,
            "tools":       _DEFAULT_TOOLS,
            "behaviour":   {"call_delivery_mode": "structured_tool_calls"},
        }

    # Accept a direct path to a JSON schema file.
    if model.endswith(".json"):
        path = Path(model)
        if not path.is_absolute():
            path = here / path
        return _load_spec_file(path)

    # Check known shipped spec-files in the package directory first.
    for candidate in (
        here / f"agent_spec_{safe_model_name(model)}.json",
        here / f"inferred_tool_schema_{safe_model_name(model)}.json",
        here / f"tool_schema_{safe_model_name(model)}.json",
    ):
        if candidate.exists():
            print(f"{DIM}Using cached probe at {candidate.name}{RESET}")
            with candidate.open() as f:
                return _with_spec_path(cast(dict[str, Any], json.load(f)), candidate)

    # Also check the working directory for a user-created spec.
    cwd_path = Path.cwd() / f"agent_spec_{safe_model_name(model)}.json"
    if cwd_path.exists():
        print(f"{DIM}Using specification from {cwd_path.name}{RESET}")
        with cwd_path.open() as f:
            return _with_spec_path(cast(dict[str, Any], json.load(f)), cwd_path)

    if endpoint:
        return {
            "model": model,
            "endpoint": endpoint,
            "status": "default",
            "tool_specs": _DEFAULT_TOOL_SCHEMA,
            "tools": _DEFAULT_TOOLS,
            "behaviour": {"call_delivery_mode": "structured_tool_calls"},
        }

    raise AgentSpecInvalidError(
        f"No agent spec found for '{model}'. "
        f"Run `llmprobe {model}` (with --endpoint {endpoint} if needed) "
        f"to probe the model and generate a spec file.",
        model=model,
    )


# ── dispatch ──────────────────────────────────────────────────────────────────

class FatalToolDispatchError(RuntimeError):
    """Raised when the agent requests a tool that cannot be dispatched."""


def _tool_name_from_spec(tool_spec: dict[str, Any]) -> str:
    """Return the model-facing tool name from an OpenAI-compatible tool spec.

    Handles function specs (``{"type": "function", "function": {"name"}}``)
    and custom specs (``{"type": "custom", "name"}``).
    """
    if tool_spec.get("type") == "custom":
        return str(tool_spec.get("name", ""))
    fn = tool_spec.get("function") or tool_spec
    if not isinstance(fn, dict):
        return ""
    return str(fn.get("name", ""))


def _tool_param_names(tool_spec: "dict[str, Any]") -> list[str]:
    """Return the model-facing parameter names from *tool_spec* in declaration order.

    Custom tools (``type == "custom"``) take a single raw-text argument and
    report no JSON-Schema properties.
    """
    if tool_spec.get("type") == "custom":
        return []
    fn = tool_spec.get("function") or tool_spec
    params = ((fn.get("parameters") or {}).get("properties") or {})
    return list(params.keys())


def _callable_param_names(fn: Callable[..., object]) -> list[str]:
    """Return positional/keyword parameter names for *fn* in signature order."""
    import inspect

    sig = inspect.signature(fn)
    result: list[str] = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        result.append(name)
    return result


def _derive_param_map(tool_spec: "dict[str, Any]", fn_name: str) -> dict[str, str]:
    """Infer model-arg -> Python-kwarg mapping for *fn_name* and *tool_spec*."""
    fn = TOOL_LIBRARY.get(fn_name)
    if fn is None:
        raise AgentSpecInvalidError(
            f"Tool function {fn_name!r} not found in TOOL_LIBRARY.",
            model=fn_name,
        )

    if tool_spec.get("type") == "custom":
        # Custom tool: the model's argument is raw text delivered as the
        # single `input` kwarg (see Tool(custom_format=...)).
        return {"input": "input"}

    spec_params = _tool_param_names(tool_spec)
    sig_params = _callable_param_names(fn)
    if len(spec_params) > len(sig_params):
        raise AgentSpecInvalidError(
            f"Tool spec for {_tool_name_from_spec(tool_spec)!r} declares "
            f"{len(spec_params)} params but {fn_name} only accepts {len(sig_params)}.",
            model=_tool_name_from_spec(tool_spec) or fn_name,
        )

    return {
        spec_name: sig_params[idx]
        for idx, spec_name in enumerate(spec_params)
        if spec_name != sig_params[idx]
    }


def _build_dispatch_from_tools(tool_specs: list[dict[str, Any]], tools: list[str]) -> dict[str, dict[str, Any]]:
    """Build a tool_dispatch dict from ordered tool specs and TOOL_LIBRARY names."""
    if len(tool_specs) != len(tools):
        raise AgentSpecInvalidError(
            f"'tool_specs' has {len(tool_specs)} entries but 'tools' has {len(tools)}.",
        )

    dispatch: dict[str, dict[str, Any]] = {}
    for tool_spec, fn_name in zip(tool_specs, tools, strict=False):
        if not isinstance(fn_name, str):
            raise AgentSpecInvalidError("'tools' must be a list of TOOL_LIBRARY function names.")
        if fn_name not in TOOL_LIBRARY:
            raise AgentSpecInvalidError(f"Unknown tool function {fn_name!r} in 'tools'.")
        tool_name = _tool_name_from_spec(tool_spec)
        if not tool_name:
            raise AgentSpecInvalidError("Every 'tool_specs' entry must define function.name.")
        dispatch[tool_name] = {
            "python_function": fn_name,
            "param_map": _derive_param_map(tool_spec, fn_name),
        }
    return dispatch


def _default_dispatch_for_tool_specs(tool_specs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return built-in dispatch entries for tool specs whose names are known defaults."""
    dispatch: dict[str, dict[str, Any]] = {}
    for tool_spec in tool_specs:
        tool_name = _tool_name_from_spec(tool_spec)
        entry = _DEFAULT_TOOL_DISPATCH.get(tool_name)
        if entry is None:
            # Legacy tool names resolve to the renamed successor's dispatch entry.
            alias_target = _LEGACY_TOOL_ALIASES.get(tool_name)
            entry = _DEFAULT_TOOL_DISPATCH.get(alias_target) if alias_target else None
        if entry is not None:
            dispatch[tool_name] = copy.deepcopy(entry)
    return dispatch


# A live Session is also accepted wherever create_client needs the original
# connection settings.  These values are runtime objects, not JSON-like spec
# data: cloning them would duplicate callbacks or fail on locks held by the
# journal, a durable sink, a tool executor, or a control server.
_SCHEMA_RUNTIME_KEYS = frozenset({
    "messages", "hooks", "on_event", "durable_sink", "tool_executor", "step_reducer",
})


def _copy_schema_value(key: str, value: Any) -> Any:
    """Copy spec data while passing session/runtime handles through by identity."""
    if key.startswith("_") or key in _SCHEMA_RUNTIME_KEYS:
        return value
    return copy.deepcopy(value)


def _normalize_schema(schema: "dict[str, Any]") -> "dict[str, Any]":
    """Return a schema copy with public tool fields normalized for runtime use.

    Public spec fields retain deep-copy isolation.  Session state and other
    runtime objects are shared with the caller rather than recursively copied.
    """
    normalized = {key: _copy_schema_value(key, value) for key, value in schema.items()}
    tool_specs = normalized.get("tool_specs")
    if tool_specs is None:
        tool_specs = normalized.get("inferred_tool_schema")
    # init_session stores advertised specs under ``tools``; a loaded spec
    # instead uses that key for library function names.  Session identity
    # fields identify the former shape, including a tool-less session.
    tools_value = normalized.get("tools")
    initialized_tools = (
        "session_id" in normalized
        and "messages" in normalized
        and isinstance(tools_value, list)
        and all(isinstance(tool, dict) for tool in tools_value)
    )
    if tool_specs is None:
        tool_specs = tools_value if initialized_tools else []
    tool_specs = cast("list[dict[str, Any]]", tool_specs)
    normalized["tool_specs"] = tool_specs
    normalized["inferred_tool_schema"] = tool_specs

    tools = None if initialized_tools else tools_value
    if tools is not None:
        if not isinstance(tools, list) or any(not isinstance(t, str) for t in tools):
            raise AgentSpecInvalidError("'tools' must be a list of TOOL_LIBRARY function names.")
        normalized["tool_dispatch"] = _build_dispatch_from_tools(tool_specs, tools)
    elif not normalized.get("tool_dispatch"):
        normalized["tool_dispatch"] = _default_dispatch_for_tool_specs(tool_specs)

    return normalized


def _resolve_fn(entry: dict[str, Any]) -> Callable[..., Any] | None:
    """Return the callable from a dispatch entry.

    Supports two shapes:

    * ``{"python_function": "t_read", …}`` — name looked up in
      :data:`~agentknit.tool_library.TOOL_LIBRARY`.
    * ``{"python_function": <callable>, …}`` — used directly.

    Returns ``None`` when the string name is not found.
    """
    pf = entry.get("python_function")
    if pf is None:
        return None
    if callable(pf):
        return cast(Callable[..., Any], pf)
    # string name → look up in TOOL_LIBRARY
    return TOOL_LIBRARY.get(str(pf))


def dispatch(tool_name: str, args: dict[str, Any], tool_dispatch: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Call the Python function mapped to *tool_name* via *tool_dispatch*.

    tool_dispatch entry shape:
      {
        "python_function": "t_update",        # name string (looked up in TOOL_LIBRARY)
        "python_function": <callable>,         # or a direct callable
        "param_map": {"path": "path", "old_str": "old", "new_str": "new"}
      }

    param_map translates model argument names → Python kwarg names.
    Any model arg not in param_map is passed through unchanged.

    Returns ``(text, meta)``.  *text* is written for the model and starts with
    ``ERROR: `` when the call failed; code should test ``meta.get("ok", True)``
    instead of pattern-matching that prefix, and read ``meta["error"]`` for the
    message.  A missing ``"ok"`` key means success — tools only set it when
    something went wrong.
    """
    entry = tool_dispatch.get(tool_name)
    if not entry:
        raise FatalToolDispatchError(f"ERROR: no dispatch entry for tool '{tool_name}'")

    fn = _resolve_fn(entry)

    if fn is None:
        pf = entry.get("python_function", "")
        r = f"ERROR: python_function '{pf}' not found in TOOL_LIBRARY"
        return r, {"result": r, "ok": False, "error": r}

    param_map = entry.get("param_map") or {}
    # Translate model param names → Python kwarg names.
    kwargs = {param_map.get(k, k): v for k, v in args.items()}

    # Derive a human-readable name for error messages
    fn_name = getattr(fn, "__name__", str(fn))

    try:
        result = fn(**kwargs)
    except TypeError as e:
        # Argument mismatch (missing/wrongly-named/unexpected parameter) is
        # the model's fault — describe the expected signature so it can fix
        # and retry the call in the next iteration.
        import inspect
        try:
            sig = str(inspect.signature(fn))
        except (TypeError, ValueError):
            sig = "(...)"
        r = (f"ERROR: invalid arguments for tool {tool_name!r}: {e}. "
             f"Expected signature: {fn_name}{sig}. "
             f"You supplied: {sorted(args.keys())}. "
             f"Correct the argument names/values and call the tool again.")
        return r, {"result": r, "ok": False, "error": r}
    except Exception as e:
        # Internal tool failure — include the exception type (not just
        # str(e)) plus the innermost frames so bugs like "'bool' object has
        # no attribute 'splitlines'" are immediately locatable.
        tb = traceback.extract_tb(sys.exc_info()[2])
        inner = ", ".join(f"{os.path.basename(f.filename)}:{f.lineno} in {f.name}"
                          for f in tb[-3:])
        r = (f"ERROR: tool {tool_name!r} raised {type(e).__name__}: {e} "
             f"({fn_name}(**{kwargs!r}); {inner})")
        return r, {"result": r, "ok": False, "error": r}

    # All library functions return (str, dict); handle plain str just in case.
    if isinstance(result, tuple):
        text, meta = result
        # Coerce non-str results (e.g. a tool returning True instead of a
        # string) — downstream formatters assume str and would crash.
        if not isinstance(text, str):
            text = str(text)
            meta = {**meta, "result": text}
        return text, meta
    return str(result), {"result": str(result)}


# ── schema helpers ────────────────────────────────────────────────────────────

def schema_props(tool: dict[str, Any]) -> dict[str, Any]:
    if tool.get("type") == "custom":
        # Custom tools have a single raw-text `input` argument.
        return {"input": {"type": "string"}}
    fn = tool.get("function") or tool
    params = fn.get("parameters") or {}
    props = params.get("properties")
    if not isinstance(props, dict):
        props = {k: v for k, v in params.items()
                 if isinstance(v, dict) and "type" in v}
    return props


# ── inline-JSON tool-call extraction (multi-call safe) ───────────────────────

_decoder = json.JSONDecoder()

def extract_inline_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    pos = 0
    while pos < len(text):
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = _decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("function_name")
            args = obj.get("arguments") or obj.get("parameters") or {}
            if name and isinstance(args, dict):
                out.append((name, args))
        pos = end
    return out


# ── prompts & display ─────────────────────────────────────────────────────────

def _hhmm(ts: "str | None" = None) -> str:
    """``HH:MM`` local time for an ISO timestamp, or for now when omitted."""
    dt = None
    if ts:
        try:
            dt = datetime.datetime.fromisoformat(ts)
        except ValueError:
            dt = None
    if dt is None:
        dt = datetime.datetime.now()
    return dt.strftime("%H:%M")


def fmt_call(name: str, args: dict[str, Any], ts: "str | None" = None) -> str:
    """One-line rendering of a tool call, prefixed with its ``HH:MM`` time.

    *ts* is the call's ISO timestamp; the current time when omitted (inline
    mode and other callers without a recorded time).
    """
    pretty = ", ".join(f"{k}={v!r}" for k, v in args.items())
    if len(pretty) > 400:
        pretty = pretty[:400] + "…"
    return f"{DIM}{_hhmm(ts)}{RESET} {CYAN}{BOLD}▶ {name}({pretty}){RESET}"

def fmt_usage(usage: object, *, compaction_trigger: int | None = None,
              prompt_tokens_known: bool = True) -> str:
    """One-line, human-readable token/cache breakdown for a single completion.

    With ``prompt_tokens_known=False`` the input side is rendered ``prompt ?``
    rather than ``prompt 0``: a backend that reports no input accounting is not
    the same as one that genuinely sent no prompt, and a confident zero also
    makes the compaction percentage read 0% forever.
    """
    prompt      = getattr(usage, "prompt_tokens", 0) or 0
    completion  = getattr(usage, "completion_tokens", 0) or 0
    total       = getattr(usage, "total_tokens", 0) or 0
    cached      = getattr(usage, "cached_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_tokens", 0) or 0
    reasoning = getattr(usage, "reasoning_tokens", 0) or 0

    prompt_part = "prompt ?" if not prompt_tokens_known else f"prompt {prompt:,}"
    if cached and prompt_tokens_known:
        pct = (cached / prompt * 100) if prompt else 0
        prompt_part += f" ({cached:,} cached, {pct:.0f}%)"
    parts = [prompt_part]
    if cache_write:
        parts.append(f"cache-write {cache_write:,}")
    if compaction_trigger and prompt_tokens_known:
        compact_pct = (prompt / compaction_trigger * 100) if compaction_trigger else 0
        parts.append(f"compact {compact_pct:.0f}%")
    parts.append(f"completion {completion:,}")
    if reasoning:
        parts.append(f"reasoning {reasoning:,}")
    parts.append(f"total {total:,}")
    return "  |  ".join(parts)


def fmt_session_totals(totals: "dict[str, int]", *,
                       prompt_tokens_known: bool = True) -> str:
    """Running token totals for a whole session.

    Mirrors :func:`fmt_usage`: a backend that reports no input accounting
    renders ``prompt ?`` rather than a confident ``prompt 0``, so the summary
    cannot contradict the per-call lines above it.
    """
    prompt_part = (f"prompt {totals['prompt']:,}" if prompt_tokens_known
                   else "prompt ?")
    cached = totals.get("cached", 0)
    if cached and prompt_tokens_known:
        prompt_part += f"  |  cached {cached:,}"
    reasoning = totals.get("reasoning", 0)
    reasoning_part = f"  |  reasoning {reasoning:,}" if reasoning else ""
    return f"{prompt_part}  |  completion {totals['completion']:,}{reasoning_part}"


def _last_message_age_seconds(session: Session) -> float | None:
    """Seconds since the last message in the session, or None if unmeasurable.

    When resuming a session after a break, the provider's prefix cache may
    have expired (OpenAI caches live ~5–10 min, Anthropic ~5 min).  This
    lets the caller distinguish a genuine cache miss from a cold resume.
    """
    messages = session.get("messages") or []
    last_ts = None
    for msg in reversed(messages):
        ts = msg.get("ts") if isinstance(msg, dict) else None
        if ts:
            last_ts = ts
            break
    if not last_ts:
        return None
    try:
        last_dt = datetime.datetime.fromisoformat(last_ts)
    except (ValueError, TypeError):
        return None
    now = datetime.datetime.now().astimezone()
    # Old transcripts may carry naive stamps; assume they were local time.
    if last_dt.tzinfo is None:
        last_dt = last_dt.astimezone()
    return (now - last_dt).total_seconds()


def _cache_ttl_seconds(session: Session) -> float:
    """The session's effective prefix-cache TTL, in seconds.

    ``session["cache_ttl_seconds"]`` when the face/spec declared one, else
    :data:`DEFAULT_CACHE_TTL_SECONDS`.  This is the horizon over which the
    provider's prefix cache is assumed to live: resuming after it means a
    full cache re-write (input price paid again), which strict cache-proof
    mode treats as a "cold" resume rather than a caching failure.
    """
    ttl = session.get("cache_ttl_seconds")
    try:
        ttl_f = float(ttl) if ttl is not None else 0.0
    except (TypeError, ValueError):
        return float(DEFAULT_CACHE_TTL_SECONDS)
    return ttl_f if ttl_f > 0 else float(DEFAULT_CACHE_TTL_SECONDS)


def _cache_warmth(session: Session, now: float | None = None) -> "dict[str, Any] | None":
    """How much prefix-cache lifetime is left, or None when unmeasurable.

    Warmth is anchored on the last observed cache activity — a cache read
    *or* write renews the provider's entry (Kimi renews on hit; OpenAI and
    DeepSeek refresh on any matching request) — so ``_cache_last_proof_ts``
    is stamped whenever a usage block proves caching worked.  Returns a
    dict with ``ttl_seconds`` and ``expires_in`` (seconds left; negative
    once certainly expired) for ``/usage`` and the TUI status bar; ``None``
    when no cache activity has been observed yet.
    """
    last = session.get("_cache_last_proof_ts")
    if not last:
        return None
    now = time.time() if now is None else now
    ttl = _cache_ttl_seconds(session)
    return {"ttl_seconds": ttl, "expires_in": ttl - (now - float(last))}


def _enforce_cache_proof(session: Session, usage: object) -> None:
    """Fail closed at the start of the session; warn-and-continue afterwards.

    Strict cache mode only *raises* when the very first LLM call exposes no
    cache-proof field: caching is then not working at all, and aborting is
    cheap because nothing beyond one call has been paid for.  From the
    second call on, the token price has already been paid, so a missing
    cache proof is downgraded to a ``cache_proof_missing`` warning event and
    the turn continues automatically.  ``session["_cache_status"]`` is set
    to ``"missing"`` so a UI can show a temporary status-bar warning; it
    flips to ``"ok"`` (clearing the warning) as soon as any call reports a
    cache read or write.

    A resumed session whose last message is older than the session's
    prefix-cache TTL (:data:`DEFAULT_CACHE_TTL_SECONDS` unless
    ``cache_ttl_seconds`` is declared) is assumed to be a *cold resume*:
    the provider's prefix cache has expired through no fault of the caller,
    so the first post-resume call is allowed to miss without even a warning
    escalation.  A dim notice is emitted instead so the output is not broken.

    Below ``session["min_cacheable_tokens"]`` prompt tokens, providers cache
    nothing by design (e.g. Anthropic Claude Haiku ~4096, GPT-5.6-class
    ~1024) — such calls report ``cached_tokens == 0`` even though caching
    works fine for larger prompts.  If the current call's prompt is below
    that floor, a zero-cache response is treated as expected and skipped
    rather than warned about.  See :data:`DEFAULT_MIN_CACHEABLE_TOKENS`.

    With ``session["reports_cache_on_hit_only"]`` the provider omits its cache
    fields on a miss (Kimi), so their absence from a counted prompt reads as
    "0 cached tokens" at any prompt size.  A first call that misses
    passes; later misses still warn.
    """
    if not session.get("strict_cache_proof", True):
        return

    # Some backends report no input accounting at all -- Cursor's protocol, for
    # instance, never sends a prompt token count. Cache proof is then not
    # "failing", it is unmeasurable, and the honest response is to say so once
    # rather than make the caller disable the check wholesale (which would also
    # hide a genuine regression on every other provider).
    if not session.get("reports_prompt_tokens", True):
        if not session.get("_cache_unmeasurable_warned"):
            session["_cache_unmeasurable_warned"] = True
            session["_cache_status"] = "unmeasurable"
            notice = (
                f"{DIM}This backend reports no prompt-token accounting, so prefix "
                f"caching cannot be verified; strict cache proof is inactive.{RESET}"
            )
            _emit(session, "cache_unmeasurable", fmt=notice)
        return

    has_cache_proof = getattr(usage, "has_cache_proof", False)
    cached_tokens = getattr(usage, "cached_tokens", 0) or 0
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    cache_creation = getattr(usage, "cache_creation_tokens", 0) or 0

    # Absent cache fields mean a miss here, not missing accounting.  A response
    # without even a prompt count carries no usage at all and proves nothing.
    if session.get("reports_cache_on_hit_only", False) and prompt_tokens > 0:
        has_cache_proof = True

    # A genuine cache read or write proves prefix caching works; remember it
    # so any temporary "no cache proof" status-bar warning can clear itself.
    if has_cache_proof and (cached_tokens > 0 or cache_creation > 0):
        session["_cache_status"] = "ok"
        # Cache warmth anchor: every read or write renews the provider's
        # cache entry (Kimi renews on hit; OpenAI/DeepSeek refresh on any
        # matching request), so TTL countdown restarts from here.
        session["_cache_last_proof_ts"] = time.time()

    # Beginning of the session: the first call must expose cache accounting,
    # otherwise strict cache mode cannot work at all.  Aborting here is
    # cheap — nothing beyond this call has been paid for.  Providers with a
    # minimum cacheable prefix (session["min_cacheable_tokens"]) are exempt
    # when the first prompt is below that floor: their cache silently skips
    # small prompts, so the absence of accounting is expected, not broken.
    if session.get("llm_call_count", 0) <= 1:
        if not has_cache_proof and cache_creation <= 0:
            min_cacheable = session.get("min_cacheable_tokens", DEFAULT_MIN_CACHEABLE_TOKENS) or 0
            if min_cacheable and prompt_tokens < min_cacheable:
                return
            raise CacheProofError(
                "Strict cache mode requires explicit cache accounting from the server "
                "on the first LLM call, but this response exposed no cache-proof field."
            )
        return

    # Detect a cold resume: the caller paused long enough that the provider's
    # prefix cache has surely expired.  Don't break the turn for something
    # outside the caller's control; warn once instead.
    age = _last_message_age_seconds(session)
    cold_resume = age is not None and age > _cache_ttl_seconds(session)
    if cold_resume and not (has_cache_proof and cached_tokens > 0):
        notice = (
            f"{DIM}Prefix cache expired (last message {int(age or 0)}s old); "
            f"this turn was not served from cache and will re-process the prompt.{RESET}"
        )
        _emit(session, "cache_cold", age=int(age or 0), ttl=int(_cache_ttl_seconds(session)),
              fmt=notice)
        session["_cache_cold_warned"] = True
        return

    if not has_cache_proof:
        # Past the first call the token price is already paid; aborting would
        # only waste it.  Continue automatically with a temporary warning.
        session["_cache_status"] = "missing"
        notice = (
            f"{YEL}⚠ No cache accounting from the server after the first call; "
            f"continuing without strict cache proof (tokens for this turn are "
            f"already paid). Warning clears on the next observed cache hit.{RESET}"
        )
        _emit(session, "cache_proof_missing", cached_tokens=cached_tokens,
              prompt_tokens=prompt_tokens, fmt=notice)
        return
    if cached_tokens <= 0 and cache_creation <= 0:
        min_cacheable = session.get("min_cacheable_tokens", DEFAULT_MIN_CACHEABLE_TOKENS) or 0
        if min_cacheable and prompt_tokens < min_cacheable:
            notice = (
                f"{DIM}No cache hit, but prompt ({prompt_tokens} tokens) is below the "
                f"provider's minimum cacheable prefix ({min_cacheable} tokens); "
                f"not a caching failure.{RESET}"
            )
            _emit(session, "cache_below_minimum", prompt_tokens=prompt_tokens,
                  min_cacheable_tokens=min_cacheable, fmt=notice)
            return
        # Some servers only cache eligible prefixes of at least N tokens (e.g.
        # Anthropic Claude Haiku ~4096, GPT-5.6-class models ~1024). Configure
        # session["min_cacheable_tokens"] to that floor to avoid warning on
        # legitimately small prompts.  As above, warn instead of aborting —
        # the turn's tokens are already paid for.
        session["_cache_status"] = "missing"
        notice = (
            f"{YEL}⚠ No cache hit after the first call "
            f"(prompt {prompt_tokens:,} tokens); continuing without strict cache "
            f"proof. Warning clears on the next observed cache hit.{RESET}"
        )
        _emit(session, "cache_proof_missing", cached_tokens=cached_tokens,
              prompt_tokens=prompt_tokens, fmt=notice)
        return
    if cached_tokens <= 0 and cache_creation > 0:
        # A cache WRITE is just as much proof that prefix caching works: this is
        # the first call whose prefix crossed the provider's minimum cacheable
        # size, so the cache is being populated rather than read. The next call
        # in the same session will read it back.
        notice = (
            f"{DIM}Prefix cache written this call ({cache_creation:,} tokens); "
            f"the next call will read it back.{RESET}"
        )
        _emit(session, "cache_written", cache_creation_tokens=cache_creation, fmt=notice)


def fmt_result(text: str, streamed: bool = False) -> str:
    if streamed:
        # Output was already streamed to console in real-time; just show a
        # short summary instead of repeating the full content.
        return DIM + "  (output streamed above)" + RESET
    lines = text.splitlines()
    head = lines[:40]
    tail = f"\n{DIM}  … ({len(lines)-40} more lines){RESET}" if len(lines) > 40 else ""
    return DIM + "\n".join("  " + line for line in head) + RESET + tail


def fmt_read_result_with_command(command: str, text: str, streamed: bool = False) -> str:
    reminder = f"{YEL}{BOLD}  shell output from:{RESET} {YEL}{command}{RESET}\n"
    return reminder + fmt_result(text, streamed=streamed)


def inline_system_prompt(tools: list[dict[str, Any]]) -> str:
    examples = []
    for tool in tools:
        if tool.get("type") == "custom":
            # Custom tools have a raw-text argument; the inline JSON
            # protocol carries it as the "input" string.
            examples.append(json.dumps(
                {"name": tool.get("name", "?"), "arguments": {"input": "<text>"}}))
            continue
        fn = tool.get("function") or tool
        name = fn.get("name", "?")
        arg_obj = {k: f"<{k}>" for k in schema_props(tool)}
        examples.append(json.dumps({"name": name, "arguments": arg_obj}))
    return (
        "Tool calls are made by responding with a single JSON object on its "
        "own line:\n"
        + "\n".join(examples) + "\n\n"
        "After each call you will receive the result. When the task is done, "
        "respond with a plain-text summary.\n"
    )


def _git_config_value(key: str) -> "str | None":
    """Read one git config value; None when git or the value is absent."""
    import subprocess
    try:
        out = subprocess.run(
            ["git", "config", "--get", key],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = out.stdout.strip()
    return value or None


def _git_root() -> Path:
    """Root of the enclosing git work tree, or cwd when not in one."""
    import subprocess
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return Path.cwd()
    root = out.stdout.strip()
    return Path(root) if root else Path.cwd()


def _git_status_block() -> "str | None":
    """Git status lines for the system prompt; None outside a git repo."""
    import subprocess
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=5,
        )
        if inside.returncode != 0:
            return None
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        ).stdout.splitlines()
        recent_commits = subprocess.run(
            ["git", "log", "-5", "--pretty=format:%h %s"],
            capture_output=True, text=True, timeout=5,
        ).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = [f"Git: on branch {branch or '(unknown)'}"]
    if recent_commits:
        lines.append("  recent commits:")
        lines.extend(f"    {line}" for line in recent_commits if line.strip())
    if changed:
        lines.append(f"  changed files ({len(changed)}):")
        lines.extend(f"    {line}" for line in changed[:20])
        if len(changed) > 20:
            lines.append(f"    … ({len(changed) - 20} more)")
    else:
        lines.append("  working tree clean")
    return "\n".join(lines)


def _scratchpad_dir(cwd: Path) -> Path:
    """Per-working-directory scratchpad under the temp dir.

    Slugged with the basename plus a short hash of the full path so two
    projects sharing a directory name never collide.
    """
    import hashlib
    import tempfile
    digest = hashlib.sha1(str(cwd).encode()).hexdigest()[:8]
    return Path(tempfile.gettempdir()) / f"agentknit-scratchpad-{cwd.name}-{digest}"


# ── change awareness ──────────────────────────────────────────────────────────

def _git_state_digest() -> "str | None":
    """One-line digest of the git state: branch, HEAD, dirty file list.

    The point is not to be readable — the full block is already in the
    system prompt — but to be *cheap to compare* between turns: identical
    digests mean the git ground has not moved.  ``None`` outside a repo.
    """
    import subprocess
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=5,
        )
        if inside.returncode != 0:
            return None
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return f"branch={branch or '?'} head={head or '?'}\n{status}"


def _stat_file(path: str) -> "tuple[int, int] | None":
    """(mtime_ns, size) of *path*, or None when it cannot be stat'd."""
    try:
        st = os.stat(os.path.expanduser(path))
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _watched_file_changes(session: Session) -> "list[str]":
    """Files among the session's watched set whose bytes moved on disk.

    Compares each file's (mtime_ns, size) against the reading recorded the
    last time this session observed it — after a tool call that read or
    wrote it.  A change means the file moved *outside* this session's tool
    calls: the tool path records the post-tool state immediately after the
    write, so the session's own edits do not show up here.
    """
    watch: "dict[str, tuple[int, int] | None]" = session.get(
        "_awareness_file_watch") or {}
    changed: list[str] = []
    for path, known in watch.items():
        now = _stat_file(path)
        if now is not None and known is not None and now != known:
            changed.append(path)
        # A vanished file is not a change the model can act on; a newly
        # appearing one was never known.  Both leave the watch as is.
        if now is not None:
            watch[path] = now
    return changed


def _watch_files(session: Session, paths: "list[str] | None") -> None:
    """Start/refresh watching *paths* (file args of a tool call that ran)."""
    if not paths:
        return
    watch = session.setdefault("_awareness_file_watch", {})
    for path in paths:
        if isinstance(path, str) and path:
            stat = _stat_file(path)
            if stat is not None:
                watch[path] = stat


def _ground_moved_preamble(session: Session) -> "str | None":
    """Turn-opening note when the repository ground moved, else None.

    Two detectors, both compared against the state at the last observation:
    the git digest (branch, HEAD, working tree) and the (mtime, size) of
    files this session has read or written through its tools.  The note
    lists what moved and states provenance honestly: files listed changed
    outside this session's tool calls, but *who* wrote them cannot be
    determined from a stat.
    """
    if not session.get("change_awareness_enabled"):
        return None
    notes: list[str] = []
    git_digest = _git_state_digest()
    if git_digest is not None and git_digest != session.get("_awareness_git_digest"):
        if session.get("_awareness_git_digest") is not None:
            notes.append("git state changed (branch, commits and/or working tree)")
        session["_awareness_git_digest"] = git_digest
    changed_files = _watched_file_changes(session)
    if changed_files:
        notes.append("files changed outside this session's tool calls "
                     "(the writer cannot be determined from a stat — it may "
                     "be the user, a formatter or a background process): "
                     + ", ".join(sorted(changed_files)))
    if not notes:
        return None
    note = ("<ground_moved>" + "; ".join(notes)
            + ". Re-read what you rely on before editing; your mental model "
              "may be stale.</ground_moved>")
    _emit(session, "ground_moved", git_changed=notes[0].startswith("git state"),
          files=changed_files or None, fmt=None)
    return note


# ── hooks integration ─────────────────────────────────────────────────────────

def _hooks_enabled(session: Session) -> bool:
    """True when the session has hooks and they are not disabled."""
    return bool(session.get("hooks_enabled", True)) and bool(session.get("hooks"))


def _hook_notify(session: Session) -> "Callable[[str, dict[str, Any]], None]":
    """Event callback for hook infrastructure messages (status/warning)."""
    def _notify(event_type: str, data: dict[str, Any]) -> None:
        _emit(session, event_type, **data)
    return _notify


def _fire_hooks(session: Session, event: str, matcher_values: "list[str]" = [],
                **extra: Any) -> HookDecision:
    """Run the session's matching hooks for *event*; never raises.

    Builds the common input payload (the shared Claude/Codex field set plus
    agentknit aliases), dispatches through :func:`agentknit.hooks.run_hooks`,
    surfaces ``systemMessage`` and errors as ``hook_warning`` events and
    ``hook_error`` log records, and queues ``additionalContext`` as pending
    model-facing context.  Returns the combined decision (an empty
    ``HookDecision`` when hooks are disabled or none match).
    """
    if not _hooks_enabled(session):
        return HookDecision()
    cwd = str(session.get("_cwd") or Path.cwd())
    payload: dict[str, Any] = {
        "session_id": session.get("session_id", ""),
        "transcript_path": str(session.get("log_path") or "") or None,
        "cwd": cwd,
        "hook_event_name": event,
        "model": session.get("model", ""),
        "permission_mode": "dontAsk" if session.get("non_interactive") else "default",
        "scratchpad_dir": str(_scratchpad_dir(Path(cwd))),
        "prompt_id": (session.get("_hook_state") or {}).get("turn_id"),
    }
    payload.update(extra)
    state = session.setdefault("_hook_state", {})
    decision = _run_hooks(
        session.get("hooks") or [], event, payload,
        cwd=cwd, matcher_values=matcher_values, state=state,
        spill_dir=session.get("session_dir") or (session.get("log_path") or Path()).parent,
        notify=_hook_notify(session),
    )
    if decision.error:
        _emit(session, "hook_warning", text=decision.error,
              fmt=f"{YEL}⚠ hook error: {decision.error}{RESET}")
        _log(session, {"type": "hook_error", "event": event,
                       "error": decision.error,
                       "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
    if decision.system_message and decision.error != decision.system_message:
        _emit(session, "hook_warning", text=decision.system_message,
              fmt=f"{YEL}[hook] {decision.system_message}{RESET}")
    if decision.additional_context:
        state.setdefault("pending_context", []).append(decision.additional_context)
    return decision


def _hook_tool_payload_fields(session: Session, name: str, args: dict[str, Any],
                              call_id: str) -> dict[str, Any]:
    """Event-specific fields for PreToolUse / PostToolUse."""
    return {
        "tool_name": canonical_tool_name(name),
        "agentknit_tool_name": name,
        "tool_input": args,
        "tool_use_id": call_id,
    }


def _drain_pending_hook_context(session: Session) -> str | None:
    """Pop queued ``additionalContext`` from async hooks, if any."""
    state = session.get("_hook_state") or {}
    queued = state.pop("async_results", None) or []
    texts = [q["context"] for q in queued if q.get("context")]
    for q in queued:
        if q.get("system_message") and not _hooks_enabled(session):
            pass
    if not texts:
        return None
    return "\n".join(texts)


def _cpu_count() -> "int | None":
    """Usable cores: scheduler affinity when available, else os.cpu_count()."""
    import os
    try:  # Linux containers: affinity may be lower than the machine's cores.
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()


def _total_ram_gib(meminfo: "Path | None" = None) -> "float | None":
    """Total physical RAM in GiB, best-effort and dependency-free."""
    try:  # Linux.
        with (meminfo or Path("/proc/meminfo")).open() as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kib = float(line.split()[1])
                    return kib / (1024 * 1024)
    except OSError:
        pass
    try:  # macOS.
        import subprocess
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                             text=True, timeout=5)
        if out.returncode == 0:
            return int(out.stdout.strip()) / (1024 ** 3)
    except Exception:
        pass
    return None


def environment_context(model: str, version: "str | None" = None,
                        enabled: "dict[str, bool] | None" = None,
                        session_id: "str | None" = None,
                        session_file: "str | Path | None" = None) -> str:
    """Build the environment-awareness block appended to the system prompt.

    Covers (per issue #31): user identity, git status, working directory,
    OS/architecture, CPU/RAM, current date & timezone, scratchpad dir,
    model identity, session identity.

    *enabled* is the session's awareness flag map; the ``user``, ``system``
    and ``git`` types gate the corresponding lines.  ``None`` means all on
    (backward-compatible signature for direct callers).

    *session_id* / *session_file* add the session identity line (id and
    transcript path) under the ``system`` gate; omitted when ``None``.
    """
    import getpass
    import platform

    on = enabled or {}

    lines = ["## Environment"]

    # User identity: unix name + git identity when configured.
    if on.get("user", True):
        try:
            unix_name = getpass.getuser()
        except Exception:
            unix_name = None
        git_name = _git_config_value("user.name")
        git_email = _git_config_value("user.email")
        identity = ""
        if unix_name:
            identity += f"unix user: {unix_name}"
        if git_name or git_email:
            git_id = " ".join(x for x in (git_name, f"<{git_email}>" if git_email else "") if x)
            identity += ("; " if identity else "") + f"git identity: {git_id}"
        if identity:
            lines.append(f"User: {identity}")

    if on.get("git", True):
        git_block = _git_status_block()
        if git_block:
            lines.append(git_block)

    if on.get("system", True):
        lines.append(f"Working directory: {Path.cwd()}")
        lines.append(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
        cpus = _cpu_count()
        if cpus:
            lines.append(f"CPU cores: {cpus}")
        ram = _total_ram_gib()
        if ram:
            lines.append(f"RAM: {ram:.1f} GiB")

        now = datetime.datetime.now().astimezone()
        lines.append(f"Current date/time: {now.strftime('%Y-%m-%d %H:%M:%S')} "
                     f"({now.tzname() or 'local'} timezone)")

        scratchpad = _scratchpad_dir(Path.cwd())
        scratchpad.mkdir(parents=True, exist_ok=True)
        lines.append(f"Scratchpad (for temporary files): {scratchpad}")

        model_line = f"Model: {model}"
        if version:
            model_line += f" (version {version})"
        lines.append(model_line)

        # Session identity: id and transcript path of this very session.
        if session_id:
            session_line = f"Session: {session_id}"
            if session_file:
                session_line += f" (transcript: {session_file})"
            lines.append(session_line)

        # Harness identity: local import avoids a circular import with __init__.
        from . import __version__ as _harness_version
        lines.append(f"Harness: agentknit {_harness_version}")

    lines.append("")

    lines.append(attribution_block(model))

    return "\n".join(lines)


def attribution_block(model: str) -> str:
    """Git/PR attribution instructions appended to the system prompt."""
    return (
        "## Attribution\n"
        "Attribution for git commits and pull requests you create from here on:\n"
        "- End git commit messages with:\n"
        f"Co-Authored-By: agentknit+{model} <agentknit+{model}@monperrus.com>\n"
        "- End pull request descriptions with:\n"
        "🤖 Generated with [agentknit](https://github.com/monperrus/agentknit)"
    )


class BackgroundWake(Exception):
    """Raised by :func:`read_repl_input` when its *wake* predicate fires.

    The REPL catches it and runs a turn on the background event instead of on
    user input — this is how a finished ``nohup`` execution pings the model
    while the user sits idle at the prompt.
    """


def read_repl_input(prompt: str, *, wake: "Callable[[], bool] | None" = None) -> str:
    """Read one REPL task, coalescing multiline clipboard paste into one turn.

    With *wake*, the wait for the first keystroke is polled: as soon as the
    predicate returns True the prompt is erased and :class:`BackgroundWake` is
    raised.  A half-typed line is never stolen — the poll only runs while
    stdin has nothing to read.
    """
    # Do not use input() here. With readline enabled, input() can read ahead
    # into readline's private buffer. select() cannot see those buffered paste
    # lines, so a multiline paste was split into separate REPL turns.
    print(prompt.replace("\x01", "").replace("\x02", ""), end="", flush=True)
    if wake is not None:
        while not select.select([sys.stdin], [], [], REPL_WAKE_POLL_S)[0]:
            if wake():
                sys.stdout.write("\r\033[K")   # erase the prompt we just drew
                sys.stdout.flush()
                raise BackgroundWake
    first_line = sys.stdin.readline()
    if first_line == "":
        raise EOFError

    text = first_line.rstrip("\n")
    # Backslash continuation: "foo \" + Enter keeps the prompt open for the
    # next line, like a shell.  This is the deliberate way to hand-type a
    # newline — terminals send the same byte for Enter with and without
    # Shift/Ctrl/Alt held, so there is nothing to intercept for those combos.
    while text.endswith("\\"):
        text = text[:-1]
        cont = sys.stdin.readline()
        if cont == "":
            break
        text += "\n" + cont.rstrip("\n")
    # If paste arrives line-by-line, keep draining until input has been idle briefly.
    while select.select([sys.stdin], [], [], PASTE_IDLE_TIMEOUT_S)[0]:
        line = sys.stdin.readline()
        if line == "":
            break
        text += "\n" + line.rstrip("\n")
    text = text.rstrip("\n")
    if text:
        readline.add_history(text)
    return text


def print_session_history(session: Session) -> None:
    """Replay a resumed session's conversation to the console."""
    structured = session["structured"]
    sep = "─" * 56
    print(f"{DIM}{sep}{RESET}\n")
    for msg in session["messages"]:
        role    = msg.get("role")
        content = msg.get("content") or ""

        if role == "system":
            continue

        if role == "user":
            # Non-structured mode injects tool results as user messages.
            if not structured and content.startswith("Tool results:\n"):
                for block in content[len("Tool results:\n"):].split("\n\n"):
                    block = block.strip()
                    if block:
                        body = block.split("] ", 1)[1] if (block.startswith("[") and "] " in block) else block
                        print(fmt_result(body))
            else:
                print(f"{BOLD}>{RESET} {content}")

        elif role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                for tc in tool_calls:
                    custom = tc.get("custom")
                    if custom:
                        # Custom tool call: raw text input, no JSON args.
                        print(fmt_call(custom.get("name", "?"),
                                       {"input": custom.get("input", "")},
                                       msg.get("ts")))
                        continue
                    fn   = tc.get("function") or {}
                    name = fn.get("name", "?")
                    try:
                        args = json.loads(fn.get("arguments", "{}"))
                    except json.JSONDecodeError:
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    print(fmt_call(name, args, msg.get("ts")))
            elif content:
                if not structured:
                    calls = extract_inline_calls(content)
                    if calls:
                        for name, args in calls:
                            print(fmt_call(name, args))
                        continue
                print(f"\n{GREEN}{BOLD}» {RESET}{content.strip()}\n")

        elif role == "tool":
            print(fmt_result(content))

    print(f"{DIM}{sep}{RESET}\n")


# ── logging ───────────────────────────────────────────────────────────────────

def _open_log(model: str, session_id: str, session_dir: str | Path | None = None) -> Path:
    now = datetime.datetime.now()
    if session_dir is not None:
        path = Path(session_dir) / "events.jsonl"
    else:
        path = (LOG_BASE / safe_model_name(model)
                         / now.strftime("%Y-%m-%d")
                         / f"{now.strftime('%H%M%S')}_{session_id}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _token_awareness_injection(session: Session, usage: object) -> str | None:
    """Model-facing countdown text to suffix onto the next tool result.

    Derived exclusively from the server-reported prompt size of the last
    call — never padded or fabricated (a fake counter is a bug, not a
    feature).  Returns None when the feature is off, when usage data is
    missing, or when this call is skipped by ``update_every``.
    """
    if not session.get("token_awareness_enabled"):
        return None
    prompt_tok = getattr(usage, "prompt_tokens", 0) or 0
    if prompt_tok <= 0:
        return None
    budget = session.get("token_awareness_budget_tokens", 0) or 0
    if budget <= 0:
        return None
    update_every = max(1, session.get("token_awareness_update_every", 1) or 1)
    if session.get("llm_call_count", 0) % update_every != 0:
        return None
    remaining = max(0, budget - prompt_tok)
    reminder_threshold = session.get("token_awareness_reminder_tokens", 0) or 0
    # Edge-triggered: fire the checkpoint reminder once when remaining
    # crosses below the threshold; re-arm after it rises back above
    # (post-compaction, the countdown re-opens naturally).
    last_remaining = session.get("token_awareness_last_remaining")
    below = remaining < reminder_threshold
    crossed = below and not (
        last_remaining is not None and last_remaining < reminder_threshold)
    session["token_awareness_last_remaining"] = remaining
    _emit(session, "token_budget", used=prompt_tok, budget=budget,
          remaining=remaining, below_reminder_threshold=below,
          fmt=f"{DIM}{MAG}[budget] {remaining:,}/{budget:,} tokens remaining"
              f"{' (below reminder threshold)' if below else ''}{RESET}")
    warning = (f"<system_warning>Token usage: {prompt_tok}/{budget}; "
               f"{remaining} remaining</system_warning>")
    if crossed:
        warning += "\n" + _TOKEN_AWARENESS_REMINDER.format(remaining=remaining)
    return warning


def fmt_duration(seconds: float) -> str:
    """Format a measured duration the way a human (or a model) reads it.

    Sub-second readings keep millisecond precision (tool calls are often
    that fast); longer ones degrade gracefully to ``9.4s`` / ``42s`` /
    ``14m22s`` / ``2h05m``.
    """
    seconds = max(0.0, seconds)
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 10:
        return f"{seconds:.1f}s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m{s:02d}s"
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h{rem // 60:02d}m"


def _epoch_from_iso(ts: str | None) -> float | None:
    """Epoch seconds for an ISO timestamp written by this module, or None.

    Naive stamps from older transcripts are read as local time.
    """
    if not ts:
        return None
    try:
        dt = datetime.datetime.fromisoformat(ts)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt.timestamp()


def _parse_iso_local(ts: str) -> datetime.datetime:
    """Parse an ISO stamp; naive values (older caches) read as local time."""
    dt = datetime.datetime.fromisoformat(ts)
    return dt if dt.tzinfo is not None else dt.astimezone()


def _iso_stamp(epoch: float) -> str:
    """Local ISO-8601 timestamp (millisecond precision, with UTC offset)."""
    return (datetime.datetime.fromtimestamp(epoch)
            .astimezone().isoformat(timespec="milliseconds"))


def _time_awareness_preamble(session: Session) -> str | None:
    """Model-facing timing line to open a turn with, or None when disabled.

    Three measured numbers, every turn, no reasoning required: how long the
    session has been running, how long the last tool call took, and how much
    wall time passed since the model's previous message (i.e. how long the
    human was away).  Never estimated, never padded.
    """
    if not session.get("time_awareness_enabled"):
        return None
    now = time.time()
    started = session.get("time_awareness_started_at") or now
    elapsed = now - started
    last_tool_ms = session.get("time_awareness_last_tool_ms")
    last_reply_at = session.get("time_awareness_last_reply_at")
    since_reply = None if not last_reply_at else now - last_reply_at
    line = ("session elapsed: " + fmt_duration(elapsed)
            + " · last tool: "
            + (fmt_duration(last_tool_ms / 1000) if last_tool_ms is not None
               else "n/a")
            + " · wall since your previous message: "
            + (fmt_duration(since_reply) if since_reply is not None else "n/a"))
    _emit(session, "session_time",
          elapsed_seconds=round(elapsed, 3),
          last_tool_ms=last_tool_ms,
          since_previous_message_seconds=(None if since_reply is None
                                          else round(since_reply, 3)),
          fmt=None)
    return f"<session_time>{line}</session_time>"


def _tool_timing_footer(session: Session) -> str | None:
    """ISO-8601 stamp for the tool call that just ran, consumed once.

    The span is recorded by :func:`_handle_tool_call` around the dispatch
    itself, so it measures the tool, not the turn plumbing around it.
    """
    span = cast("dict[str, Any]", session).pop(
        "_time_awareness_pending_tool_span", None)
    if span is None:
        return None
    if not (session.get("time_awareness_enabled")
            and session.get("time_awareness_tool_timestamps", True)):
        return None
    started, ended = span
    return (f'<tool_time start="{_iso_stamp(started)}" '
            f'end="{_iso_stamp(ended)}" '
            f'duration="{fmt_duration(ended - started)}" />')


def _awareness_checklist(session: Session) -> None:
    """Emit the startup situational-awareness checklist, one line per type.

    Console output (default event handler) reads ``👤 user awareness: ✅``
    for an enabled type and ``👤 user awareness: ❌`` when its flag is off,
    in article order: user, system, git, time, token, change.  Each sense
    leads with its emoji (see ``AWARENESS_EMOJI``) and reports ✅/❌ rather
    than check/off so the checklist reads at a glance.
    """
    status = {t: bool(session.get(f"{t}_awareness_enabled", True))
              for t in AWARENESS_TYPES}
    fmt = "\n".join(
        f"{AWARENESS_EMOJI[t]} {t} awareness: {'✅' if on else '❌'}"
        for t, on in status.items())
    _emit(session, "awareness_checklist", status=status, fmt=fmt)


# Records that only frame a session.  A session that logs nothing else never
# received a task, so it leaves no transcript at all (see _log).
_LIFECYCLE_RECORDS = frozenset({
    "session_start", "session_resumed", "session_restored",
    "journal_recovered", "session_end",
})


def _log(session: Session, record: "dict[str, Any]") -> None:
    record["ts"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    record["cwd"] = os.getcwd()
    records = [record]
    # Lifecycle records are held back until the first record of substance
    # (user message, tool call, ...): sessions opened and closed without a
    # task used to leave thousands of empty transcripts behind.
    pending = session.get("_log_pending")
    if pending is not None:
        if record.get("type") in _LIFECYCLE_RECORDS:
            pending.append(record)
            return
        session["_log_pending"] = None
        records = pending + records
    with session["log_path"].open("a") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        if session.get("_durable_capture"):
            f.flush()
            os.fsync(f.fileno())


def _persist_record(session: Session, record: "dict[str, Any]") -> None:
    """Commit one lifecycle record before its producer exposes it.

    The built-in journal is the authoritative recovery stream.  An optional
    caller sink receives the same record synchronously, allowing a consumer
    to mirror or replace storage without patching agent internals.
    """
    journal = session.get("_journal")
    if session.get("_durable_capture") and journal is not None:
        journal.append(record)
    sink = session.get("durable_sink")
    if sink is not None and sink is not journal:
        sink.append(dict(record))


def _write_journal_record(session: Session, record: "dict[str, Any]") -> None:
    """Write a recovery record and mirror it to the optional public sink."""
    journal = session.get("_journal")
    if journal is not None:
        journal.append(record)
    sink = session.get("durable_sink")
    if sink is not None and sink is not journal:
        sink.append(dict(record))


def _snapshot_path(model: str, session_id: str,
                   session_dir: str | Path | None = None) -> Path:
    if session_dir is not None:
        return Path(session_dir) / "messages.json"
    return LOG_BASE / safe_model_name(model) / f"{session_id}_messages.json"


def _journal_path(model: str, session_id: str,
                  session_dir: str | Path | None = None) -> Path:
    if session_dir is not None:
        return Path(session_dir) / "journal.jsonl"
    return LOG_BASE / safe_model_name(model) / f"{session_id}_journal.jsonl"


def _save_messages_snapshot(session: Session) -> None:
    # Only save if there is at least one non-system message worth resuming.
    if not any(m.get("role") != "system" for m in session["messages"]):
        return
    path = _snapshot_path(session["model"], session["session_id"],
                          session.get("session_dir"))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Annotate each message with a timestamp (backward-compatible: existing
    # messages that already have a "ts" key are left unchanged).
    annotated = []
    for m in session["messages"]:
        entry = dict(m)
        if "ts" not in entry:
            entry["ts"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        annotated.append(entry)
    # Tool provenance: whether the default tool schema was used (no explicit
    # tools given) plus the resolved tool-name list, so a snapshot records
    # exactly which tools the model had.  Traceability of their definitions
    # is provided by the agentknit commit id below.
    tool_specs: Any = session.get("tools")
    default_names = [t["function"]["name"] for t in _DEFAULT_TOOL_SCHEMA]
    if tool_specs:
        tool_names = [((t.get("function") or t).get("name") or "?") for t in tool_specs]
        default_tools = tool_names == default_names
    else:
        # No tools given → the runtime used the default tool set; record it
        # explicitly so the snapshot is self-describing.
        tool_names = list(default_names)
        default_tools = True
    payload = {
        "metadata": {
            "endpoint": session.get("endpoint", ""),
            "model": session["model"],
            "session_id": session["session_id"],
            "default_tools": default_tools,
            "tools": tool_names,
            "agentknit_commit": _agentknit_commit(),
            "auth": dict(session.get("auth") or {}),
            # Prefix-cache knobs: the provider's minimum cacheable prompt
            # and TTL, so a resumed session classifies cold resumes with the
            # same thresholds it was started with.
            "cache": {
                "min_cacheable_tokens": session.get("min_cacheable_tokens"),
                "ttl_seconds": session.get("cache_ttl_seconds"),
                "reports_cache_on_hit_only": session.get("reports_cache_on_hit_only", False),
            },
            # Compaction knobs so a resumed session keeps the trigger that
            # matches its context window (informational; runtime state lives
            # in the session dict itself).
            "compaction": {
                "enabled": bool(session.get("compaction_enabled", True)),
                "trigger_tokens": session.get("compaction_trigger_tokens"),
                "target_tokens": session.get("compaction_target_tokens"),
            },
            # Token-awareness knobs so a resumed session keeps identical
            # countdown semantics (informational; runtime state lives in
            # the session dict itself).
            "token_awareness": {
                "enabled": bool(session.get("token_awareness_enabled")),
                "budget_tokens": session.get("token_awareness_budget_tokens"),
                "reminder_tokens": session.get("token_awareness_reminder_tokens"),
                "update_every": session.get("token_awareness_update_every"),
            },
            # Time-awareness knobs plus the session clock's anchor, so a
            # resumed session keeps reporting elapsed time from the real
            # start rather than restarting at zero.
            "time_awareness": {
                "enabled": bool(session.get("time_awareness_enabled")),
                "tool_timestamps": bool(
                    session.get("time_awareness_tool_timestamps", True)),
                "started_at": (
                    _iso_stamp(started_at)
                    if (started_at := session.get("time_awareness_started_at"))
                    else None),
            },
            # Situational-awareness switches for the remaining senses; the
            # runtime state of change awareness is not snapshotted.
            "awareness": {
                t: bool(session.get(f"{t}_awareness_enabled", True))
                for t in AWARENESS_TYPES
            },
        },
        "messages": annotated,
    }
    with path.open("w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        if session.get("_durable_capture"):
            f.flush()
            os.fsync(f.fileno())
    if session.get("_durable_capture"):
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


_MAX_ARGS_PREVIEW = 200


def _compact_tool_args(raw: Any) -> str:
    """Return a short, single-line preview of tool-call arguments."""
    text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    text = " ".join(text.split())
    if len(text) > _MAX_ARGS_PREVIEW:
        text = text[:_MAX_ARGS_PREVIEW] + "…"
    return text


def _summarise_tool_outcome(content: Any) -> str:
    """Classify a tool result as 'ok' or 'error' without echoing its payload.

    Heuristic only (the raw content string carries no structured status
    field); used purely to give the flattened history a compact outcome
    marker, never to reproduce believable result payloads.
    """
    text = str(content).strip()
    if not text:
        return "ok"
    low = text.lower()
    if low.startswith(("error", "traceback")) or "exception" in low:
        return "error"
    return "ok"


def _repair_tool_call_pairing(
    msgs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Guarantee every ``tool_call`` has a ``tool`` message and vice versa.

    Walks the transcript; after each assistant message carrying
    ``tool_calls`` ensures the following messages include one ``tool``
    response per call id, inserting a placeholder result for any id that
    never got one (crash between the API reply and tool execution).
    ``tool`` messages whose id matches no pending call are dropped.
    """
    repaired: list[dict[str, Any]] = []
    outstanding: list[str] = []
    outstanding_names: dict[str, str] = {}
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            # A new assistant message closes any prior tool-call block;
            # ids never answered must be backfilled before it.
            for cid in outstanding:
                repaired.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": ("[tool result lost: the session was "
                                "interrupted before this tool call "
                                "completed; verify state before retrying]"),
                    "ts": m.get("ts"),
                })
            outstanding = []
            outstanding_names = {}
            for tc in m.get("tool_calls") or []:
                cid = tc.get("id")
                if cid:
                    outstanding.append(str(cid))
                    fn = tc.get("function") or {}
                    custom = tc.get("custom") or {}
                    outstanding_names[str(cid)] = (
                        custom.get("name") or fn.get("name") or "?")
            repaired.append(m)
        elif role == "tool":
            cid = str(m.get("tool_call_id") or "")
            if cid in outstanding:
                outstanding.remove(cid)
                repaired.append(m)
            # else: dangling tool message (its assistant call was lost or
            # already answered) — drop it.
        else:
            # user/system message: backfill first so the tool block stays
            # contiguous.
            for cid in outstanding:
                repaired.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": (f"[tool result lost: {outstanding_names.get(cid, '?')} "
                                "was interrupted before completing; verify "
                                "state before retrying]"),
                    "ts": m.get("ts"),
                })
            outstanding = []
            outstanding_names = {}
            repaired.append(m)
    for cid in outstanding:
        repaired.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": (f"[tool result lost: {outstanding_names.get(cid, '?')} "
                        "was interrupted before completing; verify state "
                        "before retrying]"),
            "ts": None,
        })
    return repaired


def _normalise_for_resume(
    msgs: list[dict[str, Any]], *, flatten: bool = False,
) -> list[dict[str, Any]]:
    """Normalise resumed messages into an API-safe user/assistant transcript.

    Always merges consecutive same-role user messages so the API's strict
    user/assistant alternation is preserved.

    ``flatten`` controls whether structured ``tool_calls`` / ``tool``
    results are converted into plain assistant text.  Most providers accept
    tool-call IDs minted in a previous API session and should keep the real
    structured history — passing real tool calls back is what disambiguates
    "the tool ran" from "the model is narrating a call" in the model's own
    context.  Set ``flatten=True`` only for providers that reject stale
    tool-call IDs on resume (400 "Upstream request failed" — seen on
    opencode.ai / deepseek-v4-flash-free), via the agent spec's
    ``behaviour.resume_rejects_stale_tool_call_ids``.

    When flattening, results are rendered as a compact ``name(args) ->
    outcome`` line with no bracket/callable syntax and no raw result
    payload: a transcript that shows the model writing out full
    ``[Tool result: {...}]`` JSON teaches it that producing tool-result
    payloads is its own job, and it will start fabricating them (see
    issue #25).

    Stale token-awareness warnings (``<system_warning>Token usage: …``)
    are stripped from every message except the one carrying the most
    recent reading: mid-history readings are superseded by the latest
    one, and re-injecting them on every resume would fabricate
    progressively wrong counters.
    """
    # Keep only the latest token-awareness reading across the transcript.
    last_ta_idx = -1
    for i, m in enumerate(msgs):
        # Content may be a block list (glm tool_reference results).
        content = m.get("content")
        if isinstance(content, str) and _TA_WARNING_RE.search(content):
            last_ta_idx = i
    if last_ta_idx >= 0:
        msgs = [
            (dict(m, content=_TA_WARNING_RE.sub("", m["content"]).rstrip())
             if i != last_ta_idx and isinstance(m.get("content"), str)
             else m)
            for i, m in enumerate(msgs)
        ]
    # Normalise: merge consecutive user messages so the API's strict
    # user/assistant alternation is preserved.
    normalised: list[dict[str, Any]] = []
    for m in msgs:
        if normalised and m.get("role") == "user" and normalised[-1].get("role") == "user":
            old = normalised[-1].get("content", "")
            new = m.get("content", "")
            normalised[-1]["content"] = f"{old}\n\n{new}" if old else new
            normalised[-1]["ts"] = m.get("ts")
            _merge_sender(normalised[-1], m.get("sender"))
        else:
            normalised.append(dict(m))
    if flatten:
        normalised = _flatten_tool_calls(normalised)
    # Structural repair: strict providers (DeepSeek, OpenAI) reject any
    # assistant ``tool_calls`` not followed by a ``tool`` message per call
    # id, and any ``tool`` message without a preceding matching call.  A
    # crash between the assistant turn and the tool results (or a torn
    # journal) produces exactly those orphans — synthesize placeholder
    # results and drop dangling tool messages so resume is always API-safe.
    normalised = _repair_tool_call_pairing(normalised)
    return normalised


def _flatten_tool_calls(
    normalised: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Flatten tool call / result pairs into a single neutral summary line
    # per call, keyed on tool_call_id so the call and its outcome merge
    # even though they arrive as separate messages.
    pending: dict[str, tuple[str, str, Any]] = {}
    converted: list[dict[str, Any]] = []
    for m in normalised:
        if m.get("role") == "assistant" and "tool_calls" in m:
            for tc in m["tool_calls"]:
                custom = tc.get("custom")
                if custom:
                    name = custom.get("name", "?")
                    args = _compact_tool_args(custom.get("input", ""))
                else:
                    fn = tc.get("function") or {}
                    name = fn.get("name", "?")
                    args = _compact_tool_args(fn.get("arguments", ""))
                call_id = tc.get("id")
                if call_id:
                    pending[call_id] = (name, args, m.get("ts"))
                else:
                    converted.append({
                        "role": "assistant",
                        "content": f"prior tool use: {name}({args}) -> unknown",
                        "ts": m.get("ts"),
                    })
        elif m.get("role") == "tool":
            call_id = str(m.get("tool_call_id") or "")
            name, args, ts = pending.pop(call_id, ("?", "", m.get("ts")))
            outcome = _summarise_tool_outcome(m.get("content", ""))
            converted.append({
                "role": "assistant",
                "content": f"prior tool use: {name}({args}) -> {outcome}",
                "ts": m.get("ts") or ts,
            })
        else:
            converted.append(m)
    # Any call left without a matching result (shouldn't happen in a
    # well-formed snapshot, but don't silently drop it).
    for name, args, ts in pending.values():
        converted.append({
            "role": "assistant",
            "content": f"prior tool use: {name}({args}) -> unknown",
            "ts": ts,
        })
    # Merge consecutive assistant messages to preserve user/assistant
    # alternation required by the API.
    merged: list[dict[str, Any]] = []
    for m in converted:
        if merged and m.get("role") == "assistant" and merged[-1].get("role") == "assistant":
            old = merged[-1].get("content", "")
            new = m.get("content", "")
            merged[-1]["content"] = f"{old}\n\n{new}" if old else new
            merged[-1]["ts"] = m.get("ts")
        else:
            merged.append(dict(m))
    return merged


def _load_messages_snapshot(
    model: str, session_id: str, *, flatten: bool = False,
) -> list[dict[str, Any]] | None:
    path = _snapshot_path(model, session_id)
    if not path.exists():
        return None
    with path.open() as f:
        data = json.load(f)
    msgs = data["messages"] if isinstance(data, dict) and "messages" in data else data
    if not isinstance(msgs, list):
        return None
    return _normalise_for_resume(msgs, flatten=flatten)

    # If session_id looks like a trajectoriz short ID (e.g. "ap-<hex8>"),
    # resolve it by hashing each snapshot's actual session ID.
    if "-" in session_id and len(session_id.split("-")[-1]) == 8:
        import hashlib
        snap_dir = LOG_BASE / safe_model_name(model)
        if snap_dir.is_dir():
            target_hash = session_id.split("-")[-1]
            for snap in snap_dir.glob("*_messages.json"):
                stem = snap.stem
                actual_sid = stem.rsplit("_messages", 1)[0]
                h = hashlib.sha256(actual_sid.encode()).hexdigest()[:8]
                if h == target_hash:
                    with snap.open() as f:
                        data = json.load(f)
                        if isinstance(data, dict) and "messages" in data:
                            return data["messages"]
                        return data

    return None


def _find_snapshot_in_other_models(
    model: str, session_id: str, *, flatten: bool = False,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Find a snapshot for session_id in model folders other than `model`."""
    current = safe_model_name(model)
    filename = f"{session_id}_messages.json"
    if not LOG_BASE.exists():
        return None, None

    matches = [
        p for p in LOG_BASE.glob(f"*/{filename}")
        if p.parent.name != current and p.is_file()
    ]
    # Also try trajectoriz short-ID resolution across other model dirs
    if not matches and "-" in session_id and len(session_id.split("-")[-1]) == 8:
        import hashlib
        target_hash = session_id.split("-")[-1]
        for model_dir in sorted(LOG_BASE.iterdir()):
            if model_dir.name == current or not model_dir.is_dir():
                continue
            for snap in model_dir.glob("*_messages.json"):
                stem = snap.stem
                actual_sid = stem.rsplit("_messages", 1)[0]
                h = hashlib.sha256(actual_sid.encode()).hexdigest()[:8]
                if h == target_hash:
                    matches.append(snap)

    if not matches:
        return None, None

    # Prefer the most recently updated trajectory when there are collisions.
    best = max(matches, key=lambda p: p.stat().st_mtime)
    with best.open() as f:
        data = json.load(f)
    msgs = data["messages"] if isinstance(data, dict) and "messages" in data else data
    if not isinstance(msgs, list):
        return None, None
    return _normalise_for_resume(msgs, flatten=flatten), best.parent.name


def _load_snapshot_metadata(model: str, session_id: str) -> "dict[str, Any] | None":
    """Return the metadata describing the endpoint *model*'s session ran on.

    Two sources are combined:

    * the snapshot's ``metadata`` block in *model*'s own directory (legacy
      snapshots without the wrapper contribute only what they have);
    * the session logs (``<date>/<HHMMSS>_<id>.jsonl``): the endpoint of the
      **earliest** ``session_start`` record.  Snapshots are rewritten at
      every turn boundary, so a buggy resume that ran the transcript against
      the wrong provider overwrites the snapshot with *that* endpoint; the
      logs are append-only and keep the endpoint the session was actually
      created on.  The log wins whenever the two disagree.

    A snapshot found under a *different* model directory is deliberately not
    consulted: that is the cross-model resume path, where the caller has
    chosen a new provider (see :func:`_port_snapshot_to_model`).  Returns
    ``None`` when neither source knows anything about the session.
    """
    meta: "dict[str, Any] | None" = None
    path = _snapshot_path(model, session_id)
    if path.exists():
        try:
            with path.open() as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("metadata"), dict):
            meta = data["metadata"]

    origin = _session_origin_endpoint(model, session_id)
    if origin is not None:
        combined = dict(meta or {})
        combined["endpoint"] = origin
        return combined
    return meta


def _session_origin_endpoint(model: str, session_id: str) -> "str | None":
    """Return the endpoint the session was created on, from its logs.

    Scans every dated log file for *session_id* and returns the endpoint of
    the earliest ``session_start`` record (files sort chronologically:
    ``<YYYY-MM-DD>/<HHMMSS>_<id>.jsonl``).  ``None`` when no log survives.
    """
    model_dir = LOG_BASE / safe_model_name(model)
    if not model_dir.is_dir():
        return None
    starts: list[tuple[str, str]] = []
    for day in model_dir.iterdir():
        if not day.is_dir() or not day.name[:4].isdigit():
            continue
        for log in day.glob(f"*_{session_id}.jsonl"):
            try:
                with log.open() as f:
                    for line in f:
                        rec = json.loads(line)
                        if rec.get("type") == "session_start" and rec.get("endpoint"):
                            starts.append((f"{day.name}/{log.name}", rec["endpoint"]))
                        break  # session_start is always the first record
            except (OSError, json.JSONDecodeError):
                continue
    return min(starts)[1] if starts else None


def _bind_schema_to_resumed_session(
    schema: "dict[str, Any]", session_id: str,
) -> "dict[str, Any]":
    """Pin a schema to the endpoint and key source a session was run on.

    Resume must continue on the endpoint that produced the history: tool-call
    IDs, prefix-cache keys and model behaviour are provider-specific, and the
    key that funded the session lives with that provider — replaying a
    z.ai transcript against OpenRouter fails with a bogus 402 rather than a
    useful error.  The snapshot's recorded ``endpoint`` and ``auth``
    configuration therefore win over whatever the CLI default or wrapper
    resolved.  Returns a copy; the caller's schema is never mutated.

    No-op when the model has no session of its own for *session_id*: that is
    a deliberate provider switch (cross-model resume, handled by
    :func:`_port_snapshot_to_model` re-stamping the copied snapshot), where
    the caller's endpoint and key source are the whole point.
    """
    meta = _load_snapshot_metadata(schema.get("model", "unknown"), session_id)
    if not meta:
        return schema
    bound = dict(schema)
    changes: list[str] = []
    endpoint = str(meta.get("endpoint") or "")
    if endpoint and endpoint != (bound.get("endpoint") or ""):
        changes.append(f"endpoint {bound.get('endpoint') or '∅'!r} → {endpoint!r}")
        bound["endpoint"] = endpoint
    # Cache knobs recorded by the snapshot (metadata.cache) travel with the
    # session: a face that declared a TTL at start keeps classifying cold
    # resumes with it after resume, even when launched by the generic CLI.
    cache_meta = meta.get("cache")
    if isinstance(cache_meta, dict):
        # Snapshot key → schema key, as written by _save_messages_snapshot.
        for saved, key in (("min_cacheable_tokens", "min_cacheable_tokens"),
                           ("ttl_seconds", "cache_ttl_seconds"),
                           ("reports_cache_on_hit_only", "reports_cache_on_hit_only")):
            if cache_meta.get(saved) is not None:
                bound.setdefault(key, cache_meta[saved])
    auth = meta.get("auth")
    if isinstance(auth, dict) and auth:
        # Key sources the resumed session never used are dropped, not merged:
        # resolution order (keyring → key_env → OPENROUTER_API_KEY) would
        # otherwise resurrect a key for the wrong provider.
        for key in ("auth", "inference_db", "keyring_service", "keyring_username", "key_env"):
            if key in auth:
                if bound.get(key) != auth[key]:
                    changes.append(f"{key} → {auth[key]!r}")
                bound[key] = auth[key]
            elif bound.get(key) is not None:
                changes.append(f"{key} dropped")
                del bound[key]
        # A generic-CLI resume starts without the entry's request quirks, and
        # create_client applies them only to its own private schema copy.  Apply
        # the entry to the session schema too, or the restored Kimi session still
        # sends temperature=0 and fails on its first request.
        if auth.get("inference_db"):
            from . import inference_db
            bound = inference_db.apply_entry(bound)
    if changes:
        print(f"{YEL}Resuming session {session_id} on its original "
              f"endpoint {endpoint!r} ({'; '.join(changes)}){RESET}")
    return bound


def _port_snapshot_to_model(
    schema: "dict[str, Any]", session_id: str,
) -> "Path | None":
    """Copy a session's snapshot into the new model's directory, re-stamped.

    Cross-model resume (``agentknit <new-model> --session <id>``) must not
    drag the old provider along: tool-call IDs, prefix-cache keys and the
    funding key are provider-specific.  Instead of replaying another
    provider's transcript in place, the snapshot file is **copied** under
    the new model with ``metadata.model`` / ``endpoint`` / ``auth``
    re-stamped from *schema* — the new session file records the new
    provider, so a later resume of it binds to that provider, not the old
    one.  The origin is kept in ``metadata.ported_from`` for traceability
    and the original file is left untouched.

    Idempotent: an existing snapshot for *session_id* under the new model
    wins and nothing is copied.  Returns the (new or pre-existing) snapshot
    path, or ``None`` when no snapshot exists under any other model.
    """
    model = schema.get("model", "unknown")
    dest = _snapshot_path(model, session_id)
    if dest.exists():
        return dest
    if not LOG_BASE.exists():
        return None
    matches = [
        p for p in LOG_BASE.glob(f"*/{session_id}_messages.json")
        if p.parent.name != safe_model_name(model) and p.is_file()
    ]
    if not matches:
        return None
    src = max(matches, key=lambda p: p.stat().st_mtime)
    try:
        with src.open() as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not (isinstance(data, dict) and isinstance(data.get("messages"), list)):
        return None
    src_meta: "dict[str, Any]" = (
        data["metadata"] if isinstance(data.get("metadata"), dict) else {})
    auth = {k: schema[k] for k in
            ("auth", "inference_db", "keyring_service", "keyring_username", "key_env")
            if schema.get(k) is not None}
    data["metadata"] = {
        "model":        model,
        "endpoint":     schema.get("endpoint", ""),
        "session_id":   session_id,
        "ported_from":  {"model": src_meta.get("model"),
                         "endpoint": src_meta.get("endpoint")},
        **{k: v for k, v in src_meta.items()
           if k in ("default_tools", "tools", "agentknit_commit")},
        "auth":         auth,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"{YEL}Ported session {session_id} from {src.parent.name} to "
          f"{safe_model_name(model)}; continuing on "
          f"{schema.get('endpoint') or 'the new endpoint'}{RESET}")
    return dest


# ── agent loop ────────────────────────────────────────────────────────────────

def _unique_tool_call_ids(messages: "list[dict[str, Any]]", tool_calls: "list[Any]") -> None:
    """Rename, in place, any call id already used in ``messages`` or earlier in the batch.

    Some providers mint ids that are not unique over a session: Kimi names a call
    ``<tool>:<n>`` and can reuse ``exec_shell:7`` turns later. Once two calls share an id
    the history is invalid for every backend (Kimi: "tool call id ... is duplicated",
    Anthropic: "`tool_use` ids must be unique"), so each later request of the turn fails.
    The id is the framework's to pair a call with its result, so renaming it is safe.

    An exact repeat inside one message (same id, tool and arguments) is dropped instead: a
    provider sent one call two and four times in a single message, and running it again
    re-ran side effects (an adctx pass posted the same reply until the poster's own
    duplicate guard refused it).
    """
    unique, keys = [], set()
    for tc in tool_calls:
        key = (tc.id, tc.function.name, tc.function.arguments)
        if tc.id and key in keys:
            continue
        keys.add(key)
        unique.append(tc)
    tool_calls[:] = unique
    seen = {str(tc.get("id"))
            for m in messages if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])}
    for tc in tool_calls:
        base = tc.id or "call"
        new_id, k = base, 1
        while new_id in seen:
            k += 1
            new_id = f"{base}-{k}"
        tc.id = new_id
        seen.add(new_id)


def _tool_call_history_item(tc: Any) -> "dict[str, Any]":
    """Serialize a tool call for the assistant history message.

    Function calls round-trip as ``{"type": "function", "function": {...}}``.
    Custom calls are re-emitted in their original shape
    (``{"type": "custom", "custom": {"name", "input"}}``) so grammar-tool
    conversations survive multi-turn replay.

    Provider extras captured on the call (Gemini 3's
    ``extra_content.google.thought_signature``) are re-emitted as siblings:
    dropping them makes the very next request -- the one carrying the tool
    result -- fail with 400 "Function call is missing a thought_signature".
    """
    extra = dict(getattr(tc, "extra", None) or {})
    if tc.type == "custom":
        raw = tc.custom_input if tc.custom_input is not None else tc.function.arguments
        return {"id": tc.id, "type": "custom",
                "custom": {"name": tc.function.name, "input": raw}, **extra}
    return {"id": tc.id, "type": "function",
            "function": {"name": tc.function.name,
                         "arguments": tc.function.arguments}, **extra}


def _expand_aliases(
    tools: list[dict[str, Any]],
    tool_dispatch: dict[str, Any],
    aliases: dict[str, str],
    *,
    advertise: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Expand alias → canonical mappings into the tool schema and dispatch table.

    For each ``alias_name: canonical_name`` pair:

    * If the alias already has its own ``tool_dispatch`` entry it is left alone.
    * Otherwise the canonical dispatch entry is copied under the alias name.
    * If ``advertise`` and the canonical tool appears in ``tools`` (structured
      schema) and the alias does not, a deep-copy of the canonical tool spec is
      appended under the alias name so the model is aware of it too.

    ``advertise=False`` makes the alias dispatch-only: the retired name still
    works if a model or a restored session emits it, but it is not offered to
    the model as a second tool.  Advertising a retired name alongside its
    successor would show the model two identical tools (see
    ``_LEGACY_TOOL_ALIASES``).

    Both ``tools`` and ``tool_dispatch`` are copied; originals are not mutated.
    """
    tools         = list(tools)
    tool_dispatch = dict(tool_dispatch)

    # Fast lookup: tool name → index in tools list
    schema_by_name: dict[str, dict[str, Any]] = {}
    for t in tools:
        fn   = t.get("function") or t
        name = fn.get("name")
        if name:
            schema_by_name[name] = t

    for alias_name, canonical_name in aliases.items():
        # Dispatch: skip if the alias already has an explicit entry
        if alias_name not in tool_dispatch:
            canonical_entry = tool_dispatch.get(canonical_name)
            if canonical_entry:
                tool_dispatch[alias_name] = canonical_entry
            else:
                print(
                    f"{YEL}Warning: alias '{alias_name}' → '{canonical_name}' "
                    f"but '{canonical_name}' has no tool_dispatch entry — skipped{RESET}"
                )
                continue

        # Tool schema (structured mode): clone canonical spec under alias name
        if advertise and canonical_name in schema_by_name and alias_name not in schema_by_name:
            alias_tool = copy.deepcopy(schema_by_name[canonical_name])
            # Custom tools carry their name at the top level; function tools
            # nest it under "function".
            if alias_tool.get("type") == "custom":
                alias_tool["name"] = alias_name
            else:
                fn = alias_tool.get("function") or alias_tool
                fn["name"] = alias_name
            tools.append(alias_tool)
            schema_by_name[alias_name] = alias_tool

    return tools, tool_dispatch


_REQUIRED_SESSION_KEYS = frozenset({
    "messages", "tools", "structured", "tool_dispatch", "session_id",
    "cache_key", "model", "endpoint", "non_interactive", "usage_totals",
    "provider", "max_output_tokens", "strict_cache_proof", "llm_call_count",
    "reports_prompt_tokens",
    "on_event", "streaming", "options", "session_start_ts",
    "compaction_enabled", "compaction_trigger_tokens", "compaction_target_tokens",
    "compaction_keep_last_turns", "compaction_policy", "compaction_min_chars",
    "compaction_last_prompt_tokens", "min_cacheable_tokens", "cache_ttl_seconds",
    "loop_detection_enabled", "loop_detection_max_repeats", "loop_detection_window",
})


def _validate_session_dict(session: "Session") -> None:
    """Check that *session* has all keys required for restoration.

    Raises ``ValueError`` if any required key is missing.
    """
    missing = _REQUIRED_SESSION_KEYS - set(session.keys())
    if missing:
        raise ValueError(
            f"Session dict is missing required keys: {', '.join(sorted(missing))}"
        )


class Session(TypedDict):
    """Typed view of the stateful dict returned by :func:`init_session`.

    A ``TypedDict`` (issue #3, lighter alternative to a dataclass): zero
    runtime change — the session stays a plain ``dict`` — while IDEs and
    mypy gain autocomplete and typo detection on every ``session["..."]``
    access, and this class is the single source of truth for which fields
    exist and what they hold.

    Required keys mirror :data:`_REQUIRED_SESSION_KEYS`; runtime state that
    only exists mid-session (underscore-prefixed) and optional auth metadata
    are ``NotRequired``.
    """
    # conversation & tools
    messages: list[dict[str, Any]]             # role/content dicts; [0] is the system prompt
    tools: list[dict[str, Any]]                # model-facing tool specs (OpenAI format)
    tool_dispatch: dict[str, Any]              # tool name → {python_function, param_map}
    structured: bool                 # structured tool calls (vs inline text)
    # identity
    session_id: str
    cache_key: str                   # prefix-cache key sent as user/prompt_cache_key
    model: str
    endpoint: str                    # base URL or run:// URI ("" if unknown)
    non_interactive: bool
    # accounting
    # {prompt, completion, total, cached, cache_write, reasoning};
    # old snapshots may lack reasoning and are backfilled during accumulation.
    usage_totals: dict[str, int]
    llm_call_count: int
    session_start_ts: str            # ISO timestamp
    # provider & limits
    provider: dict[str, Any] | None            # OpenRouter routing hints
    max_output_tokens: int | None
    strict_cache_proof: bool
    reports_prompt_tokens: bool
    # The provider sends its cache fields only on a hit: absent means 0 cached.
    # NotRequired: sessions saved before this key existed must still restore.
    reports_cache_on_hit_only: NotRequired[bool]
    min_cacheable_tokens: int
    # Provider prefix-cache TTL (s).  Resuming after this gap is a "cold"
    # resume: the cache has expired and the prompt is fully re-processed.
    # NotRequired: sessions saved before this feature lack the key; the
    # restore path backfills DEFAULT_CACHE_TTL_SECONDS.
    cache_ttl_seconds: NotRequired[int]
    streaming: bool
    options: list[str]               # extra request options passed verbatim
    # Body fields forced on every request (inference-db params/model_params).
    # NotRequired: sessions saved before inference-db support lack the key.
    request_params: NotRequired[dict[str, Any]]
    # events
    on_event: EventCallback
    # compaction
    compaction_enabled: bool
    compaction_trigger_tokens: int
    compaction_target_tokens: int
    compaction_keep_last_turns: int
    compaction_policy: "str | Callable[..., bool]"
    compaction_min_chars: int
    compaction_last_prompt_tokens: int
    # hooks (Claude Code / Codex-compatible lifecycle hooks)
    # NotRequired: sessions snapshotted before hooks existed lack these keys;
    # the restore path backfills defaults (empty list, enabled).
    hooks: NotRequired[list[HookEntry]]
    hooks_enabled: NotRequired[bool]
    # per-step context policy (see init_session); runtime-only, not snapshotted
    step_reducer: NotRequired["StepReducer | None"]
    # token awareness (model-facing countdown)
    # NotRequired: sessions snapshotted before token awareness existed lack
    # these keys; the restore path backfills defaults (enabled, counting
    # down from the compaction trigger).  New sessions always set all five.
    token_awareness_enabled: NotRequired[bool]          # master switch (default on)
    token_awareness_budget_tokens: NotRequired[int]     # countdown denominator
    token_awareness_reminder_tokens: NotRequired[int]   # checkpoint-protocol threshold
    token_awareness_update_every: NotRequired[int]      # inject every Nth LLM call
    token_awareness_last_remaining: NotRequired[int | None]  # edge-trigger state; None = no observation yet
    # time awareness (model-facing wall-clock timings)
    # NotRequired: sessions snapshotted before time awareness existed lack
    # these keys; the restore path backfills defaults (enabled, session start
    # taken from session_start_ts).  New sessions always set them.
    time_awareness_enabled: NotRequired[bool]            # master switch (default on)
    time_awareness_tool_timestamps: NotRequired[bool]    # stamp tool results (default on)
    time_awareness_started_at: NotRequired[float]        # epoch seconds; denominator of "session elapsed"
    time_awareness_last_reply_at: NotRequired[float | None]  # epoch of the last final answer
    time_awareness_last_tool_ms: NotRequired[int | None]     # duration of the last tool call
    _time_awareness_pending_tool_span: NotRequired["tuple[float, float] | None"]
    # situational awareness: the four remaining senses beyond token/time.
    # NotRequired: sessions snapshotted before the switches existed lack
    # these keys; the restore path backfills True.  New sessions always set
    # all four.
    user_awareness_enabled: NotRequired[bool]      # CLAUDE.md + identity line
    system_awareness_enabled: NotRequired[bool]    # environment block lines
    git_awareness_enabled: NotRequired[bool]       # git status block
    change_awareness_enabled: NotRequired[bool]    # per-turn <ground_moved> note
    # change-awareness runtime state (never snapshotted): git digest and
    # (mtime_ns, size) per file observed through this session's tools.
    _awareness_git_digest: NotRequired["str | None"]
    _awareness_file_watch: NotRequired["dict[str, 'tuple[int, int] | None']"]
    # Loop detection is persisted; restored sessions predate it and backfill defaults.
    loop_detection_enabled: NotRequired[bool]
    loop_detection_max_repeats: NotRequired[int]
    loop_detection_window: NotRequired[int]
    # What follows a detected loop: a handoff prompt and a clear context.
    loop_handoff_enabled: NotRequired[bool]
    loop_handoff_max_restarts: NotRequired[int]
    # durability
    # NotRequired: sessions saved before the durable-recovery feature lack
    # this key; the restore path defaults it to True.
    durable: NotRequired[bool]
    session_dir: NotRequired[Path]
    durable_sink: NotRequired[DurableSink | None]
    # NotRequired: absent (None) means the tool library's built-in default TTL.
    tool_ttl_seconds: NotRequired[int | None]  # TTL budget (s) for one sync tool exec
    # Opt-in concurrent dispatch of several tool calls in one assistant
    # message.  NotRequired: sessions snapshotted before the feature lack
    # these keys; the restore path backfills defaults (off, 8 workers).
    parallel_tool_dispatch: NotRequired[bool]
    parallel_tool_dispatch_max_workers: NotRequired[int]
    # ── runtime-only state (set after construction) ──────────────────
    log_path: NotRequired[Path]      # JSONL transcript path (always set in practice)
    auth: NotRequired[dict[str, Any]]          # auth *configuration* (never the key itself)
    tool_executor: NotRequired["ToolExecutor | None"]
    _journal: NotRequired["SessionJournal | None"]
    _event_handlers: NotRequired[dict[str, list[EventCallback]]]
    _content_was_streamed: NotRequired[bool]
    _durable_capture: NotRequired[bool]
    # lifecycle log records held back until the session logs real content
    # (None once flushed; absent means write-through)
    _log_pending: NotRequired["list[dict[str, Any]] | None"]
    # hooks runtime state: turn id (prompt_id), stop_hook_active guard,
    # pending additionalContext, and results of async hooks.
    _hook_state: NotRequired[dict[str, Any]]
    _cwd: NotRequired[Path]
    _cache_cold_warned: NotRequired[bool]
    _cache_unmeasurable_warned: NotRequired[bool]
    # Epoch stamp of the last usage block that proved a cache read or write;
    # anchors the TTL countdown shown by /usage and the TUI status bar.
    _cache_last_proof_ts: NotRequired[float | None]
    # "ok" once a cache read/write has been observed, "missing" when a
    # post-first-call response exposed no cache proof.  A UI can surface
    # "missing" as a temporary status-bar warning and clear it on "ok".
    _cache_status: NotRequired[str]
    # The spec file the session was started from (absent for a spec built
    # in memory) and the cap it sets on one completion, in seconds.  An
    # error inside a turn names the file to edit to raise the cap.
    spec_path: NotRequired[str]
    command_timeout: NotRequired[float]
    _continue_requested: NotRequired[bool]
    # runtime tool management (/tool remove → parked, /tool activate → restore)
    _removed_tools: NotRequired[dict[str, dict[str, Any]]]
    _removed_dispatch: NotRequired[dict[str, dict[str, Any]]]
    # Control socket: opt-in unix-domain-socket inbox + status query for this
    # session (see agentknit/_control.py).  NotRequired: absent on every
    # session predating this feature, and never durable-captured — a fresh
    # ControlServer is started on restore like step_reducer, not replayed.
    control_socket_enabled: NotRequired[bool]
    control_socket_path: NotRequired[Path]
    _control_inbox: NotRequired["queue.Queue[dict[str, Any]]"]
    _control_server: NotRequired["ControlServer | None"]
    _busy: NotRequired[bool]


def init_session(schema: "dict[str, Any]", non_interactive: bool = False,
                 resumed_from: str | None = None,
                 session: "Session | None" = None,
                 system_prompt_supplement: str = "",
                 cache_key: str | None = None,
                 max_output_tokens: int | None = None,
                 strict_cache_proof: bool = True,
                 on_event: "EventCallback | None" = None,
                 tool_executor: "ToolExecutor | None" = None,
                 *,
                 compaction_enabled: bool | None = None,
                 compaction_trigger_tokens: int | None = None,
                 compaction_target_tokens: int | None = None,
                 compaction_keep_last_turns: int | None = None,
                 compaction_policy: "str | Callable[..., bool] | None" = None,
                 compaction_min_chars: int | None = None,
                 min_cacheable_tokens: int | None = None,
                 cache_ttl_seconds: int | None = None,
                 tool_ttl_seconds: int | None = None,
                 token_awareness_enabled: bool | None = None,
                 token_awareness_budget_tokens: int | None = None,
                 token_awareness_reminder_tokens: int | None = None,
                 token_awareness_update_every: int | None = None,
                 time_awareness_enabled: bool | None = None,
                 time_awareness_tool_timestamps: bool | None = None,
                 user_awareness_enabled: bool | None = None,
                 system_awareness_enabled: bool | None = None,
                 git_awareness_enabled: bool | None = None,
                 change_awareness_enabled: bool | None = None,
                 durable: bool | None = None,
                 session_dir: str | Path | None = None,
                 durable_sink: DurableSink | None = None,
                 hooks: "str | Path | dict[str, Any] | list[Any] | None" = None,
                 hooks_enabled: bool | None = None,
                 step_reducer: "StepReducer | None" = None,
                 control_socket: bool = False,
                 bare: bool = False,
                 loop_detection_enabled: bool | None = None,
                 loop_detection_max_repeats: int | None = None,
                 loop_detection_window: int | None = None,
                 loop_handoff_enabled: bool | None = None,
                 loop_handoff_max_restarts: int | None = None,
                 tool_loading: str | None = None,
                 tool_search: "_deferred.ToolSearch | None" = None,
                 ) -> "Session":
    """Build a stateful session dict (:class:`Session`).

    The cache_key is sent on every call as both `user` and `prompt_cache_key`
    so OpenRouter / the underlying provider can route this session's growing
    prefix to the same cache shard — much faster and cheaper after turn 1.

    By default the cache_key is the session_id, but a caller can pass a stable
    `cache_key` (e.g. derived from the working directory) to keep reusing a
    provider's prefix cache *without* resuming the prior conversation: that
    requires `resumed_from`, which is the only thing that loads past messages.

    When *session* is provided (a dict previously returned by this function),
    the function restores that session's state — messages, usage totals,
    tool dispatch, event subscriptions, etc. — into a freshly initialized
    session.  A new log file is opened and compaction state is reset.
    Keyword arguments act as overrides on the restored session.

    Compaction (keyword-only arguments):

    * ``compaction_enabled`` — whether to enable automatic context compaction
      when the prompt token budget is exceeded.  Defaults to the schema's
      ``compaction_enabled`` key or ``True``.
    * ``compaction_trigger_tokens`` — prompt-token threshold that triggers a
      compaction pass.  Defaults to the schema's ``compaction_trigger_tokens``,
      else 80 % of the schema's ``context_window`` (``400_000`` when it names
      none), i.e. ``320_000`` for a spec that declares neither.
    * ``compaction_target_tokens`` — ``max_tokens`` passed to the compaction
      summary call.  Defaults to the schema's ``compaction_target_tokens`` or
      ``20_000``.
    * ``compaction_keep_last_turns`` — number of recent raw non-system
      *messages* to keep after compaction (the boundary is snapped back to a
      user message so tool-call pairs are never split).  Defaults to the
      schema's ``compaction_keep_last_turns`` or ``2``.
    * ``compaction_policy`` — when automatic compaction runs:
      ``"threshold"`` (default, token threshold with hysteresis),
      ``"every_turn"`` (unconditional at each turn end, threshold as mid-turn
      backstop), ``"never"``, or a callable
      ``policy(session, usage, phase) -> bool`` with *phase* one of
      ``"mid_turn"`` / ``"turn_end"``.  Defaults to the schema's
      ``compaction_policy`` or ``"threshold"``.
    * ``compaction_min_chars`` — skip compaction while the compactable text
      is shorter than this many characters (guards against summaries that
      are longer than what they replace).  Defaults to the schema's
      ``compaction_min_chars`` or ``0`` (no minimum).

    ``min_cacheable_tokens`` — the provider's minimum cacheable prompt size,
    in prompt tokens. Below this size the provider caches nothing by design
    (e.g. Anthropic Claude Haiku ~4096, GPT-5.6-class models ~1024), so
    strict cache-proof mode treats a zero-cache response as expected rather
    than a failure when the prompt is below this floor. Defaults to the
    schema's ``min_cacheable_tokens`` or ``0`` (no minimum — any zero-cache
    call after the first is treated as a genuine miss).

    ``tool_ttl_seconds`` — time-to-live budget (seconds) for one synchronous
    tool execution.  The synchronous shell tool (``exec_shell``) is capped a
    little below this (TTL minus a safety margin) so a timed-out command
    still leaves room to stream partial output back.  Defaults to the
    schema's ``tool_ttl_seconds``; when neither is set, a built-in default
    applies (see ``DEFAULT_TOOL_TTL_S`` in :mod:`agentknit.tool_library`).

    ``durable`` — enable durable recovery (default ``True``).  Every message
    append, tool call and tool result inside a turn is written to an
    append-only, fsync'd journal
    (``<session_id>_journal.jsonl``) *as it happens*, so a crashed session
    can be recovered to the exact point of failure: completed tool results
    are re-injected instead of re-run, and in-flight tool calls whose
    outcome is unknown are flagged for verification.  Set to ``False`` to
    fall back to turn-boundary snapshots only.

    ``session_dir`` — explicit directory for this session's journal,
    snapshots, and logs.  It is independent of the model name and working
    directory and is also used when resuming the session.

    ``durable_sink`` — synchronous ``append(record)`` destination for the
    ordered lifecycle stream.  It is called only after the built-in journal
    commits, and before any event handler, model request, or tool dispatch
    consumes that record.  Exceptions stop the operation that produced it.

    ``hooks`` — Claude Code / Codex-compatible lifecycle hooks.  Accepts a
    path to a ``hooks.json``-shaped file, a path to a hooks directory where
    each executable script *is* a hook (see
    :func:`agentknit.hooks.discover_hook_dir`), an inline config dict, or a
    list of any of those; layers merge additively with the user-level
    (``~/.agentknit/hooks.json`` and ``~/.agentknit/hooks/``) and
    project-level (the same two under ``<git-root>/.agentknit/``) layers,
    which are discovered automatically.
    Python hooks can be added programmatically via
    :func:`agentknit.hooks.register_hook` (strictly equivalent to a command
    hook — both go through the same normalization).

    ``hooks_enabled`` — master switch (default ``True``).  ``False``
    disables all hooks for the session.

    ``step_reducer`` — called as ``step_reducer(session, step, client=,
    model=)`` after every tool step, where *step* is the assistant tool-call
    message followed by its results.  It returns the messages that replace
    the step in the history (a list, or a :class:`StepReduction` that can
    also end the turn with a final reply), or ``None`` to keep the step as
    is.  The replacement must leave the history API-valid for the next
    request (e.g. end on a ``user`` or ``tool`` message).  Use it for
    per-step context policies, such as replacing raw tool output by a
    bounded digest obtained with :func:`side_query`.  Default ``None``.

    ``control_socket`` — when ``True``, bind a unix-domain-socket control
    plane for this session (see :mod:`agentknit._control`) so another
    process can inject a message into the session's inbox
    (:func:`poll_control_inbox` drains it) or query busy/idle status,
    without tmux keystrokes or re-parsing the journal.  Default ``False``
    (no thread, no discoverable socket).  Runtime-only: never
    durable-captured, absent on every session predating this feature.

    ``bare`` — when ``True``, send no agentknit prompting and no awareness
    at all: the six situational-awareness senses are forced off (overriding
    their kwargs and schema keys), and the system prompt drops the default
    agent instruction, ``~/.claude/CLAUDE.md``, ``AGENTS.md`` and the
    environment block.  What remains is only what the caller supplies
    (``system_prompt_supplement``) plus, in inline call-delivery mode, the
    tool-call protocol the model needs to call tools at all.  The startup
    awareness checklist is not emitted either.  Default ``False``.

    ``loop_handoff_enabled`` — when a tool-call loop is detected, ask the
    model for a handoff prompt, clear the history and continue the same turn
    from that prompt (default ``True``).  ``False`` ends the turn on the
    diagnostic.  ``loop_handoff_max_restarts`` — restarts allowed per turn
    (default ``2``); the next loop ends the turn.
    """
    loop_detection_enabled = (bool(schema.get("loop_detection_enabled", True))
                              if loop_detection_enabled is None else loop_detection_enabled)
    loop_detection_max_repeats = (int(schema.get("loop_detection_max_repeats", 3))
                                  if loop_detection_max_repeats is None else loop_detection_max_repeats)
    loop_detection_window = (int(schema.get("loop_detection_window", 8))
                             if loop_detection_window is None else loop_detection_window)
    if loop_detection_max_repeats < 2:
        raise ValueError("loop_detection_max_repeats must be at least 2")
    if loop_detection_window < 1:
        raise ValueError("loop_detection_window must be at least 1")
    handoff_enabled = (bool(schema.get("loop_handoff_enabled", True))
                       if loop_handoff_enabled is None else loop_handoff_enabled)
    handoff_max_restarts = (int(schema.get("loop_handoff_max_restarts", 2))
                            if loop_handoff_max_restarts is None else loop_handoff_max_restarts)
    if handoff_max_restarts < 1:
        raise ValueError("loop_handoff_max_restarts must be at least 1")
    if bare:
        user_awareness_enabled = system_awareness_enabled = False
        git_awareness_enabled = change_awareness_enabled = False
        time_awareness_enabled = token_awareness_enabled = False
    # A resumed session must run (and re-save its snapshot) on the endpoint
    # it was created on — bind here so every caller is covered, including
    # ones that build their own client and call init_session directly.
    # A cross-model resume ports the snapshot first: the copy under the new
    # model makes the provider switch explicit and keeps the original file
    # as the record of where the history came from.
    if resumed_from and session_dir is None:
        _port_snapshot_to_model(schema, resumed_from)
        schema = _bind_schema_to_resumed_session(schema, resumed_from)
    schema = _normalize_schema(schema)
    tools         = schema.get("inferred_tool_schema") or []
    behaviour     = schema.get("behaviour") or {}
    tool_dispatch = schema.get("tool_dispatch") or {}
    structured    = behaviour.get("call_delivery_mode", "structured_tool_calls") == "structured_tool_calls"
    model         = schema.get("model", "unknown")

    # Expand aliases before any filtering so aliased tools are treated like
    # first-class tools everywhere (non-interactive filtering, inline prompt, …).
    #
    # Legacy names (e.g. "execute_shell_command") are expanded dispatch-only:
    # a restored session or a model that still emits the retired name keeps
    # working, but the model is never shown both it and its successor.  A spec
    # that names the retired tool itself already gets a dispatch entry from
    # _normalize_schema, so nothing needs advertising here.  Aliases declared
    # in the spec are the caller's explicit choice and are advertised.
    declared_aliases = dict(schema.get("aliases") or {})
    legacy_aliases = {a: c for a, c in _LEGACY_TOOL_ALIASES.items() if a not in declared_aliases}
    # Only expand legacy aliases when their canonical tool is actually part of
    # this session — a custom minimal toolset (e.g. a single renamed "shell"
    # tool) must not inherit retired-name plumbing for tools it never had.
    legacy_aliases = {a: c for a, c in legacy_aliases.items() if c in tool_dispatch}
    if legacy_aliases:
        tools, tool_dispatch = _expand_aliases(tools, tool_dispatch, legacy_aliases, advertise=False)
    if declared_aliases:
        tools, tool_dispatch = _expand_aliases(tools, tool_dispatch, declared_aliases)

    if non_interactive:
        # Remove tools whose dispatch entry maps to t_ask_user.
        ask_tool_names = {
            tn for tn, e in tool_dispatch.items()
            if _pf_name(e) in _ASK_USER_FNS
        }
        tools = [t for t in tools
                 if ((t.get("function") or t).get("name")) not in ask_tool_names]

    # ── Restore from an existing session dict ──────────────────────────
    if session is not None:
        # Old snapshots predate cache TTL tracking: backfill the default so
        # validation passes and the cold-resume threshold stays as before.
        cast("dict[str, Any]", session).setdefault(
            "cache_ttl_seconds", DEFAULT_CACHE_TTL_SECONDS)
        cast("dict[str, Any]", session).setdefault("loop_detection_enabled", True)
        cast("dict[str, Any]", session).setdefault("loop_detection_max_repeats", 3)
        cast("dict[str, Any]", session).setdefault("loop_detection_window", 8)
        _validate_session_dict(session)
        # Messages, usage totals, call count, session id, cache key, etc.
        # are preserved from the saved session.
        restored: Session = dict(session)  # type: ignore[assignment]  # shallow copy – we override several keys below
        # The spec the session is run with now decides where the cap is
        # raised and what it is: a resume may load another file than the
        # one that started the session.
        cast("dict[str, Any]", restored).pop("spec_path", None)
        if schema.get("_spec_path"):
            restored["spec_path"] = str(schema["_spec_path"])
        restored["command_timeout"] = schema.get(
            "command_timeout", openai.DEFAULT_SUBPROCESS_TIMEOUT)
        if session_dir is not None:
            restored["session_dir"] = Path(session_dir)
        if durable_sink is not None:
            restored["durable_sink"] = durable_sink
        restored["_durable_capture"] = bool(restored.get("session_dir") or restored.get("durable_sink"))
        restored["log_path"] = _open_log(model, restored.get("session_id") or uuid.uuid4().hex[:12],
                                           restored.get("session_dir"))
        restored["_log_pending"] = []
        # Reset compaction state so the new session starts fresh.
        restored["compaction_last_prompt_tokens"] = 0
        # Old snapshots predate token awareness: backfill defaults so the
        # restored session stays valid (enabled, counting down from the
        # compaction trigger — the window actually experienced).
        restored.setdefault("token_awareness_enabled", True)
        restored.setdefault("token_awareness_budget_tokens",
                            restored.get("compaction_trigger_tokens",
                                         DEFAULT_COMPACTION_TRIGGER_TOKENS))
        restored.setdefault("token_awareness_reminder_tokens",
                            DEFAULT_TOKEN_AWARENESS_REMINDER_TOKENS)
        restored.setdefault("token_awareness_update_every", 1)
        restored.setdefault("token_awareness_last_remaining", None)
        # Old snapshots predate time awareness: backfill defaults.  The
        # session clock keeps running across the resume — "session elapsed"
        # is anchored on the original start, which is the truth the model
        # should see (a session resumed a day later really is a day old).
        restored.setdefault("time_awareness_enabled", True)
        restored.setdefault("time_awareness_tool_timestamps", True)
        restored.setdefault(
            "time_awareness_started_at",
            _epoch_from_iso(restored.get("session_start_ts")) or time.time())
        restored.setdefault("time_awareness_last_reply_at", None)
        restored.setdefault("time_awareness_last_tool_ms", None)
        # Old snapshots predate the awareness switches: backfill defaults.
        for _t in AWARENESS_TYPES:
            cast("dict[str, Any]", restored).setdefault(
                f"{_t}_awareness_enabled", True)
        cast("dict[str, Any]", restored).setdefault("_awareness_file_watch", {})
        # Replace event handler if a new one was provided.
        if on_event is not None:
            restored["on_event"] = on_event
        # Apply keyword overrides that the caller explicitly passed.
        if cache_key is not None:
            restored["cache_key"] = cache_key
        if max_output_tokens is not None:
            restored["max_output_tokens"] = max_output_tokens
        # Opt-in parallel tool dispatch: an explicit schema flag re-applies on
        # resume; otherwise the restored value is kept.  Old snapshots predate
        # the feature — backfill the defaults (off, 8 workers).
        if "parallel_tool_dispatch" in schema:
            restored["parallel_tool_dispatch"] = bool(schema["parallel_tool_dispatch"])
        restored.setdefault("parallel_tool_dispatch", False)
        if "parallel_tool_dispatch_max_workers" in schema:
            restored["parallel_tool_dispatch_max_workers"] = int(
                schema["parallel_tool_dispatch_max_workers"])
        restored.setdefault("parallel_tool_dispatch_max_workers", 8)
        if tool_executor is not None:
            restored["tool_executor"] = tool_executor
        # Snapshots older than the loop handoff take the spec's values.
        restored.setdefault("loop_handoff_enabled", handoff_enabled)
        restored.setdefault("loop_handoff_max_restarts", handoff_max_restarts)
        if loop_handoff_enabled is not None:
            restored["loop_handoff_enabled"] = loop_handoff_enabled
        if loop_handoff_max_restarts is not None:
            restored["loop_handoff_max_restarts"] = loop_handoff_max_restarts
        # Compaction overrides.
        if compaction_enabled is not None:
            restored["compaction_enabled"] = compaction_enabled
        if compaction_trigger_tokens is not None:
            restored["compaction_trigger_tokens"] = compaction_trigger_tokens
        if compaction_target_tokens is not None:
            restored["compaction_target_tokens"] = compaction_target_tokens
        if compaction_keep_last_turns is not None:
            restored["compaction_keep_last_turns"] = compaction_keep_last_turns
        if compaction_policy is not None:
            restored["compaction_policy"] = compaction_policy
        if compaction_min_chars is not None:
            restored["compaction_min_chars"] = compaction_min_chars
        if min_cacheable_tokens is not None:
            restored["min_cacheable_tokens"] = min_cacheable_tokens
        if cache_ttl_seconds is not None:
            restored["cache_ttl_seconds"] = int(cache_ttl_seconds)
        if token_awareness_enabled is not None:
            restored["token_awareness_enabled"] = token_awareness_enabled
        if token_awareness_budget_tokens is not None:
            restored["token_awareness_budget_tokens"] = token_awareness_budget_tokens
        if token_awareness_reminder_tokens is not None:
            restored["token_awareness_reminder_tokens"] = token_awareness_reminder_tokens
        if token_awareness_update_every is not None:
            restored["token_awareness_update_every"] = token_awareness_update_every
        if time_awareness_enabled is not None:
            restored["time_awareness_enabled"] = time_awareness_enabled
        if time_awareness_tool_timestamps is not None:
            restored["time_awareness_tool_timestamps"] = time_awareness_tool_timestamps
        if user_awareness_enabled is not None:
            restored["user_awareness_enabled"] = user_awareness_enabled
        if system_awareness_enabled is not None:
            restored["system_awareness_enabled"] = system_awareness_enabled
        if git_awareness_enabled is not None:
            restored["git_awareness_enabled"] = git_awareness_enabled
        if change_awareness_enabled is not None:
            restored["change_awareness_enabled"] = change_awareness_enabled
        if durable is not None:
            restored["durable"] = durable
        # Hooks: restored sessions keep their configured hooks unless the
        # caller passes an explicit override; load-from-source happens in
        # _collect_hook_layers for fresh sessions, so a restore keeps the
        # entries that were already parsed into the session dict.
        if hooks_enabled is not None:
            restored["hooks_enabled"] = hooks_enabled
        if hooks is not None:
            _load_hooks(cast("dict[str, Any]", restored), hooks)
        restored.setdefault("hooks_enabled", True)
        if step_reducer is not None:
            restored["step_reducer"] = step_reducer
        # Control socket: runtime-only, like step_reducer above.  A passed-in
        # *session* dict may still carry a live server (e.g. a caller
        # rebuilding the client in place) — close it before deciding whether
        # to start a fresh one, so restoring never leaks the old thread/socket.
        _old_server = restored.get("_control_server")
        if _old_server is not None:
            _old_server.close()
        if control_socket:
            restored["_control_inbox"] = queue.Queue()
            _ctrl_path = _control_socket_path(
                model, restored.get("session_id") or "", restored.get("session_dir"))
            restored["_control_server"] = ControlServer(_ctrl_path, restored)
            restored["control_socket_enabled"] = True
            restored["control_socket_path"] = _ctrl_path
        else:
            restored.pop("_control_server", None)
            restored.pop("_control_inbox", None)
            restored["control_socket_enabled"] = False
        # Reopen (or start) the session journal on restore.
        restored["_journal"] = (
            SessionJournal(_journal_path(restored.get("model") or "unknown",
                                         restored.get("session_id") or "",
                                         restored.get("session_dir")),
                           exclusive=bool(restored.get("session_dir")))
            if (restored.get("durable", True) or restored.get("session_dir")) else None
        )
        # Log the restoration event.
        _log(restored, {"type": "session_restored",
                        "session_id": restored.get("session_id"),
                        "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
        _emit(restored, "session_restored",
              session_id=restored.get("session_id"),
              fmt=f"{DIM}Restored session {restored.get('session_id')} "
                  f"({len(restored.get('messages', []))} messages){RESET}")
        if not bare:
            _awareness_checklist(restored)
        return restored

    # ── Build a brand-new session ──────────────────────────────────────
    sys_msg = (
        "" if structured and bare else
        "You are a helpful coding agent. Use the provided tools to complete the task."
        " When finished, reply in plain text."
        if structured else inline_system_prompt(tools)
    )

    # Append any model-specific system prompt supplement.
    if system_prompt_supplement:
        sys_msg += ("\n\n" if sys_msg else "") + system_prompt_supplement

    # User / system / git / change awareness switches: explicit kwarg →
    # schema → default (on).  user/system/git gate the environment block
    # and CLAUDE.md; change guards the per-turn <ground_moved> note.
    user_enabled = (
        user_awareness_enabled if user_awareness_enabled is not None
        else schema.get("user_awareness_enabled", True)
    )
    system_enabled = (
        system_awareness_enabled if system_awareness_enabled is not None
        else schema.get("system_awareness_enabled", True)
    )
    git_enabled = (
        git_awareness_enabled if git_awareness_enabled is not None
        else schema.get("git_awareness_enabled", True)
    )
    change_enabled = (
        change_awareness_enabled if change_awareness_enabled is not None
        else schema.get("change_awareness_enabled", True)
    )

    claude_md = Path.home() / ".claude" / "CLAUDE.md"
    if user_enabled and claude_md.exists():
        sys_msg += "\n\n" + claude_md.read_text()

    agents_md = Path.cwd() / "AGENTS.md"
    if not bare and agents_md.exists():
        sys_msg += "\n\n" + agents_md.read_text()

    # Environment awareness: user identity, git status, cwd, OS, date,
    # scratchpad — plus this session's id and transcript path.
    session_id = resumed_from if resumed_from else uuid.uuid4().hex[:12]
    log_path = _open_log(model, session_id, session_dir)
    if not bare:
        sys_msg += "\n\n" + environment_context(
            model, schema.get("version"), session_id=session_id,
            session_file=log_path,
            enabled={"user": user_enabled, "system": system_enabled, "git": git_enabled})

    # Token awareness: resolve the four knobs (explicit kwarg → schema →
    # default) before building the system prompt, which declares the budget.
    ta_enabled = (
        token_awareness_enabled if token_awareness_enabled is not None
        else schema.get("token_awareness_enabled", True)
    )
    # The compaction trigger the schema names none: a share of the window the
    # schema names (else DEFAULT_CONTEXT_WINDOW), so a spec that only declares
    # `context_window` still compacts relative to its own size.
    _default_trigger = int(
        (schema.get("context_window") or DEFAULT_CONTEXT_WINDOW)
        * DEFAULT_COMPACTION_TRIGGER_SHARE)
    ta_budget = (
        token_awareness_budget_tokens if token_awareness_budget_tokens is not None
        else schema.get("token_awareness_budget_tokens")
        or schema.get("context_window")
        or (compaction_trigger_tokens if compaction_trigger_tokens is not None
            else schema.get("compaction_trigger_tokens", _default_trigger))
    )
    ta_reminder = (
        token_awareness_reminder_tokens if token_awareness_reminder_tokens is not None
        else schema.get("token_awareness_reminder_tokens",
                        DEFAULT_TOKEN_AWARENESS_REMINDER_TOKENS)
    )
    ta_update_every = max(1, int(
        token_awareness_update_every if token_awareness_update_every is not None
        else schema.get("token_awareness_update_every", 1)
    ))
    if ta_enabled:
        sys_msg += "\n\n" + _TOKEN_AWARENESS_SYSTEM.format(budget=ta_budget)

    # Time awareness: explicit kwarg → schema → default (on).
    time_enabled = (
        time_awareness_enabled if time_awareness_enabled is not None
        else schema.get("time_awareness_enabled", True)
    )
    time_stamps = (
        time_awareness_tool_timestamps if time_awareness_tool_timestamps is not None
        else schema.get("time_awareness_tool_timestamps", True)
    )
    if time_enabled:
        sys_msg += "\n\n" + _TIME_AWARENESS_SYSTEM

    if change_enabled:
        sys_msg += "\n\n" + _CHANGE_AWARENESS_SYSTEM

    streaming = bool(
        (schema.get("provider_api_support") or {})
        .get("streaming", {})
        .get("supported", False)
    )
    session_start_ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    # ── hooks: discover config layers, merge additively ───────────────────
    from .hooks import dedupe_entries as _dedupe_hook_entries
    from .hooks import parse_hooks_config as _parse_hooks_config
    behaviour_hooks = behaviour.get("hooks")
    hook_sources: list[Any] = []
    # Explicit kwarg first, then the spec's behaviour hooks, then the
    # project layer (<git-root>/.agentknit/hooks.json) and the user layer.
    if hooks is not None:
        hook_sources.append(hooks)
    if behaviour_hooks:
        hook_sources.append(behaviour_hooks)
    # Each layer is a hooks.json plus a hooks/ directory, where dropping an
    # executable script *is* the registration — no JSON needed.
    hook_sources.append(_git_root() / ".agentknit" / "hooks.json")
    hook_sources.append(_git_root() / ".agentknit" / "hooks")
    hook_sources.append(Path.home() / ".agentknit" / "hooks.json")
    hook_sources.append(Path.home() / ".agentknit" / "hooks")
    session_hooks: list[HookEntry] = []
    for source in hook_sources:
        entries, warnings = _parse_hooks_config(source)
        session_hooks.extend(entries)
        for w in warnings:
            # Missing files are normal (layers are optional); anything else
            # is a real config problem worth surfacing at startup.
            if "not found" not in w:
                print(f"{YEL}⚠ hooks: {w}{RESET}", file=sys.stderr)
    # A hooks.json entry and a discovered script can name the same file; run it once.
    session_hooks = _dedupe_hook_entries(session_hooks)
    session = cast(Session, {
        "messages":        [{"role": "system", "content": sys_msg,
                             "ts": session_start_ts}],
        "tools":           tools,
        "structured":      structured,
        "tool_dispatch":   tool_dispatch,
        "tool_executor":   tool_executor,
        "session_id":      session_id,
        "cache_key":       cache_key or session_id,
        "model":           model,
        "endpoint":        schema.get("endpoint", ""),
        # Where the spec came from and the cap it sets, so an error inside a
        # turn can name the file to edit (a spec built in memory has no
        # file: the key is then absent, and the error says "the agent spec").
        **({"spec_path": schema["_spec_path"]} if schema.get("_spec_path") else {}),
        "command_timeout": schema.get("command_timeout", openai.DEFAULT_SUBPROCESS_TIMEOUT),
        # Auth *configuration* (never the resolved key itself) so a snapshot
        # can be replayed without the wrapper that injected it.  One key
        # source only: keyring (keyring_service+keyring_username) takes
        # precedence over key_env, mirroring _get_key_for_schema's resolution
        # order.  "auth" (the scheme, e.g. "opencode-github-copilot") is
        # orthogonal and always recorded when present.
        "auth":            ({k: schema[k] for k in
                            ("auth", "inference_db", "keyring_service", "keyring_username")
                            if schema.get(k) is not None}
                           if schema.get("keyring_service") and schema.get("keyring_username")
                           else {k: schema[k] for k in ("auth", "inference_db", "key_env")
                                 if schema.get(k) is not None}),
        "session_dir":     Path(session_dir) if session_dir is not None else None,
        "log_path":        log_path,
        "_log_pending":    [],
        "non_interactive": non_interactive,
        "usage_totals":    {"prompt": 0, "completion": 0, "total": 0,
                            "cached": 0, "cache_write": 0, "reasoning": 0},
        "provider":        schema.get("provider"),
        "max_output_tokens": max_output_tokens or schema.get("max_output_tokens"),
        "strict_cache_proof": strict_cache_proof,
        "reports_prompt_tokens": schema.get("reports_prompt_tokens", True),
        "reports_cache_on_hit_only": bool(schema.get("reports_cache_on_hit_only", False)),
        "llm_call_count":  0,
        "_cache_status":   "ok",
        "on_event":        on_event or _default_event_handler,
        "streaming":       streaming,
        "options":         schema.get("options") or [],
        "request_params":  dict(schema.get("request_params") or {}),
        "session_start_ts": session_start_ts,
        "compaction_enabled": (
            compaction_enabled if compaction_enabled is not None
            else schema.get("compaction_enabled", True)
        ),
        "compaction_trigger_tokens": (
            compaction_trigger_tokens if compaction_trigger_tokens is not None
            else schema.get("compaction_trigger_tokens")
            or int((schema.get("context_window") or DEFAULT_CONTEXT_WINDOW)
                   * DEFAULT_COMPACTION_TRIGGER_SHARE)
        ),
        "compaction_target_tokens": (
            compaction_target_tokens if compaction_target_tokens is not None
            else schema.get("compaction_target_tokens", DEFAULT_COMPACTION_TARGET_TOKENS)
        ),
        "compaction_keep_last_turns": (
            compaction_keep_last_turns if compaction_keep_last_turns is not None
            else schema.get("compaction_keep_last_turns", DEFAULT_COMPACTION_KEEP_LAST_TURNS)
        ),
        "compaction_policy": (
            compaction_policy if compaction_policy is not None
            else schema.get("compaction_policy", "threshold")
        ),
        "compaction_min_chars": (
            compaction_min_chars if compaction_min_chars is not None
            else schema.get("compaction_min_chars", 0)
        ),
        "compaction_last_prompt_tokens": 0,
        "loop_detection_enabled": loop_detection_enabled,
        "loop_detection_max_repeats": loop_detection_max_repeats,
        "loop_detection_window": loop_detection_window,
        "loop_handoff_enabled": handoff_enabled,
        "loop_handoff_max_restarts": handoff_max_restarts,
        "min_cacheable_tokens": (
            min_cacheable_tokens if min_cacheable_tokens is not None
            else schema.get("min_cacheable_tokens", DEFAULT_MIN_CACHEABLE_TOKENS)
        ),
        # Prefix-cache TTL: explicit kwarg → schema → DEFAULT_CACHE_TTL_SECONDS
        # (= CACHE_COLD_GAP_SECONDS), so undeclared sessions keep the old
        # cold-resume classification unchanged.
        "cache_ttl_seconds": int(
            cache_ttl_seconds if cache_ttl_seconds is not None
            else schema.get("cache_ttl_seconds", DEFAULT_CACHE_TTL_SECONDS)),
        "_cache_last_proof_ts": None,
        "tool_ttl_seconds": (
            tool_ttl_seconds if tool_ttl_seconds is not None
            else schema.get("tool_ttl_seconds")
        ),
        # Opt-in concurrent dispatch of several tool calls in one assistant
        # message (schema["parallel_tool_dispatch"]); off by default keeps
        # the sequential loop, and the worker cap bounds the fan-out.
        "parallel_tool_dispatch": bool(schema.get("parallel_tool_dispatch", False)),
        "parallel_tool_dispatch_max_workers": int(
            schema.get("parallel_tool_dispatch_max_workers", 8)),
        "token_awareness_enabled": bool(ta_enabled),
        "token_awareness_budget_tokens": int(ta_budget),
        "token_awareness_reminder_tokens": int(ta_reminder),
        "token_awareness_update_every": ta_update_every,
        "token_awareness_last_remaining": None,
        "time_awareness_enabled": bool(time_enabled),
        "time_awareness_tool_timestamps": bool(time_stamps),
        "time_awareness_started_at": (_epoch_from_iso(session_start_ts)
                                      or time.time()),
        "time_awareness_last_reply_at": None,
        "time_awareness_last_tool_ms": None,
        "user_awareness_enabled": bool(user_enabled),
        "system_awareness_enabled": bool(system_enabled),
        "git_awareness_enabled": bool(git_enabled),
        "change_awareness_enabled": bool(change_enabled),
        # change-awareness runtime state (not snapshotted): git digest and
        # (mtime, size) of files observed through this session's tools.
        "_awareness_git_digest": None,
        "_awareness_file_watch": {},
        # Durable recovery: append-only WAL of every in-turn state change.
        "durable": (
            True if session_dir is not None else
            (schema.get("durable", True) if durable is None else durable)
        ),
        "_journal": SessionJournal(
            _journal_path(model, session_id, session_dir),
            exclusive=session_dir is not None) if (
                session_dir is not None or
                (durable if durable is not None else schema.get("durable", True))
            ) else None,
        "durable_sink": durable_sink,
        "_durable_capture": session_dir is not None or durable_sink is not None,
        # ── hooks ────────────────────────────────────────────────────────
        "hooks": session_hooks,
        "hooks_enabled": (
            hooks_enabled if hooks_enabled is not None
            else schema.get("hooks_enabled", True)
        ),
        "step_reducer": step_reducer,
        "_hook_state": {"turn_id": None, "stop_hook_active": False,
                        "pending_context": [], "async_results": []},
        "_cwd": Path.cwd(),
    })
    # The system prompt becomes durable before the session can send it or
    # report any startup event.
    _persist_record(session, {"type": "message", "msg": session["messages"][0]})
    _log(session, {"type": "session_start", "model": model,
                   "endpoint": schema.get("endpoint", ""),
                   "session_id": session_id,
                   "mode": behaviour.get("call_delivery_mode"),
                   "non_interactive": non_interactive,
                   "command_timeout": session["command_timeout"],
                   **({"spec_path": session["spec_path"]} if "spec_path" in session else {}),
                   "cwd": os.getcwd(),
                   "sandbox_policy": (tool_executor.policy.metadata()  # type: ignore[union-attr]
                                      if getattr(tool_executor, "policy", None) else None),
                   "ts": session_start_ts})
    # SessionStart hooks: context-only, cannot block.  additionalContext is
    # appended to the system prompt (developer context at conversation
    # start); the pending-queue path is for mid-conversation events.
    _ss = _fire_hooks(session, "SessionStart",
                      matcher_values=["resume" if resumed_from else "startup"],
                      source="resume" if resumed_from else "startup")
    _ss_ctx = _ss.additional_context
    _async_ctx = _drain_pending_hook_context(session)
    for _ctx in (_ss_ctx, _async_ctx):
        if _ctx:
            session["messages"][0]["content"] += "\n\n" + _ctx
    if _ss_ctx:  # in the system prompt now: not a second time on the next tool result
        _pending = (session.get("_hook_state") or {}).get("pending_context") or []
        if _ss_ctx in _pending:
            _pending.remove(_ss_ctx)
    if resumed_from:
        new_prompt = session["messages"][0]
        flatten_resume = bool(behaviour.get("resume_rejects_stale_tool_call_ids"))
        if session_dir is not None:
            custom_snapshot = _snapshot_path(model, resumed_from, session_dir)
            if custom_snapshot.exists():
                with custom_snapshot.open() as f:
                    raw_snapshot = json.load(f)
                raw_messages = raw_snapshot.get("messages", raw_snapshot) if isinstance(raw_snapshot, dict) else raw_snapshot
                loaded = _normalise_for_resume(raw_messages, flatten=flatten_resume) if isinstance(raw_messages, list) else None
            else:
                loaded = None
        else:
            loaded = _load_messages_snapshot(model, resumed_from, flatten=flatten_resume)
        if loaded:
            session["messages"] = loaded
            _log(session, {"type": "session_resumed", "resumed_from": resumed_from,
                           "messages_loaded": len(loaded),
                           "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            _emit(session, "session_resumed",
                  session_id=resumed_from, messages_loaded=len(loaded),
                  fmt=f"{DIM}Resumed session {resumed_from} "
                      f"({len(loaded)} messages in context){RESET}")
        else:
            loaded_other, source_model = _find_snapshot_in_other_models(
                model, resumed_from, flatten=flatten_resume)
            if loaded_other:
                session["messages"] = loaded_other
                _log(session, {"type": "session_resumed", "resumed_from": resumed_from,
                               "resumed_from_model": source_model,
                               "messages_loaded": len(loaded_other),
                               "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                _emit(session, "session_resumed",
                      session_id=resumed_from, messages_loaded=len(loaded_other),
                      source_model=source_model,
                      fmt=(f"{YEL}No snapshot for {resumed_from!r} under "
                           f"{safe_model_name(model)}; loaded from {source_model}{RESET}\n"
                           f"{DIM}Resumed session {resumed_from} "
                           f"({len(loaded_other)} messages in context){RESET}"))
            else:
                _emit(session, "session_resumed",
                      session_id=resumed_from, messages_loaded=0,
                      fmt=(f"{YEL}Warning: no snapshot found for session {resumed_from!r} "
                           f"in this or other model trajectories — starting fresh{RESET}"))
        # ── durable recovery ─────────────────────────────────────────────
        # The journal records state changes the turn-boundary snapshot cannot:
        # messages appended after the last snapshot and the outcome of every
        # tool call.  Prefer it whenever it knows at least as much.
        journal_state = replay_journal(_journal_path(model, resumed_from, session_dir))
        if journal_state.entries_replayed and (
            not session["messages"] or journal_state.mid_turn
            or len(journal_state.messages) > 1
        ):
            snap_count = len(session["messages"])
            # Reuse the snapshot normalisation (merge same-role messages,
            # optionally flatten stale tool-call IDs) so the recovered
            # history is API-safe, then layer the pending-tool recovery
            # note on top.
            recovered = _normalise_for_resume(
                journal_state.messages, flatten=flatten_resume)
            # Only a session_dir journal holds the system prompt.  Otherwise
            # keep the snapshot's, or the one just built.
            if recovered[:1] and recovered[0].get("role") != "system":
                recovered[:0] = [m for m in session["messages"][:1]
                                 if m.get("role") == "system"]
            session["messages"] = recovered
            _log(session, {"type": "journal_recovered", "resumed_from": resumed_from,
                           "entries_replayed": journal_state.entries_replayed,
                           "messages_loaded": len(journal_state.messages),
                           "pending_tool_calls": [
                               {"call_id": p.call_id, "name": p.name}
                               for p in journal_state.pending_tool_calls],
                           "mid_turn": journal_state.mid_turn,
                           "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            _emit(session, "journal_recovered",
                  entries_replayed=journal_state.entries_replayed,
                  messages_loaded=len(journal_state.messages),
                  pending=len(journal_state.pending_tool_calls),
                  mid_turn=journal_state.mid_turn,
                  fmt=(f"{DIM}Recovered {len(journal_state.messages)} messages from the "
                       f"durable journal (snapshot had {snap_count}){RESET}"))
            if journal_state.pending_tool_calls:
                calls = "\n".join(
                    f"- {p.name}({json.dumps(p.args, ensure_ascii=False)})"
                    for p in journal_state.pending_tool_calls)
                session["messages"].append({
                    "role": "user",
                    "content": _PENDING_TOOL_NOTE.format(calls=calls),
                    "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                })
            if journal_state.unreceived_results:
                # Only results for calls still part of the resumed
                # conversation are relevant, and only as digests — full
                # payloads would blow the context window (a session with
                # hundreds of finished calls produced a >2.5 MB note that
                # survived compaction and exceeded DeepSeek's 1M limit).
                relevant = [
                    r for r in journal_state.unreceived_results
                    if r.call_id in {
                        str(tc.get("id"))
                        for m in session["messages"]
                        for tc in (m.get("tool_calls") or [])
                    }
                ]
                if relevant:
                    results = "\n".join(
                        f"- {r.name or r.call_id}: "
                        f"{r.summary(_UNRECEIVED_RESULT_MAX_CHARS)}"
                        for r in relevant)
                    if len(results) > _UNRECEIVED_RESULTS_MAX_CHARS:
                        results = (results[:_UNRECEIVED_RESULTS_MAX_CHARS]
                                   + "\n…[truncated]")
                    session["messages"].append({
                        "role": "user",
                        "content": (
                            "SYSTEM RECOVERY NOTE: These tool calls completed "
                            "just before the crash but their results were "
                            "never shown to you; treat these result digests "
                            "as observed (re-run the tool if you need the "
                            "full output):\n"
                            f"{results}"
                        ),
                        "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                    })
        # Snapshots saved after a resume that dropped the system prompt lack it.
        if not session["messages"] or session["messages"][0].get("role") != "system":
            session["messages"].insert(0, new_prompt)
    if _ss_ctx and _ss_ctx not in str(session["messages"][0].get("content", "")):
        # Resumed: the snapshot's system message replaced the one carrying the
        # SessionStart context, so it rides on the next prompt instead.
        session.setdefault("_hook_state", {}).setdefault("pending_context", []).append(_ss_ctx)
    if control_socket:
        session["_control_inbox"] = queue.Queue()
        control_path = _control_socket_path(model, session_id, session_dir)
        session["_control_server"] = ControlServer(control_path, session)
        session["control_socket_enabled"] = True
        session["control_socket_path"] = control_path
    # Deferred tool loading: kwarg → spec → off.  Only touches sessions that
    # opt in or declare deferred tools, so existing sessions are unchanged.
    loading = tool_loading or schema.get("tool_loading")
    if loading or any(_deferred.is_deferred(t) for t in session["tools"]):
        _deferred.prepare(cast("dict[str, Any]", session), loading or "eager", tool_search)
    if not bare:
        _awareness_checklist(session)
    if sys.stdin.isatty() and sys.stdout.isatty():  # a terminal session: what a crash leaves to reopen
        _registry.register(session)
    return session


def _error_metadata(
    exc: BaseException,
    session: Session,
    client: object | None = None,
    request_started_at: float | None = None,
) -> "dict[str, Any]":
    """Return stable, machine-readable fields for an error event/log record."""
    http_status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if http_status is None and response is not None:
        http_status = getattr(response, "status_code", None)
    if http_status is None:
        # urllib.error.HTTPError exposes the status as ``code`` rather than
        # ``status_code``; accepting it also makes wrapped HTTP clients useful.
        http_status = getattr(exc, "code", None)
    if not isinstance(http_status, int):
        http_status = None

    is_subprocess = (
        isinstance(client, SubprocessOpenAI)
        or str(session.get("endpoint", "")).startswith("run://")
    )
    elapsed_s = None
    if request_started_at is not None:
        elapsed_s = round(max(0.0, time.monotonic() - request_started_at), 3)
    return {
        "error_class": type(exc).__name__,
        "http_status": http_status,
        "error_code": getattr(exc, "error_code", None),
        "error_message": getattr(exc, "error_message", None),
        "elapsed_s": elapsed_s,
        "adapter": "subprocess" if is_subprocess else "http",
    }


def _completion_timeout_text(exc: CompletionTimeoutError, session: Session) -> str:
    """The operator-facing text for a completion that hit ``command_timeout``.

    The exception says what happened (cap, text received, retries, provider
    waits) and how to raise the cap. This adds the one retry instruction,
    for the way the session is run: ``/c`` in a REPL, or the command that
    resumes the session for a later run, the only way in one-shot mode
    where no slash command can be typed.

    When the session was started from a spec file, the sentence that says
    where to raise the cap names that file instead of "the agent spec".
    """
    session_id = session["session_id"]
    # A session built without init_session (an embedder's hand-made dict)
    # may lack the model; the command then resumes on whatever the program
    # defaults to, which is what the operator started.
    model = session.get("model") or ""
    # The running program is the command to resume with.
    resume_cmd = _build_resume_cmd(model, session_id,
                                   default_program=sys.argv[0] if sys.argv else "",
                                   include_model=None,
                                   control_socket=bool(session.get("control_socket_enabled")))
    resume_cmd = " ".join(resume_cmd.split())
    if session.get("non_interactive"):
        retry = f"Resume with {resume_cmd} to retry the same request"
    else:
        retry = (f"Retry with /c (same conversation, no new message), or resume "
                 f"with {resume_cmd}")
    # The exception ends with the generic sentence about the agent spec. A
    # session started from a spec file names that file instead: it is the
    # one the operator edits to raise the cap.
    text = str(exc)
    spec_path = session.get("spec_path")
    if spec_path and text.endswith(RAISE_CAP_HINT):
        text = (f"{text[:-len(RAISE_CAP_HINT)]}. Raise command_timeout in "
                f"{spec_path} if this model legitimately needs longer.")
    return f"{text} {retry}."


def _emit_and_log_error(
    session: Session,
    exc: BaseException,
    text: str,
    fmt: str,
    *,
    client: object | None = None,
    request_started_at: float | None = None,
    log_type: str = "error",
    error_kind: str | None = None,
) -> None:
    """Emit and persist an error with consistent structured diagnostics."""
    fields = _error_metadata(exc, session, client, request_started_at)
    _emit(session, "error", text=text, **fields, fmt=fmt)
    record = {"type": log_type, "error": text, **fields,
              "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    if error_kind is not None:
        record["error_kind"] = error_kind
    _log(session, record)


def _backend_stamp(client: "openai.OpenAI | SubprocessOpenAI") -> "dict[str, Any] | None":
    """The serving backend's self-declaration, if the client knows one.

    Subprocess backends answer over a channel with no HTTP headers, so the only
    place provenance can live is the payload. best-effort-completions stamps
    `best_effort: {tier, backend, model}` on every response; anything else that
    sets a plain `model` field gets that much. HTTP responses carry provider
    info elsewhere and are out of scope here.
    """
    if not isinstance(client, SubprocessOpenAI):
        return None
    raw = getattr(client, "_last_raw", None) or {}
    if not isinstance(raw, dict):
        return None
    served = raw.get("best_effort")
    if isinstance(served, dict):
        return {"backend": served}
    if raw.get("model"):
        return {"backend": {"model": raw["model"]}}
    return None


def _complete(client: openai.OpenAI | SubprocessOpenAI, session: Session, **kwargs: Any) -> Any:
    # Endpoint-declared fields win over caller arguments. Only temperature has
    # a named client argument; all other fields (seed, reasoning_effort, ...)
    # travel in extra_body so the HTTP client can serialize them verbatim.
    request_params = session.get("request_params") or {}
    if "temperature" in request_params:
        kwargs["temperature"] = request_params["temperature"]
    # "exclude-user" in the options: the provider (Mistral) rejects the field.
    if "exclude-user" not in session.get("options", []):
        kwargs["user"] = session["cache_key"]
    # Also done by the client; done here too so the durable request record
    # below, and an injected client, get exactly what the provider gets.
    kwargs["messages"] = wire_messages(kwargs.get("messages") or [])
    if session.get("max_output_tokens"):
        kwargs.setdefault("max_tokens", session["max_output_tokens"])

    extra = kwargs.pop("extra_body", None) or {}
    extra.update({key: value for key, value in request_params.items() if key != "temperature"})

    # Some providers (e.g. NVIDIA NIM) reject unknown extra_body fields.
    # The agent spec can list "exclude-prompt_cache_key" in its "options" array
    # to skip sending prompt_cache_key in extra_body.
    if "exclude-prompt_cache_key" not in session.get("options", []):
        extra.setdefault("prompt_cache_key", session["cache_key"])

    is_openrouter = "openrouter.ai" in (client.base_url.host or "")
    if is_openrouter:
        # OpenRouter only reports cache/cost token details when usage
        # accounting is explicitly requested.
        extra.setdefault("usage", {"include": True})
        # Pin provider routing so every turn hits the same backend — prompt
        # caches are provider-specific and unpinned routing load-balances
        # across providers, which destroys cache continuity.
        if session.get("provider"):
            extra.setdefault("provider", session["provider"])

    kwargs["extra_body"] = extra
    kwargs["on_rate_limit_wait"] = _rate_limit_wait_callback(session)

    # Do not include callbacks (or any authentication transport state) in the
    # durable request.  This is the exact model request payload otherwise.
    request = {key: value for key, value in kwargs.items()
               if not key.startswith("on_")}
    _persist_record(session, {"type": "model_request", "request": request})

    def _on_raw_response(frame: Any) -> None:
        _persist_record(session, {"type": "model_response_frame", "frame": frame})

    def _on_request_attempt(attempt: Any) -> None:
        _persist_record(session, {"type": "model_request_attempt", "attempt": attempt})

    session["_content_was_streamed"] = False
    if session.get("streaming"):
        streamed: list[str] = []
        reasoned: list[str] = []

        def _on_delta(piece: str) -> None:
            first = not streamed
            streamed.append(piece)
            if first:
                prefix = "\n\n" if reasoned else "\n"
                fmt = f"{prefix}{GREEN}{BOLD}» {RESET}{piece}"
            else:
                fmt = piece
            _emit(session, "content_delta", text=piece, first=first,
                  no_newline=True, fmt=fmt)

        def _on_reasoning(piece: str) -> None:
            first = not reasoned
            reasoned.append(piece)
            prefix = f"\n{DIM}[thinking]{RESET} " if first else ""
            fmt = f"{prefix}{DIM}{piece}{RESET}"
            _emit(session, "reasoning_delta", text=piece, first=first,
                  no_newline=True, fmt=fmt)

        stream_callbacks: dict[str, Any] = {}
        if isinstance(client, (openai.OpenAI, SubprocessOpenAI)):
            stream_callbacks["on_raw_response"] = _on_raw_response
            stream_callbacks["on_request_attempt"] = _on_request_attempt
        resp = client.chat.completions.create(
            **kwargs,
            on_content_delta=_on_delta,
            on_reasoning_delta=_on_reasoning,
            **stream_callbacks,
        )
        if streamed:
            # Reasoning always precedes content in the SSE stream, so flush
            # the reasoning sequence first: event consumers that buffer
            # deltas (e.g. the TUI) wait for `reasoning_stream_end` to write
            # the trace, and would otherwise drop it whenever content also
            # streamed.  The empty `fmt` keeps the terminal renderer a no-op —
            # there, the first content delta already terminated the
            # `[thinking]` line with its own newline prefix.
            if reasoned:
                _emit(session, "reasoning_stream_end", no_newline=True, fmt="")
            _emit(session, "content_stream_end", no_newline=True, fmt="\n")
            session["_content_was_streamed"] = True
        elif reasoned:
            _emit(session, "reasoning_stream_end", no_newline=True, fmt="\n")
    else:
        response_callbacks: dict[str, Any] = {}
        if isinstance(client, (openai.OpenAI, SubprocessOpenAI)):
            response_callbacks["on_raw_response"] = _on_raw_response
            response_callbacks["on_request_attempt"] = _on_request_attempt
        resp = client.chat.completions.create(**kwargs, **response_callbacks)

    _persist_record(session, {"type": "model_response", "response": {
        "content": getattr(resp.choices[0].message, "content", None),
        "reasoning": getattr(resp, "reasoning", None),
        "tool_calls": [
            {"id": tc.id, "type": tc.type, "name": tc.function.name,
             "arguments": tc.function.arguments}
            for tc in (getattr(resp.choices[0].message, "tool_calls", None) or [])
        ],
    }})

    # Sticky provider: lock onto whichever provider served the first call so
    # the rest of the session reuses one provider's prefix cache. An explicit
    # per-spec `provider` (set above) takes precedence and skips this.
    if is_openrouter and not session.get("provider"):
        served = getattr(resp, "provider", None)
        if served:
            session["provider"] = {"order": [served], "allow_fallbacks": False}
            _emit(session, "provider_pinned", provider=served,
                  fmt=f"{DIM}{MAG}[provider] pinned to {served} for this session{RESET}")
            _log(session, {"type": "provider_pinned", "provider": served,
                   "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
    return resp


def compact_session(
    client: openai.OpenAI | SubprocessOpenAI,
    model: str,
    session: Session,
    prompt_tokens: int | None = None,
) -> bool:
    """Replace the oldest portion of the conversation with a continuation-oriented summary.

    *prompt_tokens* is the server-reported prompt size that triggered the
    compaction (when known — threshold/every-turn policies); it is shown in
    the ``compaction`` event as ``triggered at N tokens (P% to max size)``
    and omitted when unknown (manual ``/compact``, overflow retry).

    Keeps the system prompt and the most recent *compaction_keep_last_turns*
    non-system messages in raw form.  The kept boundary is snapped back to a
    user message so an assistant ``tool_calls`` message is never separated
    from its ``tool`` results (which would produce an API-invalid sequence)
    and the summary is always followed by a user turn.  The compacted portion
    is summarized by the model and replaced with a single assistant message
    tagged with ``compacted_summary=true`` metadata.

    Compaction runs in two phases: first a *pre-compaction* prompt asks the
    model to record everything it needs to keep working (the reply is kept
    as an assistant message), then the summary phase summarizes the prefix
    *including* that recorded state.

    If ``compaction_min_chars`` is set on the session, compaction is skipped
    when the compactable text is shorter than that — summarizing a tiny
    history costs an LLM call and can *grow* the context.

    Returns ``True`` if the history was compacted, ``False`` if skipped.
    """
    messages = session["messages"]
    # ── PreCompact hooks ───────────────────────────────────────────────
    # A block (or continue:false) skips this compaction; the hysteresis
    # watermark is not updated, so the next growth cycle re-triggers.
    trigger_kind = ("manual" if prompt_tokens is None and
                    not session.get("compaction_last_prompt_tokens") else "auto")
    pre = _fire_hooks(session, "PreCompact", matcher_values=[trigger_kind],
                      trigger=trigger_kind)
    if pre.block or pre.stop:
        _emit(session, "compaction_skipped", reason="PreCompact hook",
              fmt=f"{DIM}[compaction] skipped by PreCompact hook{RESET}")
        return False
    keep = session.get("compaction_keep_last_turns", DEFAULT_COMPACTION_KEEP_LAST_TURNS)
    # Server-reported prompt size at the trigger moment, for the user-facing
    # message.  Passed by the caller when known; falls back to the session
    # watermark (0 = never triggered, so unknown) so manual /compact and
    # overflow-retry paths simply omit the number.
    prompt_tokens = (prompt_tokens if prompt_tokens is not None
                     else session.get("compaction_last_prompt_tokens", 0) or None)
    # Adaptively shrink the kept suffix when the provider rejects the summary
    # request as too large: with a mis-sized trigger the history can be so big
    # that even keep_last_turns=2 overflows the window.  The loop below drops
    # to keep=0 (only the system prompt + summary survive) if needed.
    # Phase 2 can legitimately reject an oversized summary request; the
    # retry loop in compact_session() then shrinks `keep`.
    while True:
        try:
            if _compact_once(client, model, session, messages, keep,
                             trigger_kind=trigger_kind):
                return True
        except ContextWindowExceededError:
            pass  # fall through to the keep-shrink below
        else:
            return False  # skipped, nothing compactable
        if keep <= 0:
            return False
        keep = 0 if keep <= 1 else keep // 2
        _emit(session, "compaction_retry", keep=keep,
              fmt=f"{DIM}{MAG}[compaction] request too large; retrying with "
                  f"keep_last_turns={keep}{RESET}")


def _compact_once(
    client: openai.OpenAI | SubprocessOpenAI,
    model: str,
    session: Session,
    messages: list[dict[str, Any]],
    keep: int,
    trigger_kind: str = "auto",
) -> bool:
    """One compaction attempt keeping the last *keep* raw messages."""

    # Find the boundary: keep system prompt + last `keep` non-system messages.
    non_system_indices = [i for i, m in enumerate(messages) if m.get("role") != "system"]
    if len(non_system_indices) <= keep:
        return False  # nothing to compact

    split_idx = non_system_indices[-keep] if keep > 0 else len(messages)
    if keep > 0 and messages[split_idx].get("role") != "user":
        # Snap to a user-message boundary.  Prefer snapping back (keeping
        # more); if that would empty the compactable prefix, snap forward
        # (keeping fewer) instead.
        back = split_idx
        while back > non_system_indices[0] and messages[back].get("role") != "user":
            back -= 1
        if messages[back].get("role") == "user" and back > non_system_indices[0]:
            split_idx = back
        else:
            fwd = split_idx
            while fwd < len(messages) and messages[fwd].get("role") != "user":
                fwd += 1
            if fwd == len(messages):
                return False  # no clean boundary to split at
            split_idx = fwd

    prefix = messages[:split_idx]
    suffix = messages[split_idx:]
    # The summary calls go out without `tools`: deferred-tool references in
    # the summarized prefix would not resolve (glm answers 400).
    prefix = _deferred.before_compaction(prefix)

    if not any(m.get("role") != "system" for m in prefix):
        return False  # boundary snapping left nothing to compact

    min_chars = session.get("compaction_min_chars", 0) or 0
    if min_chars:
        compactable_chars = sum(
            len(m.get("content") or "") for m in prefix if m.get("role") != "system"
        )
        if compactable_chars < min_chars:
            return False

    # ── Phase 1: pre-compaction preservation prompt ─────────────────────────
    # Give the model a chance to record important state as an assistant
    # message *before* the prefix is summarized away.  Failure here is
    # non-fatal — we still proceed to the summary phase.
    pre_compaction_messages = wire_messages(prefix)
    pre_compaction_messages.append({"role": "user", "content": _PRE_COMPACTION_PROMPT})
    request_started_at = time.monotonic()
    try:
        _persist_record(session, {"type": "model_request", "purpose": "pre_compaction",
                                  "request": {"model": model, "messages": pre_compaction_messages,
                                              "temperature": 0,
                                              "max_tokens": session.get(
                                                  "compaction_target_tokens",
                                                  DEFAULT_COMPACTION_TARGET_TOKENS)}})
        pre_resp = client.chat.completions.create(
            model=model,
            messages=pre_compaction_messages,
            # Endpoint quirk (e.g. Kimi k3 accepts only temperature=1).
            temperature=(session.get("request_params") or {}).get("temperature", 0),
            max_tokens=session.get("compaction_target_tokens", DEFAULT_COMPACTION_TARGET_TOKENS),
            on_rate_limit_wait=_rate_limit_wait_callback(session),
            # Compaction must use the same streaming transport as regular
            # turns.  Besides token accounting, this enables the SSE stall
            # watchdog; a silent non-streaming request otherwise sleeps and
            # retries for tens of minutes with no visible progress.
            on_content_delta=lambda _piece: None,
        )
        _persist_record(session, {"type": "model_response", "purpose": "pre_compaction",
                                  "response": {"content": pre_resp.choices[0].message.content}})
        pre_content = (pre_resp.choices[0].message.content or "").strip()
    except Exception as exc:
        _emit(session, "compaction_preparation_skipped", reason=str(exc))
        pre_content = ""
    if pre_content:
        prefix = prefix + [
            {"role": "user", "content": _PRE_COMPACTION_PROMPT},
            {"role": "assistant", "content": pre_content},
        ]

    # ── Phase 2: summarize the (now augmented) prefix ───────────────────────
    compaction_messages = wire_messages(prefix)
    compaction_messages.append({"role": "user", "content": _COMPACTION_PROMPT})

    request_started_at = time.monotonic()
    try:
        _persist_record(session, {"type": "model_request", "purpose": "compaction",
                                  "request": {"model": model, "messages": compaction_messages,
                                              "temperature": 0,
                                              "max_tokens": session.get(
                                                  "compaction_target_tokens",
                                                  DEFAULT_COMPACTION_TARGET_TOKENS)}})
        resp = client.chat.completions.create(
            model=model,
            messages=compaction_messages,
            temperature=(session.get("request_params") or {}).get("temperature", 0),
            max_tokens=session.get("compaction_target_tokens", DEFAULT_COMPACTION_TARGET_TOKENS),
            on_rate_limit_wait=_rate_limit_wait_callback(session),
            on_content_delta=lambda _piece: None,
        )
    except RateLimitError as exc:
        err = f"Compaction rate limited: {exc}"
        _emit_and_log_error(session, exc, err, f"\n{RED}{err}{RESET}",
                            client=client, request_started_at=request_started_at,
                            log_type="compaction_error", error_kind="rate_limit")
        return False
    except Exception as exc:
        if _is_context_window_error(exc):
            # Summary request itself is too large: signal the caller to
            # retry with a smaller kept suffix.
            raise ContextWindowExceededError(str(exc)) from exc
        err = f"Compaction failed: {exc}"
        _emit_and_log_error(session, exc, err, f"\n{RED}{err}{RESET}",
                            client=client, request_started_at=request_started_at,
                            log_type="compaction_error")
        return False

    summary = (resp.choices[0].message.content or "").strip()
    _persist_record(session, {"type": "model_response", "purpose": "compaction",
                              "response": {"content": resp.choices[0].message.content}})
    if not summary:
        return False

    # Replace the compacted prefix with a single summary message, suffixed
    # with the post-compaction notice so the model knows it has token
    # headroom again (otherwise it keeps behaving as if the window were
    # still nearly full).
    system_msgs = [m for m in prefix if m.get("role") == "system"]
    budget = session.get("token_awareness_budget_tokens", 0) or 0
    budget_text = (f"the context window holds {budget} tokens"
                   if budget > 0 else "the context window is open again")
    summary_msg = {
        "role": "assistant",
        "content": summary + _POST_COMPACTION_NOTICE.format(budget=budget_text),
        "compacted_summary": True,
        "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    session["messages"] = system_msgs + [summary_msg] + suffix
    _deferred.after_compaction(cast("dict[str, Any]", session))
    _write_journal_record(session, {"type": "reset_messages", "reason": "compaction",
                                    "messages": list(session["messages"])})

    compacted_turns = len(prefix) - len(system_msgs)
    compacted_chars = sum(
        len(m.get("content") or "") for m in prefix if m.get("role") != "system"
    )
    summary_chars = len(summary)
    ratio = compacted_chars / summary_chars if summary_chars else 0.0

    _emit(session, "compaction",
          summary=summary,
          compacted_turns=compacted_turns,
          fmt=(f"{DIM}{MAG}[compaction] {compacted_turns} turns summarized "
               f"({len(summary)} chars){RESET}  "
               f"{CYAN}{BOLD}ratio {ratio:.1f}x{RESET}"))
    _log(session, {"type": "compaction",
                   "compacted_turns": compacted_turns,
                   "summary_length": len(summary),
                   "compaction_ratio": round(ratio, 2),
                   "summary": summary,
                   "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
    _save_messages_snapshot(session)
    # ── PostCompact hooks (advisory + additionalContext) ────────────────
    _fire_hooks(session, "PostCompact", matcher_values=[trigger_kind],
                trigger=trigger_kind)
    return True


_CONTEXT_LIMIT_RE = re.compile(
    r"context.?length|context.?window|token.?limit|maximum.?context|"
    r"too.?many.?tokens|prompt.?is.?too.?long|exceeds?.?(the)?.?model|"
    r"request.?too.?large|input.?too.?long|reduce.?the.?length|"
    # A prompt size above its ceiling, as the Anthropic and GitHub Copilot
    # launchers quote it: ``prompt is too long: 210000 tokens > 200000
    # maximum``, ``prompt token count of 300008 exceeds the limit of 128000``.
    # Anchored on the prompt so an output cap (``max_tokens > 128000``) or a
    # per-request limit (tools, images) does not match.
    r"prompt\s+tokens?\s*>\s*\d+"
    r"|prompt\s+token\s+count\s+of\s+\d+\s+exceeds\s+the\s+limit\s+of\s+\d+",
    re.IGNORECASE,
)


_CONTENT_FILTER_RE = re.compile(
    r"content_filter|content filter|blocked by label|jailbreak|"
    r"responsible.?ai|content.?management.?policy",
    re.IGNORECASE,
)
# The provider's own label for what tripped the filter, e.g.
# ``Response content blocked by label 'Jailbreak'.``
_CONTENT_FILTER_LABEL_RE = re.compile(
    r"blocked by label ['\"]([^'\"]+)['\"]", re.IGNORECASE)


def _content_filter_label(exc: BaseException) -> str | None:
    """Return the provider's content-filter label, or ``None`` if not a block.

    Azure AI Foundry answers a filtered completion with HTTP 400 whose body is
    a *successful-looking* chat.completion carrying
    ``finish_reason: "content_filter"`` and
    ``content_filter_results.error.message: "Response content blocked by
    label 'Jailbreak'."``.  The generic ``API error: {exc}`` path dumps that
    whole JSON blob at the operator with no hint of what to do; this detector
    lets the turn end with a plain, actionable message instead.
    """
    text = str(exc)
    if not _CONTENT_FILTER_RE.search(text):
        return None
    match = _CONTENT_FILTER_LABEL_RE.search(text)
    return match.group(1) if match else ""


def _is_context_window_error(exc: BaseException) -> bool:
    """Return True when *exc* is a provider rejection for an over-limit prompt.

    Detects, in order: our own :class:`ContextWindowExceededError`, then any
    exception carrying a 400/413 status whose message mentions a context /
    token limit (covers the OpenAI SDK's ``BadRequestError`` and simple
    ``RuntimeError("... [HTTP 400] ...")`` wrappers raised by subprocess
    clients).  Rate limits (429) never match.
    """
    if isinstance(exc, ContextWindowExceededError):
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        # urllib.error.HTTPError exposes .status / .code, not .status_code.
        status = getattr(exc, "status", None) or getattr(exc, "code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    text = str(exc)
    if status is None:
        # Subprocess/simple clients embed the status in the message, e.g.
        # ``RuntimeError("... [HTTP 400] ...")``, the OpenAI SDK's
        # ``"Error code: 413 - ..."`` or a launcher's ``"API error 400: ..."`` /
        # ``"HTTP Error 400 Bad Request: ..."`` — recover it from the text.
        m = re.search(r"\bHTTP\s*(?:Error\s*)?(\d{3})\b"
                      r"|\bError\s+code:\s*(\d{3})\b"
                      r"|\bAPI\s+error\s+(\d{3})\b",
                      text, re.IGNORECASE)
        if m:
            status = int(m.group(1) or m.group(2) or m.group(3))
    if status not in (400, 413):
        return False
    if _CONTEXT_LIMIT_RE.search(text):
        return True
    # The plain-urllib transport (openai_compat.OpenAI) raises
    # ``HTTPError("400 Client Error: Bad Request for url: ...")`` whose
    # message carries no body.  Read the provider's error body from the
    # exception itself and match against that too.
    try:
        body = exc.read()  # type: ignore[attr-defined]
        if isinstance(body, bytes):
            body = body.decode("utf-8", "replace")
        if body and _CONTEXT_LIMIT_RE.search(str(body)):
            return True
    except Exception:
        pass
    return False


# Backward-compatible alias for the pre-public name.
_compact_session = compact_session


def _maybe_compact(
    client: openai.OpenAI | SubprocessOpenAI,
    model: str,
    session: Session,
    usage: object,
) -> None:
    """Trigger compaction if the session's prompt tokens exceed the threshold.

    Compaction only fires once per growth cycle.  After a compaction we
    record the pre-compaction prompt count in
    ``compaction_last_prompt_tokens``.  The next compaction is refused
    until the count has grown by at least 25 % of the trigger threshold
    above that recorded value.  This prevents the "compaction storm"
    where every subsequent turn re-triggers because the threshold is
    still exceeded or only slightly exceeded.
    """
    if not session.get("compaction_enabled", True):
        return
    prompt_tok = getattr(usage, "prompt_tokens", 0) or 0
    trigger = session.get("compaction_trigger_tokens", DEFAULT_COMPACTION_TRIGGER_TOKENS)
    last = session.get("compaction_last_prompt_tokens", 0)
    hysteresis = trigger // 4
    if prompt_tok >= trigger and prompt_tok > last + hysteresis:
        _compact_session(client, model, session)
        session["compaction_last_prompt_tokens"] = prompt_tok


def _apply_compaction_policy(
    client: openai.OpenAI | SubprocessOpenAI,
    model: str,
    session: Session,
    usage: object,
    phase: str,
) -> None:
    """Run the session's compaction policy at *phase*.

    *phase* is ``"mid_turn"`` (after each completion inside the tool loop) or
    ``"turn_end"`` (after a successful final answer).  Policies:

    * ``"threshold"`` (default) — token-threshold compaction with hysteresis
      mid-turn (the historical behaviour); nothing extra at turn end.
    * ``"every_turn"`` — unconditional compaction at turn end, with the
      threshold check kept mid-turn as an overflow backstop.
    * ``"never"`` — no automatic compaction.
    * a callable ``policy(session, usage, phase) -> bool`` — compaction runs
      whenever it returns true.  The callable bypasses ``compaction_enabled``.
    """
    policy = session.get("compaction_policy", "threshold")
    if callable(policy):
        if policy(session, usage, phase):
            compact_session(client, model, session)
        return
    if policy == "never":
        return
    if phase == "mid_turn":
        _maybe_compact(client, model, session, usage)
    elif policy == "every_turn":
        compact_session(client, model, session)


def _handle_tool_call(
    name: str,
    args: dict[str, Any],
    session: Session,
    *,
    call_id: str | None = None,
) -> str:
    """Dispatch one tool call, log it, print it, return the result string.

    ``call_id`` identifies the call in the durable journal; when omitted a
    fresh id is generated (used by inline mode, which has no API tool ids).
    """
    tool_dispatch   = session["tool_dispatch"]
    non_interactive = session["non_interactive"]
    call_id = call_id or new_call_id()

    entry = tool_dispatch.get(name) or {}
    is_ask = _pf_name(entry) in _ASK_USER_FNS

    # ── PreToolUse hooks ───────────────────────────────────────────────
    # Fired *before* the journal write-ahead so a rewritten updatedInput is
    # what gets journaled in tool_start — durable replay then shows the
    # args that actually ran, with no extra journal machinery.  A deny
    # (exit 2 / permissionDecision deny) writes tool_end with
    # outcome=hook_deny and returns the reason as the tool result.
    pre = _fire_hooks(session, "PreToolUse",
                      matcher_values=[canonical_tool_name(name), name],
                      **_hook_tool_payload_fields(session, name, args, call_id))
    _ask_hook_confirm = None
    if pre.permission_decision == "deny" or pre.block:
        reason = (pre.reason or pre.permission_decision_reason
                  or "tool call blocked by PreToolUse hook")
        result = f"ERROR: tool call denied by hook: {reason}"
        journal = session.get("_journal")
        if journal is not None:
            _write_journal_record(session, {"type": "tool_start", "call_id": call_id,
                                            "name": name, "args": args})
            _write_journal_record(session, {"type": "tool_end", "call_id": call_id,
                                            "name": name, "result": result,
                                            "outcome": "hook_deny"})
        _emit(session, "tool_call", name=name, args=args, call_id=call_id,
              ts=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              fmt=fmt_call(name, args))
        _emit(session, "tool_result", name=name, result=result, streamed=False,
              call_id=call_id, files=None, diff_summary=None, fmt=fmt_result(result))
        _log(session, {"type": "tool_result", "name": name,
                       "python_function": getattr(entry.get("python_function"),
                                                  "__name__",
                                                  entry.get("python_function")),
                       "result": result, "hook": "PreToolUse:deny",
                       "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
        return result
    if pre.updated_input is not None:
        # Claude/Codex updatedInput replaces the whole input object.  Alias
        # translation maps Claude argument names onto agentknit's native
        # ones (file_path→path, old_string→old_str, …).
        try:
            args = translate_updated_input(pre.updated_input)
        except Exception as exc:  # non-blocking: proceed with original args
            _emit(session, "hook_warning", text=str(exc),
                  fmt=f"{YEL}⚠ hook updatedInput rejected: {exc}{RESET}")
        else:
            _log(session, {"type": "tool_call_rewritten", "name": name,
                           "args": args,
                           "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
    if pre.permission_decision == "ask" and not non_interactive:
        # Map "ask" onto agentknit's interactive surface: confirm with the
        # user before dispatch (the ask_user machinery pauses the input
        # collector when one is running).
        _ask_hook_confirm = pre.permission_decision_reason or (
            f"hook asks for confirmation before {name}")

    journal = session.get("_journal")
    if journal is not None:
        # Write-ahead: persisted before the tool runs, so a crash between
        # here and tool_end marks the side effects as unknown on recovery.
        _write_journal_record(session, {"type": "tool_start", "call_id": call_id,
                                        "name": name, "args": args})

    pf_name = getattr(entry.get("python_function"), "__name__",
                      entry.get("python_function"))
    call_ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    _log(session, {"type": "tool_call", "name": name,
                   "python_function": pf_name, "args": args,
                   "ts": call_ts})
    _emit(session, "tool_call", name=name, args=args, call_id=call_id, ts=call_ts,
          fmt=fmt_call(name, args, call_ts))

    _tool_module._tool_context.session_id = session.get("session_id")
    _tool_module._tool_context.model = session.get("model")
    _tool_module._tool_context.tool_dispatch = tool_dispatch
    _tool_module._tool_context.tool_ttl_seconds = session.get("tool_ttl_seconds")

    # Time awareness: measure the dispatch itself — the number the model
    # sees is a real clock reading of this tool on this machine.
    tool_started_at = time.time()

    if is_ask and non_interactive:
        result = "ERROR: user interaction is disabled (--non-interactive)"
        log_data: dict[str, Any] = {"result": result}
        streamed = False
    else:
        if _ask_hook_confirm is not None:
            # PreToolUse "ask": confirm with the user before dispatch.
            collector = _tool_module._input_collector
            if collector is not None:
                collector.pause()
            try:
                answer = input(f"{YEL}? {_ask_hook_confirm}{RESET} "
                               f"[y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = ""
                print()
            finally:
                if collector is not None:
                    collector.resume()
            if answer not in ("y", "yes"):
                result = ("ERROR: tool call denied by user "
                          "(PreToolUse hook asked)")
                log_data = {"result": result}
                streamed = False
                journal = session.get("_journal")
                if journal is not None:
                    _write_journal_record(session, {"type": "tool_end",
                                                    "call_id": call_id,
                                                    "name": name,
                                                    "result": result,
                                                    "outcome": "hook_ask_deny"})
                _emit(session, "tool_result", name=name, result=result,
                      streamed=False, call_id=call_id, files=None, diff_summary=None,
                      fmt=fmt_result(result))
                _log(session, {"type": "tool_result", "name": name,
                               "python_function": getattr(
                                   entry.get("python_function"), "__name__",
                                   entry.get("python_function")),
                               "result": result, "hook": "PreToolUse:ask-deny",
                               "ts": datetime.datetime.now().astimezone().isoformat(
                                   timespec="seconds")})
                return result
        try:
            executor = session.get("tool_executor")
            if executor is None:
                result, log_data = dispatch(name, args, tool_dispatch)
            else:
                result, log_data = executor.execute(
                    name, args, entry, session={"session_id": session.get("session_id", "")})
            streamed = bool(log_data.pop("streamed", False))
        except FatalToolDispatchError as e:
            # Unknown tool name: the model's mistake, not a crash. Feed the
            # error back as the tool result so the model can retry with a
            # tool that actually exists; the loop must continue.
            # Dispatch-only legacy aliases are hidden from the list: the model
            # was never offered them, so recommending one back would be noise.
            # A pre-rename spec whose *only* shell tool is the retired name
            # (canonical absent) keeps it listed.
            callable_names = [
                t for t in tool_dispatch
                if not (t in _LEGACY_TOOL_ALIASES
                        and _LEGACY_TOOL_ALIASES[t] in tool_dispatch)
            ]
            available = ", ".join(sorted(repr(t) for t in callable_names)) or "(none)"
            result = (f"{e}. Available tools: {available}. "
                      f"Call one of the available tools instead.")
            log_data = {"result": result}
            streamed = False
        except Exception as exc:
            # The caller may choose how to surface the exception, but the
            # durable stream must record the observable failure first.
            # Include the exception type and innermost frames so the model
            # (and the human) can locate tool bugs from the result alone.
            tb = traceback.extract_tb(sys.exc_info()[2])
            inner = ", ".join(f"{os.path.basename(f.filename)}:{f.lineno} in {f.name}"
                              for f in tb[-3:])
            failure = (f"ERROR: tool {name!r} raised {type(exc).__name__}: {exc} "
                       f"({inner})")
            if journal is not None:
                _write_journal_record(session, {"type": "tool_end", "call_id": call_id,
                                                "name": name, "result": failure,
                                                "outcome": "error"})
            _emit(session, "tool_result", name=name, result=failure, streamed=False,
                  call_id=call_id, files=None, diff_summary=None, fmt=fmt_result(failure))
            _log(session, {"type": "tool_error", "name": name,
                           "python_function": pf_name, "result": failure,
                           "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            raise

    tool_ended_at = time.time()
    tool_duration_ms = int(round((tool_ended_at - tool_started_at) * 1000))
    session["time_awareness_last_tool_ms"] = tool_duration_ms
    cast("dict[str, Any]", session)["_time_awareness_pending_tool_span"] = (
        tool_started_at, tool_ended_at)

    # Change awareness: record the post-tool state of every file this call
    # touched (or read) so a later external modification shows up as a diff
    # against what the session last observed — the session's own writes are
    # thereby never misreported as external changes.
    if session.get("change_awareness_enabled"):
        _watch_files(session, log_data.get("files"))
        path_arg = args.get("path")
        if isinstance(path_arg, str):
            _watch_files(session, [path_arg])

    fmt = fmt_result(result, streamed=streamed)
    if name == "read_file":
        path = args.get("path")
        if isinstance(path, str):
            command = _tool_module.get_async_command_for_output_path(path)
            if command:
                fmt = fmt_read_result_with_command(command, result, streamed=streamed)

    # ── PostToolUse hooks ──────────────────────────────────────────────
    # Cannot undo the tool; decision:block / exit 2 replaces the result the
    # model sees with the reason, updatedToolOutput replaces the text.
    post = _fire_hooks(session, "PostToolUse",
                       matcher_values=[canonical_tool_name(name), name],
                       **_hook_tool_payload_fields(session, name, args, call_id),
                       tool_response=result)
    if post.updated_tool_output is not None:
        result = post.updated_tool_output
        streamed = False
        fmt = fmt_result(result, streamed=False)
    if post.block:
        reason = post.reason or "tool output rejected by PostToolUse hook"
        result = f"ERROR: PostToolUse hook rejected this tool result: {reason}"
        streamed = False
        fmt = fmt_result(result, streamed=False)

    if journal is not None:
        # Persisted only after the side effects have happened: a tool_end
        # without a later assistant message tells recovery the result is
        # known and must be re-used, not re-computed.
        _write_journal_record(session, {"type": "tool_end", "call_id": call_id,
                                        "name": name, "result": result})

    # Pass file-change metadata from log_data to the event payload
    # so consumers (e.g. Telegram controller) can show "Changed path +5 -2".
    _emit(session, "tool_result",
          name=name, result=result, streamed=streamed, call_id=call_id,
          files=log_data.get("files"),
          diff_summary=log_data.get("diff_summary"),
          started_at=_iso_stamp(tool_started_at),
          ended_at=_iso_stamp(tool_ended_at),
          duration_ms=tool_duration_ms,
          fmt=fmt)
    _log(session, {"type": "tool_result", "name": name,
                   "python_function": pf_name,
                   "result": result, **log_data,
                   "started_at": _iso_stamp(tool_started_at),
                   "ended_at": _iso_stamp(tool_ended_at),
                   "duration_ms": tool_duration_ms,
                   "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
    return result


def execute_tool_call(session: Session, name: str, args: dict[str, Any], *,
                      call_id: str | None = None) -> str:
    """Run one tool call through the session's full tool runtime.

    Unlike :func:`dispatch`, which only calls the tool function, this is the
    path :func:`run_turn` uses: PreToolUse/PostToolUse hooks, the durable
    journal, ``tool_call``/``tool_result`` events, the session's
    ``tool_executor`` (sandbox) and time awareness.  Returns the model-facing
    result text (``"ERROR: ..."`` on failure).  For hosts that run their own
    agent loop on an agentknit :class:`Session`.
    """
    return _handle_tool_call(name, args, session, call_id=call_id)


class CancelToken:
    """Cooperative cancellation handle for :func:`run_turn`.

    Call :meth:`cancel` from any thread (e.g. a TUI "stop" button) to request
    that the current turn abort. Any subprocess the current tool call has in
    flight is aborted immediately (SIGTERM, escalating to SIGKILL) rather than
    being left to run to completion; the turn itself raises
    ``KeyboardInterrupt`` at its next iteration boundary, which the REPL and
    TUI loops both already handle.

    Example::

        token = CancelToken()
        threading.Thread(target=lambda: run_turn(client, model, session,
                                                 task, cancel=token)).start()
        # … later, from the TUI:
        token.cancel()
    """

    def __init__(self) -> None:
        self._cancelled = False

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True
        _terminate_active_proc()


class _InputCollector:
    """Collect stdin lines typed while run_turn() is executing.

    Call start() before a turn and stop() after. drain() returns any lines that
    arrived while the agent was busy; they are processed as follow-on turns.
    """

    def __init__(self) -> None:
        self._q: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
            self._thread = None

    def pause(self) -> None:
        """Temporarily stop the reader thread so input() can be called directly."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
            self._thread = None

    def resume(self) -> None:
        """Restart the reader thread after a pause()."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def has_pending(self) -> bool:
        """True when a line typed during the turn is waiting to be run.

        Long-blocking tools (``nohup_wait``) poll this to cut their wait short
        so the user's message is not stuck behind them.
        """
        return not self._q.empty()

    def drain(self) -> list[str]:
        items: list[str] = []
        while True:
            try:
                items.append(self._q.get_nowait())
            except queue.Empty:
                break
        return items

    def _reader(self) -> None:
        # Show a dim prompt after 0.5 s of idle stdin (5 × 0.1 s poll ticks),
        # giving the agent's initial output time to appear first.
        # No leading \n: agent output already ends with \n so the cursor is at
        # col 0; adding another \n would produce a blank line.
        _IDLE_TICKS = 5
        _idle = 0
        _shown = False
        while not self._stop.is_set():
            if not select.select([sys.stdin], [], [], 0.1)[0]:
                _idle += 1
                if not _shown and _idle >= _IDLE_TICKS:
                    sys.stdout.write(f"{DIM}> {RESET}")
                    sys.stdout.flush()
                    _shown = True
                continue
            line = sys.stdin.readline()
            if not line:  # EOF
                break
            text = line.rstrip("\n")
            _idle = 0
            _shown = False
            if text.strip():
                self._q.put(text)
                # \r ensures we land at col 0 (cursor may be after the dim ">").
                # No trailing "> " — the idle mechanism will re-show it after 0.5 s.
                sys.stdout.write(f"\r{DIM}[queued — will run after current turn]{RESET}\n")
                sys.stdout.flush()


SENDER_KINDS = ("human", "supervisor", "launcher", "peer", "hook")


def _merge_sender(msg: dict[str, Any], new: "dict[str, str] | list[dict[str, str]] | None") -> None:
    """Two user messages merged into one keep every sender, in order.

    ``sender`` stays a dict when one party wrote the message, and becomes a
    list when several did (a human prompt after a supervisor's that was never
    answered).  An unmarked message counts as the human's.
    """
    def as_list(s: Any) -> list[dict[str, str]]:
        return list(s) if isinstance(s, list) else [s or {"kind": "human"}]
    if "sender" not in msg and not new:
        return
    merged = as_list(msg.get("sender"))
    for s in as_list(new):
        if s != merged[-1]:
            merged.append(s)
    msg["sender"] = merged[0] if len(merged) == 1 else merged


def sender_header(sender: "dict[str, str] | None") -> str:
    """The line the model reads above a message that is not the operator's own words.

    ``sender`` is ``{"kind": one of SENDER_KINDS, "name": str}``; the human (or
    no sender) gets no header, so an operator's prompt reaches the model as typed.
    """
    if not sender or sender.get("kind", "human") == "human":
        return ""
    kind, name = sender["kind"], sender.get("name") or "unnamed"
    if kind not in SENDER_KINDS:
        raise ValueError(f"unknown sender kind {kind!r}; one of {SENDER_KINDS}")
    return {"supervisor": f"[supervisor {name}, answering in the operator's place; not typed by the operator]",
            "launcher": f"[launcher {name}; not typed by the operator]",
            "peer": f"[agent session {name}; not typed by the operator]",
            "hook": f"[{name}, automated; not typed by the operator]"}[kind]


def run_turn(client: openai.OpenAI | SubprocessOpenAI, model: str, session: Session, task: str | None,
             *, cancel: CancelToken | None = None,
             timeout: float | None = None,
             tool_executor: "ToolExecutor | None" = None,
             sender: "dict[str, str] | None" = None) -> SessionResult:
    """Run one agent turn and return a :class:`SessionResult`.

    The result reflects the session state at the end of the turn.
    ``final_reply`` is ``None`` if the turn was interrupted before a final answer.
    Pass ``task=None`` to retry the current conversation state without
    appending a synthetic user message (used by the REPL's ``/c`` command).

    Pass a :class:`CancelToken` to allow cooperative cancellation from another
    thread (e.g. a TUI stop button).

    ``timeout`` requests cooperative cancellation after the given number of
    seconds.  It does not interrupt an in-flight LLM request or tool call; a
    :class:`TimeoutError` is raised when execution next reaches a cancellation
    boundary.

    ``sender`` says who wrote ``task`` (``{"kind": "supervisor", "name": "kimi-k3"}``);
    ``None`` is the human operator.  It is kept on the message, the journal's
    ``turn_start`` and the UserPromptSubmit payload, and a non-human sender's
    task reaches the model under :func:`sender_header`.
    """
    if timeout is not None and timeout < 0:
        raise ValueError("timeout must be non-negative or None")
    sender_header(sender)  # validate before the turn starts

    active_cancel = cancel or CancelToken()
    timeout_expired: threading.Event | None = None
    timer: threading.Timer | None = None
    if timeout is not None:
        timeout_expired = threading.Event()

        def _expire() -> None:
            timeout_expired.set()
            active_cancel.cancel()

        timer = threading.Timer(timeout, _expire)

    global _in_turn
    _in_turn = True
    session["_busy"] = True
    # Interrupt hooks need the live session; SIGINT may arrive mid-turn.
    _sigint_handler.session = session  # type: ignore[attr-defined]
    try:
        if tool_executor is not None:
            session["tool_executor"] = tool_executor
        if timer is not None:
            timer.start()
        return _run_turn(client, model, session, task, cancel=active_cancel,
                         timeout_expired=timeout_expired, sender=sender)
    finally:
        if timer is not None:
            timer.cancel()
        _in_turn = False
        session["_busy"] = False
        _sigint_handler.session = None  # type: ignore[attr-defined]


def poll_control_message(session: Session) -> ControlMessage | None:
    """Pop one pending message from *session*'s control-socket inbox, FIFO.

    Returns ``None`` when the control socket is disabled
    (``control_socket=False`` at :func:`init_session`) or the inbox is
    empty.  A message a ``cancel`` request removed while it waited is
    skipped, and its outcome is recorded as cancelled.

    The returned :class:`ControlMessage` carries the message's ``id`` (for
    ``result`` requests), its ``message`` and its ``sender``.  A caller
    drives the model with it exactly as if it had been typed, passing the
    ``sender`` on to :func:`run_turn`, and reports the outcome with
    :func:`report_control_result` (see the REPL loop in :func:`run_repl`,
    the reference consumer).
    """
    inbox = session.get("_control_inbox")
    if inbox is None:
        return None
    server = session.get("_control_server")
    while True:
        try:
            entry: Any = inbox.get_nowait()
        except queue.Empty:
            return None
        if isinstance(entry, str):  # a message queued before ids existed
            entry = {"id": None, "message": entry, "sender": None}
        if server is not None and server.is_cancelled(entry["id"]):
            server.set_result(entry["id"], "cancelled")
            continue
        return ControlMessage(id=entry["id"], message=entry["message"],
                              sender=entry.get("sender"))


def poll_control_inbox(session: Session) -> str | None:
    """Pop one pending message from *session*'s control-socket inbox, FIFO.

    Returns ``None`` when the control socket is disabled
    (``control_socket=False`` at :func:`init_session`) or the inbox is
    empty.  A caller drives the model with it exactly as if it were typed
    (see the REPL loop in :func:`run_repl`, the reference consumer).

    The message's id and sender are dropped: a driver loop that can pass a
    sender to :func:`run_turn` or report an outcome should read
    :func:`poll_control_message` instead.
    """
    message = poll_control_message(session)
    return None if message is None else message.message


def report_control_result(session: Session, message_id: int | None, state: str,
                          error: str | None = None) -> None:
    """Record the outcome of control message *message_id* for ``result`` requests.

    *state* is ``running`` when the turn that runs the message starts, then
    ``done`` when it ends without error or ``failed`` with *error* set.  Does
    nothing when the socket is disabled or *message_id* is ``None``.
    """
    server = session.get("_control_server")
    if server is not None and message_id is not None:
        server.set_result(message_id, state, error)


SIDE_QUERY_PREAMBLE = (
    "[Side question from the user while your turn is still running. Answer "
    "it briefly from the conversation so far; you cannot call tools here. "
    "Your running work continues untouched afterwards, and this exchange "
    "is not kept in your context.]"
)

# Result stand-in for a tool call still executing when a side query snapshots
# the transcript (providers reject an unanswered tool call).
SIDE_QUERY_PENDING_TOOL = "[still running: this tool call has not returned yet]"


def _side_query_messages(messages: list[dict[str, Any]], question: str,
                         structured: bool,
                         preamble: str | None = SIDE_QUERY_PREAMBLE) -> list[dict[str, Any]]:
    """API-valid copy of *messages* mid-turn, ending with *question*.

    Tool calls of the trailing assistant message that have no result yet are
    in flight: they get :data:`SIDE_QUERY_PENDING_TOOL`, not the "result lost"
    placeholder of :func:`_repair_tool_call_pairing` (which handles any other
    unanswered id).
    """
    msgs = [dict(m) for m in messages]
    answered = {str(m.get("tool_call_id")) for m in msgs if m.get("role") == "tool"}
    last_assistant = next((m for m in reversed(msgs) if m.get("role") == "assistant"),
                          None)
    for tc in (last_assistant or {}).get("tool_calls") or []:
        cid = str(tc.get("id") or "")
        if cid and cid not in answered:
            msgs.append({"role": "tool", "tool_call_id": cid,
                         "content": SIDE_QUERY_PENDING_TOOL})
    msgs = _repair_tool_call_pairing(msgs)
    content = f"{preamble}\n\n{question}" if preamble else question
    if msgs and msgs[-1].get("role") == "user" and not structured:
        # Keep the user/assistant alternation (inline tool results are user
        # messages in non-structured mode).
        msgs[-1] = {**msgs[-1], "content": f"{msgs[-1]['content']}\n\n{content}"}
    else:
        msgs.append({"role": "user", "content": content})
    return msgs


def side_query(client: openai.OpenAI | SubprocessOpenAI, model: str, session: Session,
               question: str, *, max_tokens: int | None = None,
               preamble: str | None = SIDE_QUERY_PREAMBLE,
               count_usage: bool = False) -> str:
    """Answer *question* from the session's context without touching the session.

    Safe to call from another thread while :func:`run_turn` is running (e.g.
    blocked in a long tool call): the transcript is snapshotted, in-flight tool
    calls are answered with :data:`SIDE_QUERY_PENDING_TOOL`, and one LLM call
    runs with tools declared but ``tool_choice="none"`` — same prefix as the
    turn's requests, so the prompt cache still hits.  Nothing is appended to
    the messages or the journal; the exchange is only recorded in the session
    log.  Returns the answer text; API errors raise.

    ``max_tokens`` caps this answer (default: the session's
    ``max_output_tokens``).  ``preamble`` is prepended to *question*; pass
    ``None`` to send the question alone (e.g. from a ``step_reducer``, where
    the "side question" framing does not apply).  ``count_usage=True`` adds
    the call to ``session["usage_totals"]`` and emits a ``usage`` event with
    ``purpose="side_query"``; by default the call is not accounted.
    """
    structured = session["structured"]
    msgs = wire_messages(_side_query_messages(list(session["messages"]), question,
                                              structured, preamble))
    # Endpoint-declared fields win, as in _complete: Kimi K3 rejects any
    # temperature but 1.
    request_params = session.get("request_params") or {}
    kwargs: dict[str, Any] = dict(model=model, messages=msgs,
                                  temperature=request_params.get("temperature", 0))
    if "exclude-user" not in session.get("options", []):
        kwargs["user"] = session["cache_key"]
    if structured:
        kwargs["tools"] = session["tools"]
        kwargs["tool_choice"] = "none"
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    elif session.get("max_output_tokens"):
        kwargs["max_tokens"] = session["max_output_tokens"]
    extra: dict[str, Any] = {k: v for k, v in request_params.items() if k != "temperature"}
    if "exclude-prompt_cache_key" not in session.get("options", []):
        extra["prompt_cache_key"] = session["cache_key"]
    if "openrouter.ai" in (getattr(getattr(client, "base_url", None), "host", None) or ""):
        # Same routing as _complete: an unpinned provider would miss the cache.
        extra["usage"] = {"include": True}
        if session.get("provider"):
            extra["provider"] = session["provider"]
    if extra:
        kwargs["extra_body"] = extra
    resp = client.chat.completions.create(**kwargs)
    answer = (getattr(resp.choices[0].message, "content", None) or "").strip()
    usage = getattr(resp, "usage", None)
    record: dict[str, Any] = {"type": "side_query", "question": question, "answer": answer}
    if usage is not None:
        record["usage"] = {k: getattr(usage, k, 0) or 0 for k in
                           ("prompt_tokens", "completion_tokens", "total_tokens",
                            "cached_tokens", "cache_creation_tokens", "reasoning_tokens")}
    _log(session, record)
    if count_usage and usage is not None:
        _count_extra_usage(session, usage, "side_query", "side query")
    return answer


def _count_extra_usage(session: Session, usage: object, purpose: str, label: str) -> None:
    """Account an LLM call made beside the turn's own requests, and show it."""
    u = {k: getattr(usage, k, 0) or 0 for k in
         ("prompt_tokens", "completion_tokens", "total_tokens",
          "cached_tokens", "cache_creation_tokens", "reasoning_tokens")}
    totals = session["usage_totals"]
    totals["prompt"] += u["prompt_tokens"]
    totals["completion"] += u["completion_tokens"]
    totals["total"] += u["total_tokens"]
    totals["cached"] += u["cached_tokens"]
    totals["cache_write"] += u["cache_creation_tokens"]
    totals["reasoning"] = totals.get("reasoning", 0) + u["reasoning_tokens"]
    _emit(session, "usage", purpose=purpose,
          prompt=u["prompt_tokens"], completion=u["completion_tokens"],
          total=u["total_tokens"], cached=u["cached_tokens"],
          cache_write=u["cache_creation_tokens"], reasoning=u["reasoning_tokens"],
          fmt=f"{DIM}{MAG}[tokens · {label}] "
              f"{fmt_usage(usage, prompt_tokens_known=session.get('reports_prompt_tokens', True))}{RESET}")


def _observe_loop(
    session: Session,
    history: list[str],
    fingerprint: str,
    tool_names: list[str],
    append: "Callable[[dict[str, Any]], None]",
) -> str | None:
    """Record one executed step and detect a repeated action/observation cycle.

    *append* is the turn's message appender (history + journal), so the
    diagnostic lands in the transcript exactly like any other message.
    """
    history.append(fingerprint)
    limit = session.get("loop_detection_window", 8)
    repeats = session.get("loop_detection_max_repeats", 3)
    del history[:-limit]
    for period in range(1, len(history) // repeats + 1):
        block = history[-period:]
        if history[-period * repeats:] == block * repeats:
            names = ", ".join(dict.fromkeys(tool_names))
            message = (f"Loop detected: {repeats} consecutive repetitions of the same "
                       f"{period}-step tool-call cycle ({names}), with identical arguments "
                       "and observations. Stopped automatically before another model request. "
                       "Change strategy, inspect a different source of information, or ask "
                       "for guidance; do not retry the same calls.")
            _emit(session, "loop_detected", repetitions=repeats, period=period,
                  tool_names=tool_names, diagnostic=message,
                  fmt=f"\n{YEL}{BOLD}⛔ {message}{RESET}\n")
            append({"role": "assistant", "content": message})
            _log(session, {"type": "loop_detected", "repetitions": repeats,
                           "period": period, "tool_names": tool_names})
            return message
    return None


def _run_turn(client: openai.OpenAI | SubprocessOpenAI, model: str, session: Session, task: str | None,
              cancel: CancelToken | None = None,
              timeout_expired: threading.Event | None = None,
              sender: "dict[str, str] | None" = None) -> SessionResult:
    messages   = session["messages"]
    who = dict(sender) if sender else None  # recorded when given; a header only for non-humans
    structured = session["structured"]
    journal    = session.get("_journal")
    loop_history: list[str] = []
    loop_restarts = 0

    # A turn that died between the model's tool_calls and their results
    # (Ctrl-C, crash, a tool thread killed) leaves an assistant message whose
    # calls were never answered.  Every provider rejects that transcript
    # ("No tool output found for function call …"), so the live session would
    # be poisoned for good — each later turn failing the same way.  Repair it
    # here, in-process, exactly as resume does when loading from disk.
    repaired = _repair_tool_call_pairing(messages)
    if repaired != messages:
        _log(session, {"type": "repair_tool_call_pairing",
                       "delta": len(repaired) - len(messages),
                       "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
        messages[:] = repaired

    # Per-turn hook state: fresh prompt_id, reset the Stop-continuation guard.
    hook_state = session.setdefault("_hook_state", {})
    hook_state["turn_id"] = uuid.uuid4().hex
    hook_state["stop_hook_active"] = False

    # ── UserPromptSubmit hooks ─────────────────────────────────────────
    # Fires before the task message is appended; block rejects the prompt
    # (nothing is sent to the model) and the reason becomes final_reply.
    if task is not None:
        ups = _fire_hooks(session, "UserPromptSubmit", prompt=task, sender=who or {"kind": "human"})
        if ups.block or ups.stop:
            reason = (ups.stop_reason or ups.reason
                      or "prompt blocked by UserPromptSubmit hook")
            notice = f"Prompt rejected by hook: {reason}"
            _log(session, {"type": "user_prompt_blocked", "reason": reason,
                           "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            _emit(session, "hook_warning", text=notice,
                  fmt=f"{YEL}{notice}{RESET}")
            return _session_result_with_reply(session, notice)

    if journal is not None:
        _write_journal_record(session, {"type": "turn_start", "task": task, **({"sender": who} if who else {})})

    def _append_message(msg: dict[str, Any]) -> None:
        """Append a message to the history and durably journal it."""
        if journal is not None:
            _write_journal_record(session, {"type": "message", "msg": msg})
        messages.append(msg)

    now_ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    # Time awareness: the submitted prompt carries the turn's timing line.
    # Suffixed onto the user message rather than sent as its own message —
    # same reasoning as the token countdown: no extra messages, valid role
    # alternation, and the cached prefix stays untouched.  The log keeps the
    # human's text verbatim.
    submitted = task
    if task is not None:
        preamble = _time_awareness_preamble(session)
        # Change awareness rides in the same turn-opening preamble: the
        # ground may have moved between turns, and the note must reach the
        # model before it starts reasoning about files.
        ground = _ground_moved_preamble(session)
        if ground:
            preamble = f"{preamble}\n{ground}" if preamble else ground
        # Hook context queued since the last tool result (UserPromptSubmit's
        # additionalContext, a resumed session's SessionStart) rides on this
        # prompt, as in Claude Code; it would otherwise wait for a tool result
        # that a reply without tool calls never produces.
        hook_ctx = [c for c in [_drain_pending_hook_context(session),
                                *(hook_state.pop("pending_context", None) or [])] if c]
        if hook_ctx:
            joined = "\n".join(hook_ctx)
            preamble = f"{preamble}\n\n{joined}" if preamble else joined
        if preamble:
            submitted = f"{task}\n\n{preamble}" if task else preamble
        header = sender_header(who)
        if header:
            submitted = f"{header}\n{submitted}"
    if task is None:
        # The prior user message was already journaled before the failed
        # request.  Send that exact transcript again rather than turning a
        # retry into a misleading "go" or "proceed" message.
        pass
    elif messages and messages[-1].get("role") == "user":
        # Merge consecutive user messages to keep the API-valid
        # user/assistant alternation.
        old = messages[-1]["content"]
        messages[-1]["content"] = f"{old}\n\n{submitted}" if old else submitted
        messages[-1]["ts"] = now_ts
        _merge_sender(messages[-1], who)
        if journal is not None:
            # A merge replaces prior history; replay it as a replacement,
            # rather than inventing a second submitted user message.
            _write_journal_record(session, {"type": "reset_messages", "reason": "user_merge",
                                            "messages": list(messages)})
    else:
        _append_message({"role": "user", "content": submitted, "ts": now_ts, **({"sender": who} if who else {})})
    if task is not None:
        _log(session, {"type": "user", "content": task, "ts": now_ts, **({"sender": who} if who else {})})

    total_tokens = 0
    max_tokens   = DEFAULT_MAX_TOKENS
    # Consecutive context-window rejections this turn.  Each rejection
    # triggers a compaction+retry; a second consecutive rejection means the
    # kept suffix alone no longer fits (pathological single tool result),
    # so we stop rather than loop forever.
    context_overflow_retries = 0
    # Pending model-facing token-awareness injection (countdown + optional
    # checkpoint reminder), suffixed onto the next tool-result message.
    pending_ta: str | None = None
    # True from the moment a checkpoint reminder is handed to the model until
    # the notes it asks for are answered (by a tool call or a text reply).
    # ``pending_ta`` cannot carry this: every completion overwrites it with
    # the fresh countdown, which carries no reminder.
    checkpoint_open = False

    def _with_pending_ta(text: str) -> str:
        nonlocal pending_ta, checkpoint_open
        # Time awareness: stamp the tool result with the measured span of
        # the call that produced it (nothing to stamp when no tool ran, e.g.
        # the malformed-arguments path).
        timing = _tool_timing_footer(session)
        if timing:
            text = f"{text}\n\n{timing}"
        if pending_ta:
            text = f"{text}\n\n{pending_ta}"
            if "<context_window_reminder>" in pending_ta:
                checkpoint_open = True
            pending_ta = None
        # Hook additionalContext rides the same suffix path (Claude-API
        # semantics: no extra messages, cache-friendly).  Async hooks'
        # informational output is drained at this safe point too.
        async_ctx = _drain_pending_hook_context(session)
        if async_ctx:
            text = f"{text}\n\n{async_ctx}"
        state = session.get("_hook_state") or {}
        queued = state.pop("pending_context", None) or []
        if queued:
            text = f"{text}\n\n" + "\n".join(queued)
        return text

    def _reduce_step(step_start: int) -> str | None:
        """Run the session's step reducer on ``messages[step_start:]``.

        The step (assistant tool-call message + its results) is replaced in
        place by what the reducer returns.  Returns the final reply when the
        reducer ends the turn, else ``None``.
        """
        reducer = session.get("step_reducer")
        if reducer is None:
            return None
        live = messages  # the list _append_message writes to
        step = [dict(m) for m in live[step_start:]]
        out = reducer(session, step, client=client, model=model)
        if out is None:
            return None
        if isinstance(out, StepReduction):
            kept, final = list(out.messages), out.final_reply
        else:
            kept, final = list(out), None
        ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        kept = [m if "ts" in m else {**m, "ts": ts} for m in kept]
        live[step_start:] = kept
        if journal is not None:
            _write_journal_record(session, {"type": "reset_messages",
                                            "reason": "step_reducer",
                                            "messages": list(live)})
        raw_chars = sum(len(json.dumps(m, default=str)) for m in step)
        kept_chars = sum(len(json.dumps(m, default=str)) for m in kept)
        _log(session, {"type": "step_reduced", "raw_messages": len(step),
                       "kept_messages": len(kept), "raw_chars": raw_chars,
                       "kept_chars": kept_chars, "final": final is not None, "ts": ts})
        _emit(session, "step_reduced", raw_messages=len(step), kept_messages=len(kept),
              raw_chars=raw_chars, kept_chars=kept_chars, final_reply=final,
              fmt=f"{DIM}{MAG}[step reduced] {len(step)} msgs/{raw_chars:,} chars → "
                  f"{len(kept)} msgs/{kept_chars:,} chars{RESET}")
        return final

    def _check_cancelled() -> None:
        if cancel is None or not cancel.cancelled:
            return
        if timeout_expired is not None and timeout_expired.is_set():
            raise TimeoutError("run_turn timed out")
        raise KeyboardInterrupt()

    def _restart_from_handoff(diagnostic: str) -> bool:
        """Leave a detected loop: handoff prompt, clear history, same turn.

        Returns ``False``, with the history untouched, when the turn must end
        on *diagnostic* instead: feature off, restarts used up, or no handoff
        prompt obtained.
        """
        nonlocal messages, total_tokens, pending_ta, checkpoint_open, loop_restarts
        if not session.get("loop_handoff_enabled", True):
            return False

        def _give_up(reason: str) -> bool:
            _log(session, {"type": "loop_handoff_failed", "reason": reason})
            _emit(session, "loop_handoff_failed", reason=reason,
                  fmt=f"{YEL}[loop handoff] not restarted: {reason}{RESET}")
            return False

        limit = session.get("loop_handoff_max_restarts", 2)
        if loop_restarts >= limit:
            return _give_up(f"already restarted {loop_restarts} times this turn")
        _check_cancelled()
        _emit(session, "loop_handoff_started", restart=loop_restarts + 1, max_restarts=limit,
              fmt=f"{DIM}{MAG}[loop handoff] asking for a handoff prompt, then restarting "
                  f"in a clear context ({loop_restarts + 1}/{limit}){RESET}")
        kwargs: dict[str, Any] = dict(
            model=model, temperature=0,
            messages=_side_query_messages(
                messages, _LOOP_HANDOFF_PROMPT.format(diagnostic=diagnostic),
                structured, None))
        if structured:
            # Same tools as the turn's requests, so the prompt cache still hits.
            kwargs["tools"] = session["tools"]
            kwargs["tool_choice"] = "none"
        try:
            resp = _complete(client, session, **kwargs)
        except Exception as exc:
            return _give_up(f"the handoff request failed: {exc}")
        _check_cancelled()
        usage = getattr(resp, "usage", None)
        if usage:
            _count_extra_usage(session, usage, "loop_handoff", "loop handoff")
            total_tokens += (max(0, (getattr(usage, "prompt_tokens", 0) or 0)
                                 - (getattr(usage, "cached_tokens", 0) or 0))
                             + (getattr(usage, "completion_tokens", 0) or 0))
        handoff = (getattr(resp.choices[0].message, "content", None) or "").strip()
        if not handoff:
            return _give_up("the model wrote no handoff prompt")

        # The request is repeated verbatim: a model that was looping may have
        # paraphrased it badly.
        header = sender_header(who)
        request = (f"Original request, verbatim:\n{header + chr(10) if header else ''}{task}\n\n"
                   if task else "")
        cleared = sum(1 for m in messages if m.get("role") != "system")
        ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        session["messages"] = [m for m in messages if m.get("role") == "system"] + [{
            "role": "user", "loop_handoff": True, "ts": ts,
            "content": _LOOP_HANDOFF_MESSAGE.format(request=request, handoff=handoff)}]
        _deferred.after_compaction(cast("dict[str, Any]", session))
        messages = session["messages"]
        if journal is not None:
            _write_journal_record(session, {"type": "reset_messages", "reason": "loop_handoff",
                                            "messages": list(messages)})
        # Readings and counters of the cleared context.
        session["compaction_last_prompt_tokens"] = 0
        pending_ta = None
        checkpoint_open = False
        loop_history.clear()
        loop_restarts += 1
        _log(session, {"type": "loop_handoff", "restart": loop_restarts,
                       "cleared_messages": cleared, "handoff": handoff, "ts": ts})
        shown = "" if session.get("_content_was_streamed") else f"\n{handoff}"
        _emit(session, "loop_handoff", handoff=handoff, restart=loop_restarts,
              max_restarts=limit, cleared_messages=cleared,
              fmt=f"{DIM}{MAG}[loop handoff] context cleared ({cleared} messages); "
                  f"continuing from the handoff prompt{RESET}{shown}")
        _save_messages_snapshot(session)
        return True

    try:
        while True:
            _check_cancelled()
            kwargs: dict[str, Any] = dict(model=model, messages=messages, temperature=0)
            if structured:
                # Read per request: compaction can replace the list mid-turn
                # (glm un-defers the tools whose references it summarized).
                kwargs["tools"] = session["tools"]
                kwargs["tool_choice"] = "auto"
            request_started_at = time.monotonic()
            try:
                resp  = _complete(client, session, **kwargs)
            except RateLimitError as exc:
                err = str(exc)
                _emit_and_log_error(session, exc, err,
                                    f"\n{RED}Rate limited: {err}{RESET}",
                                    client=client, request_started_at=request_started_at,
                                    error_kind="rate_limit")
                return _session_result(session, f"Rate limited: {err}")
            except Exception as exc:
                if _is_context_window_error(exc):
                    # The request never reached the model — the prompt exceeds
                    # the provider's token limit (e.g. the compaction trigger
                    # was misconfigured above the true context window, or a
                    # tool result jumped the size between measurements).
                    # Retry is only possible after shrinking the history.
                    err = f"Context window exceeded: {exc}"
                    _emit_and_log_error(session, exc, err,
                                        f"\n{YEL}{err}{RESET}",
                                        client=client,
                                        request_started_at=request_started_at,
                                        error_kind="context_window_exceeded")
                    context_overflow_retries += 1
                    compacted = compact_session(client, model, session)
                    session["compaction_last_prompt_tokens"] = 0
                    messages = session["messages"]
                    if compacted and context_overflow_retries < 3:
                        _emit(session, "context_overflow_retry",
                              retries=context_overflow_retries,
                              fmt=f"{DIM}{MAG}[context overflow] compacted; "
                                  f"retrying the request{RESET}")
                        continue
                    _emit(session, "context_overflow_abort",
                          retries=context_overflow_retries,
                          fmt=f"\n{RED}Context window still exceeded after "
                              f"compaction; aborting turn.{RESET}")
                    return _session_result(
                        session, "Context window still exceeded after compaction")
                label = _content_filter_label(exc)
                if label is not None:
                    # The provider's safety filter refused the *response*
                    # (Azure AI Foundry reports this as HTTP 400 with
                    # finish_reason "content_filter"). Retrying the identical
                    # payload cannot help, and the raw JSON blob is useless to
                    # the operator: say what happened and what to do.
                    named = f" (label {label!r})" if label else ""
                    if session.get("non_interactive"):
                        # No slash command can be typed in one-shot mode.
                        drop = "start a new session (run without --session)"
                    else:
                        drop = "run /clear to drop the flagged history"
                    err = (f"Content filter blocked the model's response{named}. "
                           f"The provider refused to return this completion; "
                           f"rephrase the request, or {drop}.")
                    _emit_and_log_error(session, exc, err,
                                        f"\n{YEL}{err}{RESET}",
                                        client=client,
                                        request_started_at=request_started_at,
                                        error_kind="content_filter")
                    return _session_result(session, err)
                if isinstance(exc, CompletionTimeoutError):
                    # One completion outlived its command_timeout cap (or a
                    # retry was dropped because its delay no longer fit the
                    # budget). Retrying the identical payload automatically
                    # would only start another full-length wait, so the
                    # operator decides; the text says how.
                    err = _completion_timeout_text(exc, session)
                    _emit_and_log_error(session, exc, err,
                                        f"\n{YEL}{err}{RESET}",
                                        client=client,
                                        request_started_at=request_started_at,
                                        error_kind="completion_timeout")
                    return _session_result(session, err)
                err = f"API error: {exc}"
                _emit_and_log_error(session, exc, err, f"\n{RED}Error: {err}{RESET}",
                                    client=client, request_started_at=request_started_at)
                return _session_result(session, err)
            _check_cancelled()
            msg   = resp.choices[0].message
            context_overflow_retries = 0

            # Accumulate token usage from the response and surface it to the user.
            usage = getattr(resp, "usage", None)
            if usage:
                session["llm_call_count"] = session.get("llm_call_count", 0) + 1
                pending_ta = _token_awareness_injection(session, usage)
                _enforce_cache_proof(session, usage)
                prompt_tok     = getattr(usage, "prompt_tokens", 0) or 0
                completion_tok = getattr(usage, "completion_tokens", 0) or 0
                cached_tok     = getattr(usage, "cached_tokens", 0) or 0
                cache_creat    = getattr(usage, "cache_creation_tokens", 0) or 0
                reasoning_tok  = getattr(usage, "reasoning_tokens", 0) or 0
                # Only count effective (non-cached) tokens toward the budget —
                # cached tokens were served from a prefix cache and weren't
                # actually generated/processed, so they shouldn't deplete the
                # budget as aggressively as new tokens.
                effective = max(0, prompt_tok - cached_tok) + completion_tok
                total_tokens += effective
                totals = session["usage_totals"]
                totals["prompt"]      += prompt_tok
                totals["completion"]  += completion_tok
                totals["total"]       += getattr(usage, "total_tokens", 0) or 0
                totals["cached"]      += cached_tok
                totals["cache_write"] += cache_creat
                # reasoning_tokens is a subset of completion_tokens; it is
                # accumulated for display only and never added to the total.
                totals["reasoning"] = totals.get("reasoning", 0) + reasoning_tok
                trigger = session.get("compaction_trigger_tokens", DEFAULT_COMPACTION_TRIGGER_TOKENS)
                _emit(session, "usage",
                      prompt=getattr(usage, "prompt_tokens", 0) or 0,
                      completion=getattr(usage, "completion_tokens", 0) or 0,
                      total=getattr(usage, "total_tokens", 0) or 0,
                      cached=getattr(usage, "cached_tokens", 0) or 0,
                      cache_write=getattr(usage, "cache_creation_tokens", 0) or 0,
                      reasoning=reasoning_tok,
                      cache_ttl=_cache_ttl_seconds(session),
                      **({"cache_expires_in": warmth["expires_in"]}
                         if (warmth := _cache_warmth(session)) is not None else {}),
                      fmt=f"{DIM}{MAG}[tokens] "
                          f"{fmt_usage(usage, compaction_trigger=trigger, prompt_tokens_known=session.get('reports_prompt_tokens', True))}{RESET}")
                _log(session, {"type": "usage",
                               # Which backend actually answered. For a tier
                               # run through best-effort-completions the
                               # session label names the tier
                               # ("best-effort-medium"), so without this stamp
                               # per-model quality stats are impossible: the
                               # tier walks its backends and only the response
                               # payload knows which one served.
                               **(_backend_stamp(client) or {}),
                               "prompt_tokens":      getattr(usage, "prompt_tokens", 0) or 0,
                               "completion_tokens":  getattr(usage, "completion_tokens", 0) or 0,
                               "total_tokens":       getattr(usage, "total_tokens", 0) or 0,
                               "cached_tokens":      getattr(usage, "cached_tokens", 0) or 0,
                               "cache_creation_tokens": getattr(usage, "cache_creation_tokens", 0) or 0,
                               "reasoning_tokens":   reasoning_tok,
                               **({"token_budget_remaining":
                                   max(0, (session.get("token_awareness_budget_tokens", 0) or 0)
                                       - (getattr(usage, "prompt_tokens", 0) or 0))}
                                  if session.get("token_awareness_enabled") else {}),
                               "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            elif session.get("strict_cache_proof", True) and session.get("llm_call_count", 0) >= 1:
                age = _last_message_age_seconds(session)
                if age is not None and age > _cache_ttl_seconds(session):
                    # Cold resume: cache has expired; a missing usage block on
                    # the first post-resume call is not a hard violation.
                    notice = (
                        f"{DIM}Prefix cache expired (last message {int(age or 0)}s old); "
                        f"usage metadata unavailable this turn.{RESET}"
                    )
                    _emit(session, "cache_cold", age=int(age or 0),
                          ttl=int(_cache_ttl_seconds(session)), fmt=notice)
                    session["_cache_cold_warned"] = True
                else:
                    # Tokens for this call are already paid; aborting would
                    # only waste them.  Continue with a temporary warning.
                    session["_cache_status"] = "missing"
                    notice = (
                        f"{YEL}⚠ No usage metadata from the server after the first call; "
                        f"continuing without strict cache proof. Warning clears on the "
                        f"next observed cache hit.{RESET}"
                    )
                    _emit(session, "cache_proof_missing", fmt=notice)
            _apply_compaction_policy(client, model, session, usage, phase="mid_turn")
            # Compaction installs a new list: keep appending (and sending) to it.
            messages = session["messages"]

            if total_tokens > max_tokens:
                totals = session["usage_totals"]
                raw_total = totals["total"]
                cached_total = totals["cached"]
                raw_info = f" ({raw_total:,} raw API total, {cached_total:,} cached)" if cached_total else ""
                _emit(session, "token_limit", used=total_tokens, limit=max_tokens,
                      raw_total=raw_total, cached_total=cached_total,
                      fmt=f"\n[stopped after exceeding {max_tokens:,} effective tokens "
                          f"(used {total_tokens:,} effective{raw_info})]")
                token_limit_error = (f"Stopped after exceeding {max_tokens:,} effective "
                                     f"tokens (used {total_tokens:,} effective)")
                if not session["non_interactive"]:
                    try:
                        ans = input(f"Double the token budget to {max_tokens * 2:,}? [y/N] ").strip().lower()
                    except EOFError:
                        print()
                        ans = "n"
                    if ans in ("y", "yes"):
                        max_tokens *= 2
                        print(f"{DIM}Token budget doubled to {max_tokens:,}{RESET}", file=sys.stderr)
                        continue
                return _session_result(session, token_limit_error)

            # Set when a step reducer ends the turn with a final reply.
            forced_final: str | None = None

            # ── structured tool_calls ────────────────────────────────────────────
            if structured and msg.tool_calls:
                step_start = len(messages)
                now_ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
                _unique_tool_call_ids(messages, msg.tool_calls)
                _append_message({
                    "role": "assistant",
                    "tool_calls": [
                        (_tool_call_history_item(tc)) for tc in msg.tool_calls
                    ],
                    "ts": now_ts,
                })
                # Messages a deferred-tool reveal adds after this step's tool
                # results (kimi: a system message carrying the tools).
                step_extra: list[dict[str, Any]] = []
                loop_calls: dict[str, dict[str, Any]] = {}

                def _search_tools_message(tc: Any, args: dict[str, Any]) -> dict[str, Any]:
                    """Answer the framework's search_tools call (deferred tool loading)."""
                    call_ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
                    _emit(session, "tool_call", name=tc.function.name, args=args,
                          call_id=tc.id, ts=call_ts, fmt=fmt_call(tc.function.name, args, call_ts))
                    content, extra, text = _deferred.handle_search(cast("dict[str, Any]", session), args)
                    step_extra.extend(extra)
                    _emit(session, "tool_result", name=tc.function.name, result=text,
                          streamed=False, call_id=tc.id, fmt=fmt_result(text))
                    _log(session, {"type": "tool_result", "name": tc.function.name,
                                   "args": args, "result": text, "ts": call_ts})
                    loop_calls[tc.id] = {"name": tc.function.name, "arguments": args,
                                         "result": text}
                    if isinstance(content, str):
                        content = _with_pending_ta(content)
                    # A glm reference list must stay pure (the server drops
                    # any text block), so pending awareness text waits for the
                    # next string tool result.
                    return {"role": "tool", "tool_call_id": tc.id, "content": content,
                            "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}

                def _run_one(tc: Any) -> dict[str, Any]:
                    """Parse args and dispatch one tool call; return its message.

                    Under ``parallel_tool_dispatch`` this runs in a worker
                    thread, so Pre/PostToolUse hooks and the tool itself may
                    fire off the main thread; the returned message is always
                    appended by the main thread, in ``tool_calls`` order.
                    """
                    if tc.type == "custom":
                        # Custom tool call: the raw text input is dispatched
                        # as a single `input` kwarg — no JSON decoding.
                        args = {"input": tc.custom_input
                                if tc.custom_input is not None
                                else tc.function.arguments}
                    else:
                        try:
                            args = json.loads(tc.function.arguments)
                            if not isinstance(args, dict):
                                raise ValueError("arguments must be a JSON object")
                        except (json.JSONDecodeError, ValueError) as parse_exc:
                            # Feed the malformed call back to the model so it
                            # can emit corrected JSON on the next iteration
                            # instead of silently dispatching with {} args.
                            bad = tc.function.arguments or ""
                            result = (f"ERROR: malformed tool call arguments for "
                                      f"{tc.function.name!r}: {parse_exc}. "
                                      f"Received: {bad[:200]!r}. "
                                      f"Re-emit the tool call with valid JSON "
                                      f"object arguments.")
                            _write_journal_record(session, {
                                "type": "tool_start", "call_id": tc.id,
                                "name": tc.function.name, "args": {}})
                            _write_journal_record(session, {
                                "type": "tool_end", "call_id": tc.id,
                                "name": tc.function.name, "result": result,
                                "outcome": "error"})
                            _emit(session, "tool_result", name=tc.function.name,
                                  result=result, streamed=False, call_id=tc.id,
                                  fmt=fmt_result(result))
                            _log(session, {"type": "tool_error",
                                           "name": tc.function.name,
                                           "result": result,
                                           "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                            loop_calls[tc.id] = {"name": tc.function.name,
                                                 "arguments": {}, "result": result}
                            return {"role": "tool", "tool_call_id": tc.id,
                                    "content": _with_pending_ta(result),
                                    "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
                    if (tc.function.name == _deferred.SEARCH_TOOL_NAME
                            and _deferred.active(cast("dict[str, Any]", session))):
                        return _search_tools_message(tc, args)
                    result = _handle_tool_call(tc.function.name, args, session,
                                               call_id=tc.id)
                    loop_calls[tc.id] = {"name": tc.function.name, "arguments": args,
                                         "result": result}
                    return {"role": "tool", "tool_call_id": tc.id,
                            "content": _with_pending_ta(result),
                            "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}

                # Opt-in concurrent dispatch: only several calls in one
                # assistant message are worth an executor.  The default (flag
                # off, or a single call) keeps the sequential loop below
                # byte-for-byte.
                if session.get("parallel_tool_dispatch") and len(msg.tool_calls) > 1:
                    max_workers = min(len(msg.tool_calls),
                                      session.get("parallel_tool_dispatch_max_workers", 8))
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        futures = [pool.submit(_run_one, tc) for tc in msg.tool_calls]
                        tool_messages: list[dict[str, Any]] = []
                        for tc, future in zip(msg.tool_calls, futures):
                            try:
                                tool_messages.append(future.result())
                            except Exception as exc:
                                # _handle_tool_call reports unknown tools and
                                # hook denials as normal results but re-raises
                                # other tool exceptions; surface those as this
                                # call's error result rather than killing the
                                # whole turn from a worker thread.
                                failure = (f"ERROR: tool {tc.function.name!r} raised "
                                           f"{type(exc).__name__}: {exc}")
                                tool_messages.append({
                                    "role": "tool", "tool_call_id": tc.id,
                                    "content": _with_pending_ta(failure),
                                    "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                    # Append in tool_calls order so history/replay stay
                    # deterministic whatever order the calls completed in.
                    for message in tool_messages:
                        _append_message(message)
                    # Cooperative timeout: worker threads are never killed
                    # mid-call; the turn raises here, at its next safe
                    # boundary, once every dispatched call has returned.
                    _check_cancelled()
                else:
                    for tc in msg.tool_calls:
                        _check_cancelled()
                        _append_message(_run_one(tc))
                # Reveal messages go after *all* the step's tool results: a
                # message between a tool_call and its result breaks pairing.
                for extra_msg in step_extra:
                    _append_message({**extra_msg,
                                     "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                if session.get("loop_detection_enabled", True):
                    loop_step = [loop_calls.get(str(tc.id),
                                                {"name": tc.function.name, "arguments": {},
                                                 "result": "ERROR: tool execution failed"})
                                 for tc in msg.tool_calls]
                    fingerprint = json.dumps(loop_step, sort_keys=True,
                                             ensure_ascii=False, separators=(",", ":"))
                    diagnostic = _observe_loop(session, loop_history, fingerprint,
                                               [str(call["name"]) for call in loop_step],
                                               _append_message)
                    if diagnostic is not None:
                        if _restart_from_handoff(diagnostic):
                            continue
                        return _session_result(session, diagnostic)
                forced_final = _reduce_step(step_start)
                if forced_final is None:
                    continue

            text = (msg.content or "") if forced_final is None else forced_final

            # ── checkpoint notes ─────────────────────────────────────────────────
            # The checkpoint reminder rides on a tool result and asks for
            # progress notes "in your next reply, then keep working".  A
            # text-only reply that arrives while that reminder is unanswered
            # is those notes, not a final answer: ending the turn here emitted
            # them as the final answer and stopped the task.  Keep the notes
            # in the history and ask once for the work to continue.  Once
            # per reminder: a model that answers with text again ends the
            # turn, so this cannot loop.
            if (forced_final is None and checkpoint_open
                    and not msg.tool_calls and text.strip()):
                checkpoint_open = False
                _append_message({"role": "assistant", "content": text,
                                 "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                _log(session, {"type": "assistant", "content": text,
                               "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                _emit(session, "checkpoint_notes", text=text.strip(),
                      fmt=f"\n{DIM}{MAG}[checkpoint] progress notes recorded; continuing{RESET}")
                _append_message({
                    "role": "user", "content": _CHECKPOINT_CONTINUE,
                    "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                continue

            # ── inline JSON tool calls ───────────────────────────────────────────
            if not structured and forced_final is None:
                step_start = len(messages)
                now_ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
                _append_message({"role": "assistant", "content": text, "ts": now_ts})
                calls = extract_inline_calls(text)
                if calls:
                    results = []
                    raw_results = []
                    for name, args in calls:
                        result = _handle_tool_call(name, args, session)
                        raw_results.append(result)
                        results.append(f"[{name}] {_with_pending_ta(result)}")
                    _append_message({"role": "user",
                                     "content": "Tool results:\n" + "\n\n".join(results),
                                     "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                    if session.get("loop_detection_enabled", True):
                        # Fingerprint the raw observation, not the decorated
                        # message: the timing footer and pending awareness text
                        # differ on every call and would mask a real loop.
                        loop_step = [{"name": name, "arguments": args, "result": raw}
                                     for (name, args), raw in zip(calls, raw_results)]
                        fingerprint = json.dumps(loop_step, sort_keys=True,
                                                 ensure_ascii=False, separators=(",", ":"))
                        diagnostic = _observe_loop(session, loop_history, fingerprint,
                                                   [name for name, _args in calls],
                                                   _append_message)
                        if diagnostic is not None:
                            if _restart_from_handoff(diagnostic):
                                continue
                            return _session_result(session, diagnostic)
                    forced_final = _reduce_step(step_start)
                    if forced_final is None:
                        continue
                    text = forced_final

            # ── final answer ─────────────────────────────────────────────────────
            # In structured mode the assistant message wasn't appended above;
            # a reducer-forced reply was never appended in either mode.
            if structured or forced_final is not None:
                _append_message({"role": "assistant", "content": text,
                                 "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            _log(session, {"type": "assistant", "content": text,
                       "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            already_streamed = session.get("_content_was_streamed", False)
            # Time awareness: anchor "wall since your previous message" on
            # the moment this reply left, so the next turn measures how long
            # the human actually took.
            session["time_awareness_last_reply_at"] = time.time()
            _emit(session, "final_answer", text=text.strip(),
                  fmt="" if already_streamed else f"\n{GREEN}{BOLD}» {RESET}{text.strip()}\n")
            t = session["usage_totals"]
            _emit(session, "session_usage", **t,
                  fmt=(f"{DIM}{MAG}[session tokens] "
                       f"{fmt_session_totals(t, prompt_tokens_known=session.get('reports_prompt_tokens', True))}"
                       f"{RESET}\n"))
            # ── Stop hooks ─────────────────────────────────────────────
            # decision:block / exit 2 refuses to stop: the reason becomes a
            # new user message and the loop continues.  stop_hook_active
            # guards against infinite continuation (a second block while
            # already true is ignored), exactly Claude/Codex's guard.
            state = session.setdefault("_hook_state", {})
            if not state.get("stop_hook_active"):
                stop = _fire_hooks(
                    session, "Stop",
                    stop_hook_active=False,
                    last_assistant_message=text)
                if stop.block and stop.reason:
                    state["stop_hook_active"] = True
                    _append_message({
                        "role": "user", "content": stop.reason,
                        "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
                    continue
            else:
                # Guarded continuation: report the active flag but ignore a
                # second block, exactly Claude/Codex's loop guard.
                _fire_hooks(session, "Stop", stop_hook_active=True,
                            last_assistant_message=text)
            # Build the result before turn-end compaction so final_reply
            # survives even when the policy summarizes the whole history away.
            session_result = _session_result(session)
            _apply_compaction_policy(client, model, session, usage, phase="turn_end")
            return session_result
    except CacheProofError as exc:
        err = str(exc)
        _emit_and_log_error(session, exc, err, f"\n{RED}Error: {err}{RESET}",
                            client=client)
        return _session_result(session, err)
    finally:
        # Durable: every exit path (final answer, error, interrupt) closes the
        # turn in the journal so replay knows where the turn ended.
        if journal is not None:
            _write_journal_record(session, {"type": "turn_end"})


# ── pricing check ─────────────────────────────────────────────────────────────

def _fetch_openrouter_price(model: str) -> tuple[float | None, float | None]:
    """Return (input_per_million, output_per_million) from OpenRouter API, or (None, None)."""
    try:
        url = "https://openrouter.ai/api/v1/models"
        req = urllib.request.Request(url, headers={"User-Agent": "agent-probe/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        for m in data.get("data", []):
            if m["id"] == model:
                p = m.get("pricing", {})
                inp = float(p.get("prompt", 0)) * 1_000_000
                out = float(p.get("completion", 0)) * 1_000_000
                return inp, out
    except Exception:
        pass
    return None, None


def _azure_price_cache_path() -> Path:
    """Return the filesystem path for the Azure pricing cache file."""
    cache_dir = LOG_BASE / "azure_pricing_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "prices.json"


def _load_azure_price_cache() -> "dict[str, Any]" | None:
    """Load cached Azure pricing data if it is less than 7 days old."""
    path = _azure_price_cache_path()
    if not path.exists():
        return None
    try:
        with path.open() as f:
            cache = cast(dict[str, Any], json.load(f))
        cached_at = cache.get("cached_at")
        if cached_at is None:
            return None
        # Naive stamps from an older cache read as local time.
        age = (datetime.datetime.now().astimezone()
               - _parse_iso_local(cached_at))
        if age.days >= 7:
            return None
        return cache
    except Exception:
        return None


def _save_azure_price_cache(items: list[dict[str, Any]]) -> None:
    """Save Azure pricing data to the cache file with a timestamp."""
    cache = {
        "cached_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "items": items,
    }
    path = _azure_price_cache_path()
    with path.open("w") as f:
        json.dump(cache, f, indent=2)


def _fetch_azure_price(model: str) -> tuple[float | None, float | None]:
    """Return (input_per_million, output_per_million) from Azure Retail Prices API.

    Pricing data is cached on disk for up to 7 days to avoid repeated
    slow API calls on every startup.
    """
    try:
        import urllib.parse

        # Try loading from cache first
        cached = _load_azure_price_cache()
        if cached is not None:
            items = cached["items"]
        else:
            url = (
                "https://prices.azure.com/api/retail/prices"
                "?api-version=2023-01-01-preview"
                "&" + urllib.parse.urlencode({"$filter": "serviceName eq 'Foundry Models' and priceType eq 'Consumption'"})
            )
            items = []
            while url:
                req = urllib.request.Request(url, headers={"User-Agent": "agent-probe/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode())
                items.extend(data.get("Items", []))
                url = data.get("NextPageLink")
            _save_azure_price_cache(items)

        norm_model = re.sub(r"[^a-z0-9]", "", model.lower())

        # Collect all matching entries, tagged by zone type
        # (is_input, price_per_mtok, is_cache)
        global_entries: list[tuple[bool, float, bool]] = []
        dz_entries: list[tuple[bool, float, bool]] = []

        for item in items:
            meter_name = item.get("meterName", "")
            meter_lower = meter_name.lower()

            m = re.match(
                r"^(.+?)[\s-]+"
                r"(inp|outp|input|output|inpt|outpt|in|out)\b"
                r"(?:[\s-]+.*)?\s+tokens$",
                meter_lower,
            )
            if not m:
                continue

            model_key_raw = m.group(1).strip()
            norm_key = re.sub(r"[^a-z0-9]", "", model_key_raw)

            if norm_model not in norm_key and norm_key not in norm_model:
                continue

            is_global = "glbl" in meter_lower or "global" in meter_lower
            is_dz = "dz" in meter_lower
            is_cache = "cache" in meter_lower

            price = float(item["retailPrice"])
            unit = item.get("unitOfMeasure", "1M")
            price_per_mtok = price * 1000 if "1K" in unit else price

            direction = m.group(2).lower()
            is_input = direction.startswith(("inp", "input", "in"))

            entry: "tuple[bool, float, bool]" = (is_input, price_per_mtok, is_cache)
            if is_global:
                global_entries.append(entry)
            elif is_dz:
                dz_entries.append(entry)

        # Prefer global prices; fall back to DZ if no globals exist
        entries = global_entries if global_entries else dz_entries

        # Prefer non-cache prices; only use cache prices as fallback
        regular_inp = [p for inp, p, cache in entries if inp and not cache]
        cache_inp = [p for inp, p, cache in entries if inp and cache]
        inp_price = min(regular_inp, default=min(cache_inp, default=None))

        regular_out = [p for inp, p, cache in entries if not inp and not cache]
        cache_out = [p for inp, p, cache in entries if not inp and cache]
        out_price = min(regular_out, default=min(cache_out, default=None))

        return inp_price, out_price
    except Exception:
        pass
    return None, None


def check_and_display_pricing(schema: "dict[str, Any]") -> None:
    """Fetch current pricing, display it, and exit if it exceeds spec limits."""
    model    = schema.get("model", "")
    endpoint = schema.get("endpoint", "")
    max_inp  = schema.get("max_input_token_price_per_million")
    max_out  = schema.get("max_output_token_price_per_million")

    is_openrouter = "openrouter" in endpoint
    is_azure = "azure.com" in endpoint or "services.ai.azure.com" in endpoint
    is_local = _parse_run_uri(endpoint) or _parse_run_uri(model)

    if is_local:
        label = "local/subprocess"
        print(f"{MAG}{BOLD}[pricing]{RESET}{MAG}  {model}  |  endpoint: {label}  |  no price check{RESET}")
        return

    if is_azure:
        cur_inp, cur_out = _fetch_azure_price(model)
        source = "Azure"
    elif is_openrouter:
        cur_inp, cur_out = _fetch_openrouter_price(model)
        source = "OpenRouter"
    else:
        print(f"{MAG}{BOLD}[pricing]{RESET}{MAG}  {model}  |  endpoint: {endpoint}  |  no price check{RESET}")
        return

    if cur_inp is None and cur_out is None:
        print(f"{YEL}{BOLD}[pricing]{RESET}{YEL}  {model}  |  could not fetch price from {source}{RESET}")
        return

    inp_ok = max_inp is None or (cur_inp is not None and cur_inp <= max_inp)
    out_ok = max_out is None or (cur_out is not None and cur_out <= max_out)

    color = GREEN if (inp_ok and out_ok) else RED

    inp_str = f"${cur_inp:.4f}/M" if cur_inp is not None else "N/A"
    out_str = f"${cur_out:.4f}/M" if cur_out is not None else "N/A"
    print(f"{color}{BOLD}[pricing]{RESET}{color}  {model}  |  input: {inp_str}  |  output: {out_str}{RESET}")

    if not inp_ok:
        raise PricingLimitExceededError(
            f"Input price {inp_str} exceeds limit ${max_inp}/M for {model}",
            model=model, direction="input",
            current_price=cur_inp or 0.0, limit=max_inp or 0.0,
        )
    if not out_ok:
        raise PricingLimitExceededError(
            f"Output price {out_str} exceeds limit ${max_out}/M for {model}",
            model=model, direction="output",
            current_price=cur_out or 0.0, limit=max_out or 0.0,
        )


# ── public library API ────────────────────────────────────────────────────────

def validate_schema(schema: "dict[str, Any]") -> None:
    """Raise a typed exception if *schema* cannot be used to run an agent.

    Raises:
        AgentSpecDisabledError: if ``schema["disabled"]`` is true.
        AgentSpecInvalidError:  if ``schema["inferred_tool_schema"]`` is absent.
    """
    schema = _normalize_schema(schema)
    if schema.get("disabled"):
        comment = schema.get("comment", "This agent spec is disabled.")
        raise AgentSpecDisabledError(comment, comment=comment)
    if not schema.get("inferred_tool_schema"):
        model = schema.get("model", "unknown")
        raise AgentSpecInvalidError(
            f"No tool schema for {model!r} — probe likely failed.",
            model=model,
        )


@dataclasses.dataclass
class SessionResult:
    """Structured result returned by :func:`run_turn` and :func:`run_task`."""
    session_id:  str
    final_reply: str | None
    usage:       dict[str, Any]
    messages:    list[dict[str, Any]]
    # Set when the turn ended on an error the engine handled itself (API
    # error, rate limit, content filter, context overflow, token budget,
    # loop, missing cache proof) instead of raising.  None otherwise.
    error:       str | None = None


def _session_result(session: Session, error: str | None = None) -> SessionResult:
    """Build a SessionResult snapshot from the current session state.

    *error* is the text of the error that ended the turn, when it ended on
    one the engine handled itself; the drivers report it as the turn's
    outcome (``failed`` on the control socket) instead of ``done``.
    """
    final_reply: str | None = None
    for msg in reversed(session["messages"]):
        if msg.get("role") == "assistant" and msg.get("content"):
            final_reply = msg["content"]
            break
    return SessionResult(
        session_id  = session["session_id"],
        final_reply = final_reply,
        usage       = dict(session["usage_totals"]),
        messages    = session["messages"],
        error       = error,
    )


def _session_result_with_reply(session: Session, reply: str) -> SessionResult:
    """SessionResult carrying an explicit final reply (hook-blocked prompt)."""
    return SessionResult(
        session_id  = session["session_id"],
        final_reply = reply,
        usage       = dict(session["usage_totals"]),
        messages    = session["messages"],
    )


def _endpoint_is_openrouter(endpoint: str | None) -> bool:
    """True if *endpoint* points at openrouter.ai."""
    try:
        host = urllib.parse.urlparse(endpoint or "").hostname or ""
    except ValueError:
        return False
    return "openrouter.ai" in host


KEYRING_LOOKUP_TIMEOUT_S = 5.0


def _keyring_get_password_with_timeout(
    kr_module: Any, service: str, username: str, timeout: float = KEYRING_LOOKUP_TIMEOUT_S,
) -> str | None:
    """Call ``keyring.get_password`` with a bounded wait.

    A locked or unresponsive SecretService/D-Bus backend (e.g. the login
    keyring wasn't auto-unlocked, or no prompt agent is running to show its
    unlock dialog) makes ``keyring.get_password`` block forever with no
    exception and no visible prompt — and that block ignores Ctrl-C, so the
    whole process becomes killable only with SIGKILL. Running the call on a
    daemon thread and joining with a timeout turns that hang into a fast,
    clear :class:`AuthenticationError` instead; the stuck thread is abandoned
    (daemon=True keeps it from blocking interpreter exit).
    """
    result: dict[str, str | None] = {}
    error: dict[str, Exception] = {}

    def _lookup() -> None:
        try:
            result["value"] = kr_module.get_password(service, username)
        except Exception as exc:  # noqa: BLE001 — surfaced via `error`, not raised here
            error["value"] = exc

    thread = threading.Thread(target=_lookup, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise AuthenticationError(
            f"Keyring lookup for ({service}/{username}) did not respond within "
            f"{timeout:g}s — the SecretService/D-Bus backend is likely locked "
            "or has no unlock-prompt agent running. Unlock your keyring "
            "(e.g. restart gnome-keyring-daemon and log back in) or set the "
            f"key via the {username.upper().replace('-', '_')} environment "
            "variable instead."
        )
    if "value" in error:
        return None
    return result.get("value")


def _get_key_for_schema(schema: "dict[str, Any]") -> str:
    """Return the API key appropriate for this schema.

    Priority:
      1. keyring_service + keyring_username in the spec → keyring lookup,
         then the env var named by the uppercased username
      2. key_env in the spec → read that env variable
      3. Default, by endpoint:
         - OpenRouter endpoints: OPENROUTER_API_KEY through ensure_api_key()
           (balance check + rotation).
         - Any other endpoint: API_KEY, read as a plain key (env →
           password-get) without the OpenRouter management machinery, then
           OPENROUTER_API_KEY, which wrappers exported as a generic channel
           before API_KEY existed and which is kept for them.

    A configured-but-unresolvable source (1 or 2) raises AuthenticationError
    naming that source — an OpenRouter key is never silently substituted.
    """
    ks = schema.get("keyring_service")
    ku = schema.get("keyring_username")
    if ks and ku:
        import_error: Exception | None = None
        val: str | None = None
        try:
            import keyring as _kr
        except Exception as e:  # optional dependency may be missing
            import_error = e
        else:
            val = _keyring_get_password_with_timeout(_kr, ks, ku)
        if val:
            return val
        # Fall back to env var named by keyring_username uppercased
        env_name = ku.upper().replace("-", "_")
        val = os.environ.get(env_name)
        if val:
            return val
        if import_error is not None:
            raise AuthenticationError(
                f"Cannot obtain API key from keyring ({ks}/{ku}): the keyring "
                f"package is unavailable ({import_error}). Install it with "
                f"pip install 'agentknit[keyring]' or set {env_name}."
            )
        raise AuthenticationError(
            f"Cannot obtain API key from keyring ({ks}/{ku}) or "
            f"environment variable {env_name}."
        )

    key_env = schema.get("key_env")
    if key_env:
        val = os.environ.get(key_env)
        if val:
            return val
        raise AuthenticationError(
            f"Cannot obtain API key: environment variable {key_env} is not set."
        )

    endpoint = schema.get("endpoint") or DEFAULT_ENDPOINT
    if schema.get("inference_db"):
        # OpenRouter keeps its balance check + rotation (same key name as
        # the db's openrouter entry); every other entry uses its own sources.
        if _endpoint_is_openrouter(endpoint):
            return get_api_key()
        from . import inference_db
        return inference_db.resolve_key(inference_db.load_entry(str(schema["inference_db"])))

    if _endpoint_is_openrouter(endpoint):
        return get_api_key()

    # Non-OpenRouter endpoint with no configured key source: a plain key
    # (env → password-get), without balance checks or rotation.
    #
    # API_KEY is the generic name and the one to reach for. OPENROUTER_API_KEY
    # is read after it because wrappers have been exporting it as the generic
    # channel since before there was one -- a single provider's name doing
    # duty for every provider. It keeps working; new callers should not learn
    # it.
    from .keys import _get_raw_key
    for env_name in ("API_KEY", "OPENROUTER_API_KEY"):
        val = _get_raw_key(env_name)
        if val:
            return val
    raise AuthenticationError(
        f"No API key source configured for endpoint {endpoint!r}. "
        "Set API_KEY, or 'key_env' or 'keyring_service'+'keyring_username' "
        "in the spec."
    )


def create_client(schema: "dict[str, Any]") -> "openai.OpenAI | SubprocessOpenAI":
    """Create an API client from a loaded agent spec schema.

    Handles subprocess (run://), OpenCode GitHub-Copilot, and standard
    OpenAI-compatible endpoints.  Call :func:`load_specification` first to obtain
    a schema.

    If the schema contains a ``max_rpm`` key, it is passed to the OpenAI
    client constructor to enforce a client-side rate limit (e.g. 40 RPM
    for NVIDIA NIM free-tier endpoints).

    Every request also gets a client-level ``timeout`` (``request_timeout``
    in the schema, default :data:`DEFAULT_REQUEST_TIMEOUT_S`). Without it,
    a request that never gets a response (a stale connection or hung DNS
    lookup after suspend/resume, say) blocks ``client.chat.completions.create``
    forever; ``run_turn``'s cooperative ``timeout=`` cannot preempt that
    single in-flight call, so nothing ever bounds it. The timeout is per
    socket read; ``command_timeout`` bounds the whole completion.
    """
    schema = _normalize_schema(schema)
    if schema.get("inference_db") and schema.get("_inference_db_applied") != schema["inference_db"]:
        from . import inference_db
        schema = inference_db.apply_entry(schema)
    endpoint    = schema.get("endpoint") or DEFAULT_ENDPOINT
    binary_path = _parse_run_uri(endpoint) or _parse_run_uri(schema.get("model", ""))
    auth        = schema.get("auth")
    max_rpm     = schema.get("max_rpm")
    kwargs: dict[str, Any] = {"timeout": schema.get("request_timeout", DEFAULT_REQUEST_TIMEOUT_S)}
    # ``command_timeout`` bounds one completion for both backends: a run://
    # subprocess (below) and an HTTP response's model time (the client
    # ``timeout`` above is only per socket read; a wait the provider asks
    # for is added on top). Same field, same default, so a spec that
    # already caps its subprocess caps its HTTP completions too.
    kwargs["completion_timeout"] = schema.get("command_timeout", openai.DEFAULT_SUBPROCESS_TIMEOUT)
    if max_rpm is not None:
        kwargs["max_rpm"] = max_rpm
    if binary_path is not None:
        # `command` parameterises the backend: ["shim", "--model", "grok-4.6"].
        # Without it the bare path is used, exactly as before.
        command = schema.get("command") or binary_path
        return SubprocessOpenAI(
            command,
            env=schema.get("command_env"),
            timeout=schema.get("command_timeout"),
        )
    if auth == "opencode-github-copilot":
        return openai.OpenAI(api_key=_get_opencode_token(), base_url=endpoint,
                             auth_header="X-API-Key", **kwargs)
    if schema.get("auth_header"):
        kwargs["auth_header"] = schema["auth_header"]
    if schema.get("extra_headers"):
        kwargs["extra_headers"] = schema["extra_headers"]
    return openai.OpenAI(api_key=_get_key_for_schema(schema), base_url=endpoint, **kwargs)


def run_task(
    schema: "dict[str, Any]",
    task: str,
    *,
    non_interactive: bool = False,
    session_id: str | None = None,
    cache_key: str | None = None,
    system_prompt_supplement: str = "",
    max_output_tokens: int | None = None,
    strict_cache_proof: bool = True,
    on_event: "EventCallback | None" = None,
    tool_executor: "ToolExecutor | None" = None,
    compaction_enabled: bool | None = None,
    compaction_trigger_tokens: int | None = None,
    compaction_target_tokens: int | None = None,
    compaction_keep_last_turns: int | None = None,
    compaction_policy: "str | Callable[..., bool] | None" = None,
    compaction_min_chars: int | None = None,
    min_cacheable_tokens: int | None = None,
    cache_ttl_seconds: int | None = None,
    durable: bool | None = None,
    session_dir: str | Path | None = None,
    durable_sink: DurableSink | None = None,
    client: "openai.OpenAI | SubprocessOpenAI | None" = None,
    hooks: "str | Path | dict[str, Any] | list[Any] | None" = None,
    hooks_enabled: bool | None = None,
    step_reducer: "StepReducer | None" = None,
    token_awareness_enabled: bool | None = None,
    time_awareness_enabled: bool | None = None,
    time_awareness_tool_timestamps: bool | None = None,
    user_awareness_enabled: bool | None = None,
    system_awareness_enabled: bool | None = None,
    git_awareness_enabled: bool | None = None,
    change_awareness_enabled: bool | None = None,
    tool_loading: str | None = None,
    tool_search: "_deferred.ToolSearch | None" = None,
) -> SessionResult:
    """Run a single task against the agent and return a :class:`SessionResult`.

    This is the primary SDK entry point for one-shot programmatic use — no
    argparse, no stdin reading, no REPL loop.

    Example::

        schema = load_specification("qwen/qwen3-8b", "https://openrouter.ai/api/v1")
        result = run_task(schema, "List the files in /tmp")
        print(result.final_reply)
        print(result.usage)

    Pass ``min_cacheable_tokens=N`` (or set it in the schema) when the
    provider has a minimum cacheable prompt size, so small prompts that
    legitimately miss the cache don't trip strict cache-proof mode. See
    :func:`init_session` for details.

    Pass ``durable=False`` (or set ``"durable": false`` in the schema) to
    disable the write-ahead journal and fall back to turn-boundary
    snapshots only.

    Pass ``client=`` to inject a custom or wrapped client (e.g. a sandbox
    client or an instrumented subclass of
    :class:`~agentknit.openai_compat.SubprocessOpenAI`) instead of the one
    :func:`create_client` would build from the schema.  The schema is still
    validated and used for tools, prompts and session state.
    """
    if session_id is not None and session_dir is None:
        schema = _bind_schema_to_resumed_session(schema, session_id)
    validate_schema(schema)
    client = client or create_client(schema)
    session = init_session(
        schema,
        non_interactive=non_interactive,
        resumed_from=session_id,
        system_prompt_supplement=system_prompt_supplement,
        cache_key=cache_key,
        max_output_tokens=max_output_tokens,
        strict_cache_proof=strict_cache_proof,
        on_event=on_event,
        tool_executor=tool_executor,
        compaction_enabled=compaction_enabled,
        compaction_trigger_tokens=compaction_trigger_tokens,
        compaction_target_tokens=compaction_target_tokens,
        compaction_keep_last_turns=compaction_keep_last_turns,
        compaction_policy=compaction_policy,
        compaction_min_chars=compaction_min_chars,
        min_cacheable_tokens=min_cacheable_tokens,
        cache_ttl_seconds=cache_ttl_seconds,
        durable=durable,
        session_dir=session_dir,
        durable_sink=durable_sink,
        hooks=hooks,
        hooks_enabled=hooks_enabled,
        step_reducer=step_reducer,
        token_awareness_enabled=token_awareness_enabled,
        time_awareness_enabled=time_awareness_enabled,
        time_awareness_tool_timestamps=time_awareness_tool_timestamps,
        user_awareness_enabled=user_awareness_enabled,
        system_awareness_enabled=system_awareness_enabled,
        git_awareness_enabled=git_awareness_enabled,
        change_awareness_enabled=change_awareness_enabled,
        tool_loading=tool_loading,
        tool_search=tool_search,
    )
    try:
        return run_turn(client, schema["model"], session, task)
    finally:
        _save_messages_snapshot(session)
        _log(session, {"type": "session_end", "session_id": session["session_id"],
                       "reason": "run_task_complete"})
        _fire_session_end(session, "other")
        journal = session.get("_journal")
        if journal is not None:
            journal.close()


def run_agent(
    *,
    task: str,
    model: str,
    endpoint: str,
    tools: list[Tool],
    token_awareness_enabled: bool | None = None,
    time_awareness_enabled: bool | None = None,
    time_awareness_tool_timestamps: bool | None = None,
    user_awareness_enabled: bool | None = None,
    system_awareness_enabled: bool | None = None,
    git_awareness_enabled: bool | None = None,
    change_awareness_enabled: bool | None = None,
    auth: str | None = None,
    non_interactive: bool = False,
    session_id: str | None = None,
    cache_key: str | None = None,
    system_prompt_supplement: str = "",
    max_output_tokens: int | None = None,
    strict_cache_proof: bool = True,
    on_event: "EventCallback | None" = None,
    tool_executor: "ToolExecutor | None" = None,
    compaction_enabled: bool | None = None,
    compaction_trigger_tokens: int | None = None,
    compaction_target_tokens: int | None = None,
    compaction_keep_last_turns: int | None = None,
    compaction_policy: "str | Callable[..., bool] | None" = None,
    compaction_min_chars: int | None = None,
    min_cacheable_tokens: int | None = None,
    cache_ttl_seconds: int | None = None,
    durable: bool | None = None,
    session_dir: str | Path | None = None,
    durable_sink: DurableSink | None = None,
    client: "openai.OpenAI | SubprocessOpenAI | None" = None,
    hooks: "str | Path | dict[str, Any] | list[Any] | None" = None,
    hooks_enabled: bool | None = None,
    step_reducer: "StepReducer | None" = None,
    tool_loading: str | None = None,
    tool_search: "_deferred.ToolSearch | None" = None,
) -> SessionResult:
    """Run a one-shot agent from direct tool definitions.

    This scripting-oriented convenience API creates the internal agent schema
    and registers each :class:`~agentknit.Tool` callable before delegating to
    :func:`run_task`.  Use :func:`run_task` when a checked-in or probed schema
    is already available.

    The dispatch entries hold the callables themselves, so concurrent calls
    whose tools share a function name (e.g. closures bound to different
    working directories) each dispatch to their own tools; the global
    ``TOOL_LIBRARY`` registration is only kept for name-based lookups.
    """
    tool_schema, tool_dispatch = build_tool_spec(tools)
    register_tools_in_library(tools)
    for tool in tools:
        tool_dispatch[tool.name]["python_function"] = tool.fn
    schema = {
        "model": model,
        "endpoint": endpoint,
        "inferred_tool_schema": tool_schema,
        "tool_dispatch": tool_dispatch,
    }
    if auth is not None:
        schema["auth"] = auth
    return run_task(
        schema, task,
        non_interactive=non_interactive,
        session_id=session_id,
        cache_key=cache_key,
        system_prompt_supplement=system_prompt_supplement,
        max_output_tokens=max_output_tokens,
        strict_cache_proof=strict_cache_proof,
        on_event=on_event,
        tool_executor=tool_executor,
        compaction_enabled=compaction_enabled,
        compaction_trigger_tokens=compaction_trigger_tokens,
        compaction_target_tokens=compaction_target_tokens,
        compaction_keep_last_turns=compaction_keep_last_turns,
        compaction_policy=compaction_policy,
        compaction_min_chars=compaction_min_chars,
        min_cacheable_tokens=min_cacheable_tokens,
        cache_ttl_seconds=cache_ttl_seconds,
        durable=durable,
        session_dir=session_dir,
        durable_sink=durable_sink,
        client=client,
        hooks=hooks,
        hooks_enabled=hooks_enabled,
        step_reducer=step_reducer,
        token_awareness_enabled=token_awareness_enabled,
        time_awareness_enabled=time_awareness_enabled,
        time_awareness_tool_timestamps=time_awareness_tool_timestamps,
        user_awareness_enabled=user_awareness_enabled,
        system_awareness_enabled=system_awareness_enabled,
        git_awareness_enabled=git_awareness_enabled,
        change_awareness_enabled=change_awareness_enabled,
        tool_loading=tool_loading,
        tool_search=tool_search,
    )


def run(
    schema: "dict[str, Any]" | None = None,
    task: str | None = None,
    *,
    model: str | None = None,
    endpoint: str | None = None,
    token_awareness_enabled: bool | None = None,
    time_awareness_enabled: bool | None = None,
    time_awareness_tool_timestamps: bool | None = None,
    user_awareness_enabled: bool | None = None,
    system_awareness_enabled: bool | None = None,
    git_awareness_enabled: bool | None = None,
    change_awareness_enabled: bool | None = None,
    non_interactive: bool = False,
    session_id: str | None = None,
    cache_key: str | None = None,
    system_prompt_supplement: str = "",
    max_output_tokens: int | None = None,
    strict_cache_proof: bool = True,
    on_event: "EventCallback | None" = None,
    tool_executor: "ToolExecutor | None" = None,
    compaction_enabled: bool | None = None,
    compaction_trigger_tokens: int | None = None,
    compaction_target_tokens: int | None = None,
    compaction_keep_last_turns: int | None = None,
    compaction_policy: "str | Callable[..., bool] | None" = None,
    compaction_min_chars: int | None = None,
    min_cacheable_tokens: int | None = None,
    cache_ttl_seconds: int | None = None,
    durable: bool | None = None,
    session_dir: str | Path | None = None,
    durable_sink: DurableSink | None = None,
    client: "openai.OpenAI | SubprocessOpenAI | None" = None,
    hooks: "str | Path | dict[str, Any] | list[Any] | None" = None,
    hooks_enabled: bool | None = None,
    step_reducer: "StepReducer | None" = None,
) -> SessionResult:
    """Backward-compatible helper for :func:`run_task`.

    Accepts either a loaded schema dict or a ``model``/``endpoint`` pair for
    wrapper scripts that want to skip ``agentknit.main()``.
    """
    if schema is None:
        if model is None or endpoint is None:
            raise TypeError("run() requires either `schema` or both `model` and `endpoint`.")
        schema = load_specification(model, endpoint)
    elif model is not None or endpoint is not None:
        raise TypeError("run() accepts either `schema` or `model`/`endpoint`, not both.")
    if task is None:
        raise TypeError("run() missing required argument: 'task'")
    return run_task(
        schema,
        task,
        non_interactive=non_interactive,
        session_id=session_id,
        cache_key=cache_key,
        system_prompt_supplement=system_prompt_supplement,
        max_output_tokens=max_output_tokens,
        strict_cache_proof=strict_cache_proof,
        on_event=on_event,
        tool_executor=tool_executor,
        compaction_enabled=compaction_enabled,
        compaction_trigger_tokens=compaction_trigger_tokens,
        compaction_target_tokens=compaction_target_tokens,
        compaction_keep_last_turns=compaction_keep_last_turns,
        compaction_policy=compaction_policy,
        compaction_min_chars=compaction_min_chars,
        min_cacheable_tokens=min_cacheable_tokens,
        cache_ttl_seconds=cache_ttl_seconds,
        durable=durable,
        session_dir=session_dir,
        durable_sink=durable_sink,
        client=client,
        hooks=hooks,
        hooks_enabled=hooks_enabled,
        step_reducer=step_reducer,
        token_awareness_enabled=token_awareness_enabled,
        time_awareness_enabled=time_awareness_enabled,
        time_awareness_tool_timestamps=time_awareness_tool_timestamps,
        user_awareness_enabled=user_awareness_enabled,
        system_awareness_enabled=system_awareness_enabled,
        git_awareness_enabled=git_awareness_enabled,
        change_awareness_enabled=change_awareness_enabled,
    )


# Executables that are the agentknit CLI itself: they take <model> as a
# positional argument, so the resume hint must repeat it.  Any other
# executable (a wrapper such as `agent-glm-5.2.py`) pins the model itself
# and must be resumed without it.
_FRAMEWORK_CLI_NAMES = frozenset({"agentknit", "agent-probe"})


def _is_framework_cli(program: str) -> bool:
    """Return True if *program* is the agentknit CLI rather than a wrapper."""
    if not program:
        return False
    if Path(program).name in _FRAMEWORK_CLI_NAMES:
        return True
    try:
        return Path(program).resolve() == Path(__file__).resolve()
    except (OSError, ValueError):
        return False


def _build_resume_cmd(
    model: str,
    session_id: str,
    default_program: str | None = None,
    include_model: bool | None = None,
    control_socket: bool = False,
) -> str:
    """Build the ``Resume: ...`` hint printed when a session ends.

    The command is the running executable (``sys.argv[0]``, or
    *default_program*). The ``<model>`` argument is appended only when that
    executable is the agentknit CLI itself; wrapper executables embed the
    model, so their resume command is ``<executable> --session <id>``.

    *include_model* forces the decision (``True``/``False``) instead of
    deriving it from the program name.

    *control_socket* appends ``--control-socket`` when the session ran with
    the control socket, so the resumed session has one again.
    """
    if default_program is None:
        default_program = sys.argv[0]
    if include_model is None:
        include_model = _is_framework_cli(default_program)
    model_part = f"{model} " if include_model else ""
    socket_part = " --control-socket" if control_socket else ""
    return f"{default_program} {model_part}--session {session_id}{socket_part}"


def _repl_setup(
    schema: "dict[str, Any]",
    *,
    non_interactive: bool = False,
    bare: bool = False,
    token_awareness_enabled: bool | None = None,
    time_awareness_enabled: bool | None = None,
    time_awareness_tool_timestamps: bool | None = None,
    user_awareness_enabled: bool | None = None,
    system_awareness_enabled: bool | None = None,
    git_awareness_enabled: bool | None = None,
    change_awareness_enabled: bool | None = None,
    session_id: str | None = None,
    cache_key: str | None = None,
    system_prompt_supplement: str = "",
    max_output_tokens: int | None = None,
    strict_cache_proof: bool = True,
    on_event: "EventCallback | None" = None,
    compaction_enabled: bool | None = None,
    compaction_trigger_tokens: int | None = None,
    compaction_target_tokens: int | None = None,
    compaction_keep_last_turns: int | None = None,
    compaction_policy: "str | Callable[..., bool] | None" = None,
    compaction_min_chars: int | None = None,
    min_cacheable_tokens: int | None = None,
    cache_ttl_seconds: int | None = None,
    durable: bool | None = None,
    session_dir: str | Path | None = None,
    durable_sink: DurableSink | None = None,
    client: "openai.OpenAI | SubprocessOpenAI | None" = None,
    hooks: "str | Path | dict[str, Any] | list[Any] | None" = None,
    hooks_enabled: bool | None = None,
    step_reducer: "StepReducer | None" = None,
    control_socket: bool = False,
) -> tuple[Any, ...]:
    """Common REPL setup: validate, create client, init session, return (client, session, model, hist_file)."""
    if session_id is not None and session_dir is None:
        schema = _bind_schema_to_resumed_session(schema, session_id)
    validate_schema(schema)
    client = client or create_client(schema)
    session = init_session(
        schema,
        non_interactive=non_interactive,
        bare=bare,
        resumed_from=session_id,
        system_prompt_supplement=system_prompt_supplement,
        cache_key=cache_key,
        max_output_tokens=max_output_tokens,
        strict_cache_proof=strict_cache_proof,
        on_event=on_event,
        compaction_enabled=compaction_enabled,
        compaction_trigger_tokens=compaction_trigger_tokens,
        compaction_target_tokens=compaction_target_tokens,
        compaction_keep_last_turns=compaction_keep_last_turns,
        compaction_policy=compaction_policy,
        compaction_min_chars=compaction_min_chars,
        min_cacheable_tokens=min_cacheable_tokens,
        durable=durable,
        session_dir=session_dir,
        durable_sink=durable_sink,
        hooks=hooks,
        hooks_enabled=hooks_enabled,
        step_reducer=step_reducer,
        control_socket=control_socket,
        token_awareness_enabled=token_awareness_enabled,
        time_awareness_enabled=time_awareness_enabled,
        time_awareness_tool_timestamps=time_awareness_tool_timestamps,
        user_awareness_enabled=user_awareness_enabled,
        system_awareness_enabled=system_awareness_enabled,
        git_awareness_enabled=git_awareness_enabled,
        change_awareness_enabled=change_awareness_enabled,
    )
    model = schema["model"]

    tool_specs = schema.get("inferred_tool_schema") or schema.get("tool_specs") or []
    if tool_specs:
        tool_names = [t.get("function", {}).get("name", "?") for t in tool_specs]
        print(f"Tools:    {', '.join(tool_names)}")
    else:
        print("Tools:    (none)")

    if session_id:
        print_session_history(session)

    if session.get("control_socket_enabled"):
        print(f"Control socket: {session['control_socket_path']}")

    import hashlib as _hashlib
    _hist_dir = Path.home() / ".local" / "share" / "agent_probe" / "repl_history"
    _hist_dir.mkdir(parents=True, exist_ok=True)
    _cwd_tag = _hashlib.md5(os.getcwd().encode()).hexdigest()[:12]
    _hist_file = _hist_dir / f"{_cwd_tag}.hist"
    try:
        readline.read_history_file(_hist_file)
    except FileNotFoundError:
        pass
    readline.set_history_length(500)

    return client, session, model, _hist_file


def _fire_session_end(session: Session, reason: str) -> None:
    """Fire SessionEnd hooks (advisory, synchronous, short budget)."""
    try:
        _fire_hooks(session, "SessionEnd", matcher_values=[reason], reason=reason)
    except Exception:
        pass


def _close_control_server(session: Session) -> None:
    """Stop the control socket's accept loop and unlink its socket file.

    A dead (or discarded) session must not leave a stale, still-bound path
    a client could connect to; call on every normal-exit teardown path.
    """
    server = session.get("_control_server")
    if server is not None:
        server.close()


def _repl_teardown(session: Session, hist_file: Path, resume_cmd: str) -> None:
    """Common REPL teardown: save history, snapshot, log."""
    try:
        readline.write_history_file(hist_file)
    except Exception:
        pass
    _save_messages_snapshot(session)
    _log(session, {"type": "session_end", "session_id": session["session_id"],
                   "reason": "repl_exit"})
    _fire_session_end(session, "prompt_input_exit")
    _close_control_server(session)
    journal = session.get("_journal")
    if journal is not None:
        journal.close()
    print(f"\n{DIM}Resume: {resume_cmd}{RESET}")


def _stdin_has_input() -> bool:
    """True when an unread keystroke sits on an interactive stdin.

    Used as the ``nohup_wait`` interrupt predicate in the sync REPL, which has
    no background reader thread.  Non-tty stdin is excluded: a pipe at EOF is
    always "readable", which would cut every wait short.
    """
    if not sys.stdin.isatty():
        return False
    try:
        return bool(select.select([sys.stdin], [], [], 0)[0])
    except Exception:
        return False


def _background_completions_pending() -> bool:
    """True when a background execution finished and nobody has reported it."""
    return not _async_module.async_completion_queue.empty()


def _control_message_pending(session: "Session") -> bool:
    """True when the control socket queued a message not yet run as a turn."""
    inbox = session.get("_control_inbox")
    return inbox is not None and not inbox.empty()


def _stop_requested(session: "Session") -> bool:
    """True when a ``stop`` request on the control socket asked the REPL to exit."""
    server = session.get("_control_server")
    return server is not None and server.stop_requested()


def _background_notice() -> str | None:
    """Drain finished background executions into a model-facing notice."""
    completions = _async_module.drain_completions()
    if not completions:
        return None
    return _async_module.completion_notice(completions)


def _repl_ping_turn(
    client: openai.OpenAI | SubprocessOpenAI,
    session: Session,
    model: str,
    *,
    use_async_input: bool,
) -> None:
    """Wake the model with the pending background-completion notice, if any."""
    notice = _background_notice()
    if notice is None:
        return
    print(f"{DIM}{notice}{RESET}")
    _repl_loop_body(notice, client, session, model, use_async_input=use_async_input)


def _repl_loop_body(
    t: str,
    client: openai.OpenAI | SubprocessOpenAI,
    session: Session,
    model: str,
    *,
    use_async_input: bool = False,
    control: ControlMessage | None = None,
) -> None:
    """Run one REPL turn, optionally with async input queue.

    When *use_async_input* is True a background ``_InputCollector`` thread
    queues keystrokes typed while the agent is thinking; they are drained
    and run as follow-up turns.  When False (the default) the turn runs
    synchronously with no background reader — simpler and immune to stdin
    races with tools that call ``input()``.

    *control* is set when the turn runs a message taken from the control
    socket's inbox: its sender heads the message for the model, and its
    outcome is reported to the socket's ``result`` requests.
    """
    current_model = session.get("model", model)
    retried = False
    if control is not None:
        report_control_result(session, control.id, "running")

    def _retry_turn() -> None:
        nonlocal retried
        retried = True
        if use_async_input:
            _async_repl_turn(None, client, session, current_model)
        else:
            _sync_repl_turn(None, client, session, current_model)

    if _slash_registry.dispatch(t, session, client, current_model, on_continue=_retry_turn):
        if not retried:
            _save_messages_snapshot(session)
        return

    # A background execution that finished while the user was typing is
    # reported to the model together with what the user just said.
    notice = _background_notice()
    if notice is not None:
        t = f"{notice}\n\n{t}"

    if use_async_input:
        _async_repl_turn(t, client, session, current_model, control=control)
    else:
        _sync_repl_turn(t, client, session, current_model, control=control)


def _sync_repl_turn(
    t: str | None,
    client: openai.OpenAI | SubprocessOpenAI,
    session: Session,
    model: str,
    *,
    control: ControlMessage | None = None,
) -> None:
    """Run a single turn synchronously — no background reader thread."""
    # Typing a line cuts a blocking nohup_wait short so the turn ends and the
    # line is read by the next prompt instead of queueing behind the wait.
    _async_module.wait_interrupt_hook = _stdin_has_input
    try:
        result = run_turn(client, model, session, t, sender=_control_sender(control))
    except KeyboardInterrupt:
        print(f"\n{DIM}[interrupted]{RESET}")
        _report_control_outcome(session, control, "failed", "interrupted")
    except Exception as exc:
        _emit_and_log_error(session, exc, str(exc), f"\n{RED}Error: {exc}{RESET}",
                            client=client)
        _report_control_outcome(session, control, "failed", str(exc))
    else:
        _report_control_outcome(session, control, *_outcome_of(result))
    finally:
        _async_module.wait_interrupt_hook = None
    _save_messages_snapshot(session)


def _outcome_of(result: SessionResult) -> tuple[str, str | None]:
    """``(state, error)`` for a turn that returned *result* without raising.

    The engine handles most errors itself and returns a result that carries
    the error text: that turn failed, it did not succeed.
    """
    error = getattr(result, "error", None)
    return ("failed", error) if error else ("done", None)


def _control_sender(control: ControlMessage | None) -> "dict[str, str] | None":
    """The ``sender`` argument ``run_turn`` takes for a control message."""
    return None if control is None else control.sender


def _report_control_outcome(session: Session, control: ControlMessage | None,
                            state: str, error: str | None = None) -> None:
    """Tell the control socket how the turn that ran *control* ended."""
    if control is not None:
        report_control_result(session, control.id, state, error)


def _async_repl_turn(
    t: str | None,
    client: openai.OpenAI | SubprocessOpenAI,
    session: Session,
    model: str,
    *,
    control: ControlMessage | None = None,
) -> None:
    """Run a turn with a background ``_InputCollector`` queuing keystrokes."""
    _collector = _InputCollector()
    _tool_module._input_collector = _collector
    # A queued keystroke cuts a blocking nohup_wait short: the turn ends, the
    # queued line runs next, and the execution keeps going in the background.
    _async_module.wait_interrupt_hook = _collector.has_pending
    _pending: list[str | None] = [t]
    try:
        while _pending:
            _task = _pending.pop(0)
            _collector.start()
            _interrupted = False
            try:
                result = run_turn(client, model, session, _task,
                                  sender=_control_sender(control if _task is t else None))
            except KeyboardInterrupt:
                print(f"\n{DIM}[interrupted]{RESET}")
                _interrupted = True
                _report_control_outcome(session, control, "failed", "interrupted")
            except Exception as exc:
                _emit_and_log_error(session, exc, str(exc), f"\n{RED}Error: {exc}{RESET}",
                                    client=client)
                _report_control_outcome(session, control, "failed", str(exc))
            else:
                if _task is t:
                    _report_control_outcome(session, control, *_outcome_of(result))
            finally:
                _collector.stop()
            _save_messages_snapshot(session)
            if _interrupted:
                break
            for _qi in _collector.drain():
                _qs = _qi.strip()
                if not _qs or _qs.lower() in ("exit", "quit", "q"):
                    continue

                _continued = False

                def _on_continue() -> None:
                    nonlocal _continued
                    _continued = True
                    _pending.append(None)

                if not _slash_registry.dispatch(_qs, session, client, model,
                                                on_continue=_on_continue):
                    _pending.append(_qi)
                elif not _continued:
                    _save_messages_snapshot(session)
    finally:
        _tool_module._input_collector = None
        _async_module.wait_interrupt_hook = None


def run_repl(
    schema: "dict[str, Any]",
    *,
    non_interactive: bool = False,
    bare: bool = False,
    token_awareness_enabled: bool | None = None,
    time_awareness_enabled: bool | None = None,
    time_awareness_tool_timestamps: bool | None = None,
    user_awareness_enabled: bool | None = None,
    system_awareness_enabled: bool | None = None,
    git_awareness_enabled: bool | None = None,
    change_awareness_enabled: bool | None = None,
    session_id: str | None = None,
    cache_key: str | None = None,
    system_prompt_supplement: str = "",
    max_output_tokens: int | None = None,
    strict_cache_proof: bool = True,
    on_event: "EventCallback | None" = None,
    compaction_enabled: bool | None = None,
    compaction_trigger_tokens: int | None = None,
    compaction_target_tokens: int | None = None,
    compaction_keep_last_turns: int | None = None,
    compaction_policy: "str | Callable[..., bool] | None" = None,
    compaction_min_chars: int | None = None,
    min_cacheable_tokens: int | None = None,
    cache_ttl_seconds: int | None = None,
    durable: bool | None = None,
    session_dir: str | Path | None = None,
    durable_sink: DurableSink | None = None,
    client: "openai.OpenAI | SubprocessOpenAI | None" = None,
    hooks: "str | Path | dict[str, Any] | list[Any] | None" = None,
    hooks_enabled: bool | None = None,
    step_reducer: "StepReducer | None" = None,
    control_socket: bool = False,
) -> None:
    """Start an interactive REPL session against the agent (sync, no background thread).

    Reads tasks line-by-line from stdin and runs :func:`run_turn` for each.
    The session snapshot is saved after every turn so it can be resumed with
    ``--session <session_id>``.

    Slash commands (``/c``, ``/clear``, ``/model``, ``/usage``, ``/help``) are
    intercepted before sending input to the model.

    This is the *sync* variant — no background reader thread, so tools that
    call ``input()`` (e.g. ``ask_user_question``) work without stdin races.

    ``bare=True`` has the same prompting and awareness effect as
    :func:`init_session`'s ``bare`` argument.

    ``control_socket=True`` binds a unix-domain-socket control plane (see
    :mod:`agentknit._control`): a message sent with :func:`send_control_message`
    is drained via :func:`poll_control_inbox` before each prompt and run as
    that turn's task, exactly as if typed — the reference consumer proving
    the control socket end to end.
    """
    client, session, model, hist_file = _repl_setup(
        schema,
        non_interactive=non_interactive,
        bare=bare,
        session_id=session_id,
        cache_key=cache_key,
        system_prompt_supplement=system_prompt_supplement,
        max_output_tokens=max_output_tokens,
        strict_cache_proof=strict_cache_proof,
        on_event=on_event,
        compaction_enabled=compaction_enabled,
        compaction_trigger_tokens=compaction_trigger_tokens,
        compaction_target_tokens=compaction_target_tokens,
        compaction_keep_last_turns=compaction_keep_last_turns,
        compaction_policy=compaction_policy,
        compaction_min_chars=compaction_min_chars,
        min_cacheable_tokens=min_cacheable_tokens,
        cache_ttl_seconds=cache_ttl_seconds,
        durable=durable,
        session_dir=session_dir,
        durable_sink=durable_sink,
        client=client,
        hooks=hooks,
        hooks_enabled=hooks_enabled,
        step_reducer=step_reducer,
        control_socket=control_socket,
        token_awareness_enabled=token_awareness_enabled,
        time_awareness_enabled=time_awareness_enabled,
        time_awareness_tool_timestamps=time_awareness_tool_timestamps,
        user_awareness_enabled=user_awareness_enabled,
        system_awareness_enabled=system_awareness_enabled,
        git_awareness_enabled=git_awareness_enabled,
        change_awareness_enabled=change_awareness_enabled,
    )
    resume_cmd = _build_resume_cmd(model, session["session_id"], sys.argv[0],
                                   control_socket=bool(session.get("control_socket_enabled")))

    display_name = schema.get("display_name", f"agentknit {model}")
    print(f"{BOLD}{display_name}{RESET}  (type 'exit' to quit; {NEWLINE_HINT})\n")
    try:
        while True:
            if _stop_requested(session):
                # A `stop` request on the control socket: leave like `exit`,
                # through the same teardown.
                break
            pending = poll_control_message(session)
            if pending is not None:
                print(f"{DIM}[control] {pending.message}{RESET}")
                _repl_loop_body(pending.message, client, session, model,
                                use_async_input=False, control=pending)
                continue
            try:
                t = read_repl_input(
                    f"{RL_BOLD}>{RL_RESET} ",
                    wake=lambda: (_background_completions_pending()
                                  or _control_message_pending(session)
                                  or _stop_requested(session)))
            except BackgroundWake:
                if _stop_requested(session):
                    break
                if _control_message_pending(session):
                    # A control message (e.g. a wake.py wake-up) arrived while
                    # the user was idle: the loop top runs it as the next turn.
                    continue
                # A nohup execution finished while the user was idle: ping the
                # model with it instead of waiting for the next keystroke.
                _repl_ping_turn(client, session, model, use_async_input=False)
                continue
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue
            cmd = t.strip()
            if cmd.lower() in ("exit", "quit", "q"):
                break
            if cmd:
                _repl_loop_body(cmd, client, session, model, use_async_input=False)
    finally:
        _repl_teardown(session, hist_file, resume_cmd)


def run_async_repl(
    schema: "dict[str, Any]",
    *,
    non_interactive: bool = False,
    bare: bool = False,
    token_awareness_enabled: bool | None = None,
    time_awareness_enabled: bool | None = None,
    time_awareness_tool_timestamps: bool | None = None,
    user_awareness_enabled: bool | None = None,
    system_awareness_enabled: bool | None = None,
    git_awareness_enabled: bool | None = None,
    change_awareness_enabled: bool | None = None,
    session_id: str | None = None,
    cache_key: str | None = None,
    system_prompt_supplement: str = "",
    max_output_tokens: int | None = None,
    strict_cache_proof: bool = True,
    on_event: "EventCallback | None" = None,
    compaction_enabled: bool | None = None,
    compaction_trigger_tokens: int | None = None,
    compaction_target_tokens: int | None = None,
    compaction_keep_last_turns: int | None = None,
    compaction_policy: "str | Callable[..., bool] | None" = None,
    compaction_min_chars: int | None = None,
    min_cacheable_tokens: int | None = None,
    cache_ttl_seconds: int | None = None,
    durable: bool | None = None,
    session_dir: str | Path | None = None,
    durable_sink: DurableSink | None = None,
    client: "openai.OpenAI | SubprocessOpenAI | None" = None,
    hooks: "str | Path | dict[str, Any] | list[Any] | None" = None,
    hooks_enabled: bool | None = None,
    step_reducer: "StepReducer | None" = None,
) -> None:
    """Start an interactive REPL session with a background input queue.

    Same as :func:`run_repl` but spawns a background ``_InputCollector``
    thread that queues keystrokes typed while the agent is thinking.  Those
    queued inputs are drained and run as follow-up turns after the current
    turn completes.

    **Caveat**: tools that call ``input()`` (e.g. ``ask_user_question``) may
    race with the background reader thread for stdin.  Use ``run_repl``
    (sync) if you need those tools.
    """
    client, session, model, hist_file = _repl_setup(
        schema,
        non_interactive=non_interactive,
        bare=bare,
        session_id=session_id,
        cache_key=cache_key,
        system_prompt_supplement=system_prompt_supplement,
        max_output_tokens=max_output_tokens,
        strict_cache_proof=strict_cache_proof,
        on_event=on_event,
        compaction_enabled=compaction_enabled,
        compaction_trigger_tokens=compaction_trigger_tokens,
        compaction_target_tokens=compaction_target_tokens,
        compaction_keep_last_turns=compaction_keep_last_turns,
        compaction_policy=compaction_policy,
        compaction_min_chars=compaction_min_chars,
        min_cacheable_tokens=min_cacheable_tokens,
        durable=durable,
        session_dir=session_dir,
        durable_sink=durable_sink,
        client=client,
        hooks=hooks,
        hooks_enabled=hooks_enabled,
        step_reducer=step_reducer,
        token_awareness_enabled=token_awareness_enabled,
        time_awareness_enabled=time_awareness_enabled,
        time_awareness_tool_timestamps=time_awareness_tool_timestamps,
        user_awareness_enabled=user_awareness_enabled,
        system_awareness_enabled=system_awareness_enabled,
        git_awareness_enabled=git_awareness_enabled,
        change_awareness_enabled=change_awareness_enabled,
    )
    resume_cmd = _build_resume_cmd(model, session["session_id"], sys.argv[0],
                                   control_socket=bool(session.get("control_socket_enabled")))

    display_name = schema.get("display_name", f"agentknit {model}")
    print(f"{BOLD}{display_name}{RESET}  (type 'exit' to quit; {NEWLINE_HINT})\n")
    try:
        while True:
            try:
                t = read_repl_input(f"{RL_BOLD}>{RL_RESET} ",
                                    wake=_background_completions_pending)
            except BackgroundWake:
                # A nohup execution finished while the user was idle: ping the
                # model with it instead of waiting for the next keystroke.
                _repl_ping_turn(client, session, model, use_async_input=True)
                continue
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue
            cmd = t.strip()
            if cmd.lower() in ("exit", "quit", "q"):
                break
            if cmd:
                _repl_loop_body(cmd, client, session, model, use_async_input=True)
    finally:
        _repl_teardown(session, hist_file, resume_cmd)


# ── entry point ───────────────────────────────────────────────────────────────

def parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe + agent loop for any OpenRouter model.")
    p.add_argument("model", help="Model ID, e.g. qwen/qwen3-vl-32b-instruct")
    p.add_argument("task", nargs="*", help="Task to run (omit for REPL or stdin)")
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Endpoint base URL")
    p.add_argument("--inference-db", metavar="ID", dest="inference_db", default=None,
                   help="Take endpoint, key and request quirks from this inference-db "
                        "entry (~/.config/inference-db/endpoints.toml); overrides --endpoint")
    p.add_argument("--spec-path", metavar="PATH", dest="spec_path", default=None,
                   help="Load the agent spec from this JSON file, skipping all "
                        "name-based spec lookup and model probing")
    p.add_argument("--non-interactive", action="store_true", dest="non_interactive",
                   help="Remove ask_user_question from the tool schema; "
                        "return an error if called anyway")
    p.add_argument("--session", metavar="SESSION_ID",
                   help="Resume a previous session by its ID (loads its message history)")
    p.add_argument("--cache-key", metavar="KEY", dest="cache_key",
                   help="Stable prompt-cache key (user/prompt_cache_key) for prefix-cache "
                        "reuse, WITHOUT resuming any prior conversation. Defaults to the "
                        "session ID. Use --session to actually resume history.")
    p.add_argument("--system-prompt-supplement", default="",
                   help="Extra text appended to the system prompt for this model")
    p.add_argument("--max-tokens", type=int, dest="max_tokens", default=None,
                   help="Cap max output tokens per request. Overrides the spec's "
                        "max_output_tokens. Useful for models with a huge default "
                        "output that would otherwise reserve large credit holds.")
    p.add_argument("--context-window", type=int, dest="context_window", default=None,
                   metavar="N",
                   help="Set/override the model's context window in tokens. Applied "
                        "on top of the loaded spec (including the default in-memory "
                        "spec for run:// models), so face launchers can declare the "
                        "window without materializing a temp spec file. Feeds the "
                        "token-awareness budget and context-window reminders, and "
                        "moves the default compaction trigger (80 percent of the "
                        "window) when the spec names no compaction_trigger_tokens.")
    p.add_argument("--no-strict-cache-proof", action="store_true",
                   help="Disable the default fail-closed cache-proof check that "
                        "requires a nonzero cache hit on every LLM call after the first.")
    p.add_argument("--min-cacheable-tokens", type=int, dest="min_cacheable_tokens", default=None,
                   help="Provider's minimum cacheable prompt size in tokens (e.g. 4096 for "
                        "Anthropic Claude Haiku, 1024 for GPT-5.6-class models). Below this "
                        "size, a zero-cache-hit response under strict cache-proof mode is "
                        "treated as expected rather than a failure. Overrides the spec's "
                        "min_cacheable_tokens.")
    p.add_argument("--cache-ttl-seconds", type=int, dest="cache_ttl_seconds", default=None,
                   metavar="N",
                   help="Provider's prefix-cache TTL in seconds (e.g. 300 for Kimi's 5m "
                        "default, 21600 for DeepSeek's disk cache). Resuming after this "
                        "gap classifies the turn as a cold resume (cache expired, full "
                        "re-write expected) instead of a cache-proof warning. Overrides "
                        "the spec's cache_ttl_seconds.")
    p.add_argument("--no-durable", action="store_false", dest="durable", default=None,
                   help="Disable the write-ahead journal; fall back to turn-boundary "
                        "snapshots only. With durability on (default), every message, tool "
                        "call and tool result inside a turn is fsync'd to disk as it "
                        "happens, so a crashed session recovers to the exact point of "
                        "failure instead of losing the whole turn.")
    p.add_argument("--hooks", metavar="PATH", action="append", dest="hooks",
                   default=None,
                   help="Load Claude Code / Codex-compatible lifecycle hooks from this "
                        "hooks.json-shaped file, or from a hooks directory where each "
                        "executable script is a hook (repeatable). Layers merge "
                        "additively with the spec's behaviour.hooks and the project "
                        "and user .agentknit/hooks.json + hooks/ layers.")
    p.add_argument("--no-hooks", action="store_false", dest="hooks_enabled",
                   default=None,
                   help="Disable all lifecycle hooks for this session, whatever their "
                        "source.")
    p.add_argument("--control-socket", action="store_true", dest="control_socket",
                   default=False,
                   help="Bind a unix-domain-socket control plane for this session "
                        "(path printed at startup under the session's log directory, "
                        "*_control.sock). Another process can inject a message with "
                        "agentknit.send_control_message(path, 'text') — the interactive "
                        "REPL drains it before each prompt, so a session can be driven "
                        "without tmux keystrokes.")
    p.add_argument("--bare", action="store_true", default=False,
                   help="Send no agentknit prompting and no awareness at all: all "
                        "six awareness senses off, and the system prompt carries "
                        "neither the default agent instruction, CLAUDE.md, AGENTS.md "
                        "nor the environment block — only --system-prompt-supplement "
                        "(and the tool-call protocol in inline call-delivery mode).")
    for _sense in AWARENESS_TYPES:
        p.add_argument(f"--no-{_sense}-awareness", action="store_false",
                       dest=f"{_sense}_awareness_enabled", default=None,
                       help=f"Disable {_sense} awareness (one of the six situational-"
                            f"awareness senses injected at session start).")
    return p.parse_intermixed_args(argv)


def main(argv: "list[str] | None" = None) -> None:
    """Run the CLI. `argv` defaults to ``sys.argv[1:]``.

    Passing it explicitly lets a launcher compose a command line as data
    instead of mutating ``sys.argv``, which is order-sensitive and leaks into
    anything else reading it in the same process.
    """
    if sys.stdout.isatty():
        enable_osc8_hyperlinks()
    args   = parse_args(argv)
    try:
        # inference_db is passed only when given: keeps old-signature
        # replacements of load_specification working.
        idb_kw = {"inference_db": args.inference_db} if args.inference_db else {}
        schema = load_specification(args.model, args.endpoint, spec_path=args.spec_path, **idb_kw)
        if args.session:
            # A resumed session must continue on the endpoint it was run on,
            # not on whatever --endpoint / the OpenRouter default resolves to.
            schema = _bind_schema_to_resumed_session(schema, args.session)
        if args.context_window is not None:
            if args.context_window <= 0:
                sys.exit(f"{RED}--context-window must be a positive integer{RESET}")
            schema["context_window"] = args.context_window
        validate_schema(schema)
        check_and_display_pricing(schema)
    except AgentSpecDisabledError as e:
        sys.exit(f"{RED}Agent disabled: {e.comment or e}{RESET}")
    except AgentSpecInvalidError as e:
        sys.exit(f"{RED}{e}{RESET}")
    except PricingLimitExceededError as e:
        sys.exit(f"{RED}ABORT: {e}{RESET}")
    except AuthenticationError as e:
        sys.exit(f"{RED}Authentication error: {e}{RESET}")
    except RateLimitError as e:
        sys.exit(f"{RED}Rate limited: {e}{RESET}")

    model    = schema["model"]
    behaviour = schema.get("behaviour") or {}
    mode     = behaviour.get("call_delivery_mode", "structured_tool_calls")
    mode_str = f"  |  mode: {mode}" if mode != "structured_tool_calls" else ""

    opts: dict[str, Any] = dict(
        non_interactive          = args.non_interactive,
        resumed_from             = args.session,
        system_prompt_supplement = args.system_prompt_supplement,
        cache_key                = args.cache_key,
        max_output_tokens        = args.max_tokens,
        strict_cache_proof       = not args.no_strict_cache_proof,
        min_cacheable_tokens     = args.min_cacheable_tokens,
        cache_ttl_seconds        = args.cache_ttl_seconds,
        durable                  = args.durable,
        hooks                    = args.hooks,
        hooks_enabled            = args.hooks_enabled,
        control_socket           = args.control_socket,
        bare                     = args.bare,
        **{f"{_sense}_awareness_enabled":
           getattr(args, f"{_sense}_awareness_enabled")
           for _sense in AWARENESS_TYPES},
    )

    # Print the session header once, before any task runs.
    client  = create_client(schema)
    session = init_session(schema, **opts)
    tool_names = [((t.get("function") or t).get("name", "?")) for t in session["tools"]]
    print(f"{DIM}Model: {model}{mode_str}  |  "
          f"{len(tool_names)} tools: {', '.join(tool_names)}{RESET}\n")
    print(f"{DIM}Session: {session['session_id']}  |  log: {session['log_path']}{RESET}\n")
    if session.get("control_socket_enabled"):
        print(f"{DIM}Control socket: {session['control_socket_path']}{RESET}\n")

    if args.session:
        print_session_history(session)

    resume_cmd = _build_resume_cmd(model, session["session_id"],
                                   control_socket=bool(session.get("control_socket_enabled")))

    if args.task:
        try:
            run_turn(client, model, session, " ".join(args.task))
        finally:
            _save_messages_snapshot(session)
            _log(session, {"type": "session_end", "session_id": session["session_id"],
                           "reason": "one_shot_task"})
            _fire_session_end(session, "other")
            _close_control_server(session)
            print(f"\n{DIM}Resume: {resume_cmd}{RESET}")
        return

    if not sys.stdin.isatty():
        task = sys.stdin.read().strip()
        if task:
            try:
                run_turn(client, model, session, task)
            finally:
                _save_messages_snapshot(session)
                _log(session, {"type": "session_end", "session_id": session["session_id"],
                               "reason": "stdin_task"})
                _fire_session_end(session, "other")
                _close_control_server(session)
                print(f"\n{DIM}Resume: {resume_cmd}{RESET}")
        else:
            _close_control_server(session)
        return

    # Interactive REPL builds its own client + session (possibly resuming a
    # different session_id than the one just printed above), so the eager
    # session created for the header is discarded here — close its control
    # server first or its socket thread and bound file would leak for the
    # life of the process.
    _close_control_server(session)
    repl_opts = {k: v for k, v in opts.items() if k != "resumed_from"}
    repl_opts["session_id"] = opts.get("resumed_from")
    run_repl(schema, **repl_opts)


if __name__ == "__main__":
    main()
