"""Shells started by a session's tools know which session started them.

``wake add --then agentknit:self`` reads AGENTKNIT_SESSION_ID / AGENTKNIT_MODEL /
AGENTKNIT_PID to address the session back; without them it resolved to
whatever Claude Code session was an ancestor of the agentknit process.
"""

from __future__ import annotations

import json
import os
import queue
import time

import pytest

from agentknit._core import _control_message_pending
from agentknit.async_toolkit import _tool_context, session_env, t_execute_async, t_query_exec
from agentknit.tool_library import t_run

VARS = ("AGENTKNIT_SESSION_ID", "AGENTKNIT_MODEL", "AGENTKNIT_PID")
PRINT = "echo $AGENTKNIT_SESSION_ID/$AGENTKNIT_MODEL/$AGENTKNIT_PID"


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch):
    for v in VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(_tool_context, "session_id", "abc123", raising=False)
    monkeypatch.setattr(_tool_context, "model", "deepseek/deepseek-v4.1-flash", raising=False)
    return _tool_context


def test_exec_shell_gets_the_session_identity(ctx) -> None:
    out = json.loads(t_run(PRINT)[0])["stdout"].strip()
    assert out == f"abc123/deepseek/deepseek-v4.1-flash/{os.getpid()}"


def test_background_shell_gets_the_session_identity(ctx) -> None:
    exec_id = json.loads(t_execute_async(PRINT)[0])["tool_exec_id"]
    deadline = time.monotonic() + 5
    while not (d := json.loads(t_query_exec(exec_id)[0])).get("completed"):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert d["stdout"].strip() == f"abc123/deepseek/deepseek-v4.1-flash/{os.getpid()}"


def test_no_session_no_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    for v in VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(_tool_context, "session_id", None, raising=False)
    assert not set(VARS) & set(session_env())


def test_a_subagent_context_overrides_an_inherited_identity(ctx, monkeypatch: pytest.MonkeyPatch) -> None:
    """A nested agentknit inherits its parent's variables: its own context wins."""
    monkeypatch.setenv("AGENTKNIT_SESSION_ID", "parent")
    assert session_env()["AGENTKNIT_SESSION_ID"] == "abc123"


def test_control_message_pending() -> None:
    assert not _control_message_pending({})  # type: ignore[typeddict-item]
    q: queue.Queue[str] = queue.Queue()
    session = {"_control_inbox": q}
    assert not _control_message_pending(session)  # type: ignore[arg-type]
    q.put("[wake w-1] fired")
    assert _control_message_pending(session)  # type: ignore[arg-type]
