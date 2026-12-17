"""A terminal session is listed in $AGENTKNIT_STATE_HOME/sessions/<pid>.json while it runs.

recover-agent-sessions reopens, after a crash or power loss, the sessions whose
record outlived their process; a headless or exited session must leave none.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys

import pytest

import agentknit._core as _core
from agentknit import _registry, load_specification
from test_situational_awareness import ENDPOINT, MODEL


@pytest.fixture
def state(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AGENTKNIT_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(_registry, "_registered", None)
    yield tmp_path / "sessions"
    _registry.unregister()


def _tty(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: on, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: on, raising=False)


def _init(**kw):
    schema = load_specification(MODEL, ENDPOINT)
    with contextlib.redirect_stderr(io.StringIO()):
        return _core.init_session(schema, durable=False, bare=True, **kw)


def test_register_writes_and_unregister_removes(state) -> None:
    path = _registry.register({"session_id": "abc123", "model": "m/x", "non_interactive": False})
    assert path == state / f"{os.getpid()}.json"
    rec = json.loads(path.read_text())
    assert rec["sessionId"] == "abc123" and rec["model"] == "m/x" and rec["pid"] == os.getpid()
    assert rec["cwd"] == os.getcwd() and rec["argv"] == sys.argv
    assert rec["procStart"] == _registry.proc_start(os.getpid())
    _registry.unregister()
    assert not path.exists()


def test_a_later_session_of_the_process_replaces_the_record(state) -> None:
    _registry.register({"session_id": "first"})
    path = _registry.register({"session_id": "second"})
    assert [p.name for p in state.iterdir()] == [path.name]
    assert json.loads(path.read_text())["sessionId"] == "second"


def test_headless_session_is_not_registered(state) -> None:
    assert _registry.register({"session_id": "abc123", "non_interactive": True}) is None
    assert not state.exists()


def test_terminal_session_registers(state, monkeypatch) -> None:
    _tty(monkeypatch, True)
    session = _init()
    rec = json.loads((state / f"{os.getpid()}.json").read_text())
    assert rec["sessionId"] == session["session_id"]


def test_session_without_terminal_does_not_register(state, monkeypatch) -> None:
    _tty(monkeypatch, False)
    _init()
    assert not state.exists()


def test_unwritable_registry_never_breaks_the_session(tmp_path, monkeypatch) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("AGENTKNIT_STATE_HOME", str(blocker))  # sessions/ cannot be created under a file
    monkeypatch.setattr(_registry, "_registered", None)
    assert _registry.register({"session_id": "abc123"}) is None
