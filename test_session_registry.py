"""A terminal session is listed in $AGENTKNIT_STATE_HOME/sessions/<pid>.json while it runs.

recover-agent-sessions reopens, after a crash or power loss, the sessions whose
record outlived their process; a headless or exited session must leave none.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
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
    kw.setdefault("durable", False)
    with contextlib.redirect_stderr(io.StringIO()):
        return _core.init_session(schema, bare=True, **kw)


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


def test_headless_session_with_a_control_socket_is_registered(state, monkeypatch) -> None:
    """autonomy-launch runs a role's agent so: the census must find it to list and message it."""
    _tty(monkeypatch, True)
    session = _init(non_interactive=True, control_socket=True)
    rec = _record(state)
    assert rec["sessionId"] == session["session_id"] and rec["nonInteractive"] is True
    assert rec["controlSocket"] == str(session["control_socket_path"])
    _core._close_control_server(session)


def test_terminal_session_record_has_no_headless_key(state) -> None:
    _registry.register({"session_id": "abc123"})
    assert "nonInteractive" not in _record(state)


def test_terminal_session_registers(state, monkeypatch) -> None:
    _tty(monkeypatch, True)
    session = _init()
    rec = json.loads((state / f"{os.getpid()}.json").read_text())
    assert rec["sessionId"] == session["session_id"]


def test_session_without_terminal_does_not_register(state, monkeypatch) -> None:
    _tty(monkeypatch, False)
    _init()
    assert not state.exists()


def _record(state) -> dict:
    return json.loads((state / f"{os.getpid()}.json").read_text())


@pytest.mark.parametrize("session_dir", [None, "given"])
def test_record_names_the_journal_and_the_control_socket(state, monkeypatch, tmp_path,
                                                         session_dir) -> None:
    """Known-positive: both paths are exact, also for a session_dir a reader cannot derive."""
    _tty(monkeypatch, True)
    kw = {"session_dir": tmp_path / "sess"} if session_dir else {}
    session = _init(durable=True, control_socket=True, **kw)
    rec = _record(state)
    assert rec["journal"] == str(session["_journal"].path)
    assert rec["controlSocket"] == str(session["control_socket_path"])
    assert Path(rec["controlSocket"]).exists()
    if session_dir:
        assert rec["journal"] == str(tmp_path / "sess" / "journal.jsonl")
        assert rec["controlSocket"] == str(tmp_path / "sess" / "control.sock")


@pytest.mark.parametrize("session_dir", [None, "given"])
def test_record_without_a_control_socket_has_no_controlSocket(state, monkeypatch, tmp_path,
                                                              session_dir) -> None:
    """Known-negative: no socket, no key (a reader takes an absent key as none)."""
    _tty(monkeypatch, True)
    kw = {"session_dir": tmp_path / "sess"} if session_dir else {}
    session = _init(durable=True, **kw)
    rec = _record(state)
    assert rec["journal"] == str(session["_journal"].path)
    assert "controlSocket" not in rec


def test_record_of_a_session_without_a_journal_names_dev_null(state, monkeypatch) -> None:
    """Boundary: --no-durable and no session_dir, so the session has no journal."""
    _tty(monkeypatch, True)
    session = _init(durable=False)
    assert session["_journal"] is None
    assert _record(state)["journal"] == "/dev/null"


def _dead_pid() -> int:
    """A pid with no process: the highest possible one, never handed out."""
    return 2 ** 22 - 1


def _plant(state, pid: int, session_id: str, proc_start: "str | None" = "1") -> Path:
    """Write the record a crashed session left behind, as register() would have."""
    state.mkdir(parents=True, exist_ok=True)
    path = state / f"{pid}.json"
    path.write_text(json.dumps({"pid": pid, "procStart": proc_start, "sessionId": session_id,
                                "model": "m/x", "cwd": "/", "argv": [], "startedAt": 0}))
    return path


def test_register_prunes_the_records_of_dead_processes(state) -> None:
    """Known-positive: a record whose process is gone is removed by the next start.

    A crash or a kill leaves <pid>.json behind (only a normal exit removes
    it), and recover-agent-sessions then lists a session that no longer
    runs. The next terminal session that starts prunes it.
    """
    dead = _plant(state, _dead_pid(), "crashed1")
    _plant(state, _dead_pid() - 1, "crashed2")
    _registry.register({"session_id": "abc123"})
    assert not dead.exists()
    assert [json.loads(p.read_text())["sessionId"] for p in state.iterdir()] == ["abc123"]


def test_register_keeps_the_record_of_a_live_process(state) -> None:
    """Boundary: a record whose process still runs is left alone.

    The record is this very process's, under a session id ``register`` is
    about to replace: the prune step must not remove it, only the rewrite
    that follows may.
    """
    live = _plant(state, os.getpid(), "still-running", _registry.proc_start(os.getpid()))
    assert _registry.prune_dead() == 0
    assert live.exists()
    assert json.loads(live.read_text())["sessionId"] == "still-running"


def test_register_prunes_a_record_whose_pid_was_reused(state) -> None:
    """Boundary: a live pid with another start time is a dead session's record."""
    reused = _plant(state, os.getpid(), "crashed3", proc_start="1")
    assert _registry.prune_dead() == 1
    assert not reused.exists()


def test_register_leaves_a_record_it_cannot_judge(state) -> None:
    """Known-negative: no procStart (recorded off Linux, or an unreadable
    /proc) is not proof of death, so the record stays for its readers."""
    unknown = _plant(state, _dead_pid(), "unknown1", proc_start=None)
    _registry.register({"session_id": "abc123"})
    assert unknown.exists()


def test_register_leaves_a_malformed_record_alone(state) -> None:
    """Known-negative: a file that is not a record is not the registry's to remove."""
    state.mkdir(parents=True)
    junk = state / "notes.txt"
    junk.write_text("not a record")
    broken = state / "7.json"
    broken.write_text("{not json")
    _registry.register({"session_id": "abc123"})
    assert junk.exists() and broken.exists()


def test_unwritable_registry_never_breaks_the_session(tmp_path, monkeypatch) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("AGENTKNIT_STATE_HOME", str(blocker))  # sessions/ cannot be created under a file
    monkeypatch.setattr(_registry, "_registered", None)
    assert _registry.register({"session_id": "abc123"}) is None
