"""Control socket: inject a message into a running session, or query status.

See ``agentknit/_control.py`` and ``control-protocol.md``.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path


import agentknit
import agentknit._core as _core
from agentknit import (
    cancel_control_message, control_request, control_result, default_tool_spec, init_session,
    load_specification, poll_control_inbox, poll_control_message, report_control_result,
    run_repl, send_control_message,
)


def _schema() -> dict:
    return load_specification("test/model", "https://api.test/v1")


def _wait_for_socket(session_dir: Path, timeout: float = 10.0) -> Path:
    """Block until the REPL started in *session_dir* has bound its control socket."""
    path = session_dir / "control.sock"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return path
        time.sleep(0.01)
    raise AssertionError(f"control socket {path} was never bound")


def _await_result(path: Path, message_id: int, timeout: float = 10.0) -> dict:
    """Poll ``result`` until the message leaves ``pending`` and ``running``."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        reply = control_result(path, message_id)
        if reply["state"] not in ("pending", "running"):
            return reply
        time.sleep(0.01)
    raise AssertionError(f"message {message_id} never finished: {reply}")


def _session(tmp_path, **overrides):
    specs, tool_dispatch = default_tool_spec()
    return init_session(
        {"model": "m", "endpoint": "https://api.example.test/v1",
         "tool_specs": specs, "tool_dispatch": tool_dispatch},
        non_interactive=True, strict_cache_proof=False,
        session_dir=tmp_path / "sess", control_socket=True,
        **overrides,
    )


def _status(socket_path) -> dict:
    return control_request(socket_path, {"cmd": "status"})


def test_session_dir_socket_path(tmp_path) -> None:
    session = _session(tmp_path)
    assert session["control_socket_enabled"] is True
    assert session["control_socket_path"] == tmp_path / "sess" / "control.sock"
    assert session["control_socket_path"].exists()


def test_send_while_idle_is_used_as_next_turn_task(tmp_path) -> None:
    session = _session(tmp_path)
    reply = send_control_message(session["control_socket_path"], "say hello")
    assert reply == {"ok": True, "id": 1}
    assert poll_control_inbox(session) == "say hello"
    assert poll_control_inbox(session) is None


def test_send_while_busy_is_queued_and_consumed_after(tmp_path) -> None:
    session = _session(tmp_path)
    session["_busy"] = True
    send_control_message(session["control_socket_path"], "queued task")
    # Not drained while busy — nobody polls mid-turn.
    st = _status(session["control_socket_path"])
    assert st == {"ok": True, "protocol": 1, "busy": True, "pending": 1,
                  "session_id": session["session_id"]}
    session["_busy"] = False
    assert poll_control_inbox(session) == "queued task"


def test_status_idle_vs_busy(tmp_path) -> None:
    session = _session(tmp_path)
    assert _status(session["control_socket_path"]) == {
        "ok": True, "protocol": 1, "busy": False, "pending": 0,
        "session_id": session["session_id"]}
    session["_busy"] = True
    assert _status(session["control_socket_path"])["busy"] is True


def test_two_sequential_sends_delivered_in_order(tmp_path) -> None:
    session = _session(tmp_path)
    send_control_message(session["control_socket_path"], "first")
    send_control_message(session["control_socket_path"], "second")
    assert poll_control_inbox(session) == "first"
    assert poll_control_inbox(session) == "second"
    assert poll_control_inbox(session) is None


def test_close_unlinks_socket_file(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    assert path.exists()
    session["_control_server"].close()
    assert not path.exists()


def test_bad_json_line_does_not_kill_the_socket(tmp_path) -> None:
    session = _session(tmp_path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5.0)
    try:
        sock.connect(str(session["control_socket_path"]))
        sock.sendall(b"not json\n")
        reply = json.loads(sock.recv(65536).decode())
        assert reply["ok"] is False
    finally:
        sock.close()
    # The socket (and the accept loop) survived — a fresh connection still works.
    assert send_control_message(session["control_socket_path"], "still alive") == {"ok": True, "id": 1}
    assert poll_control_inbox(session) == "still alive"


def test_poll_control_inbox_disabled_returns_none(tmp_path) -> None:
    specs, tool_dispatch = default_tool_spec()
    session = init_session(
        {"model": "m", "endpoint": "https://api.example.test/v1",
         "tool_specs": specs, "tool_dispatch": tool_dispatch},
        non_interactive=True, strict_cache_proof=False, session_dir=tmp_path / "sess",
    )
    assert session.get("control_socket_enabled") is None
    assert poll_control_inbox(session) is None


def test_unknown_cmd_returns_error(tmp_path) -> None:
    session = _session(tmp_path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5.0)
    try:
        sock.connect(str(session["control_socket_path"]))
        sock.sendall(json.dumps({"cmd": "nope"}).encode() + b"\n")
        reply = json.loads(sock.recv(65536).decode())
        assert reply["ok"] is False
    finally:
        sock.close()


def test_control_socket_path_helper_mirrors_journal_path(tmp_path) -> None:
    from agentknit._control import _control_socket_path

    assert _control_socket_path("m", "sid", tmp_path) == tmp_path / "control.sock"
    default_path = _control_socket_path("owner_model", "sid123")
    assert str(default_path).endswith("owner_model/sid123_control.sock")
    assert default_path == agentknit.LOG_BASE / "owner_model" / "sid123_control.sock"


def test_send_reply_carries_a_distinct_id_per_message(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    first = send_control_message(path, "first")
    second = send_control_message(path, "second")
    assert first["id"] != second["id"]
    assert poll_control_message(session).id == first["id"]
    assert poll_control_message(session).id == second["id"]


def test_poll_control_message_returns_id_message_and_sender(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    send_control_message(path, "from the operator")
    send_control_message(path, "from a peer", sender={"type": "peer", "name": "a1"})
    operator = poll_control_message(session)
    assert operator.id is not None
    assert operator.message == "from the operator"
    assert operator.sender is None
    peer = poll_control_message(session)
    assert peer.message == "from a peer"
    # The wire's "type" is the "kind" run_turn takes.
    assert peer.sender == {"kind": "peer", "name": "a1"}


def test_send_with_an_invalid_sender_is_refused_and_queues_nothing(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    for sender, error in [
        ({"type": "human", "name": "a1"}, "'sender.type' must be one of"),
        ({"type": "peer"}, "'sender.name' must be a string"),
        ("peer", "'sender' must be an object with 'type' and 'name'"),
    ]:
        reply = send_control_message(path, "x", sender=sender)
        assert reply["ok"] is False, sender
        assert reply["error"].startswith(error), sender
    assert _status(path)["pending"] == 0
    assert poll_control_inbox(session) is None


def test_result_reports_the_message_lifecycle(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    message_id = send_control_message(path, "say hello")["id"]
    assert control_result(path, message_id) == {
        "ok": True, "id": message_id, "state": "pending", "error": None}
    taken = poll_control_message(session)
    report_control_result(session, taken.id, "running")
    assert control_result(path, message_id)["state"] == "running"
    report_control_result(session, taken.id, "done")
    assert control_result(path, message_id) == {
        "ok": True, "id": message_id, "state": "done", "error": None}
    # A failed turn carries the error.
    report_control_result(session, taken.id, "failed", "boom")
    assert control_result(path, message_id) == {
        "ok": True, "id": message_id, "state": "failed", "error": "boom"}


def test_result_of_an_unknown_id_is_unknown(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    assert control_result(path, 999) == {"ok": True, "id": 999, "state": "unknown", "error": None}


def test_cancel_drops_a_queued_message(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    session["_busy"] = True
    dropped = send_control_message(path, "never mind")["id"]
    kept = send_control_message(path, "still wanted")["id"]
    assert cancel_control_message(path, dropped) == {"ok": True, "id": dropped, "cancelled": True}
    assert _status(path)["pending"] == 1
    assert control_result(path, dropped)["state"] == "cancelled"
    session["_busy"] = False
    # The cancelled message is skipped, the other one is delivered.
    assert poll_control_inbox(session) == "still wanted"
    assert poll_control_inbox(session) is None
    assert control_result(path, kept)["state"] == "pending"


def test_cancel_of_a_message_already_taken_does_nothing(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    message_id = send_control_message(path, "say hello")["id"]
    taken = poll_control_message(session)
    report_control_result(session, taken.id, "running")
    assert cancel_control_message(path, message_id) == {
        "ok": True, "id": message_id, "cancelled": False}
    assert control_result(path, message_id)["state"] == "running"


def test_cancel_twice_cancels_once(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    message_id = send_control_message(path, "never mind")["id"]
    assert cancel_control_message(path, message_id)["cancelled"] is True
    assert cancel_control_message(path, message_id)["cancelled"] is False


def test_cancel_and_result_reject_a_non_integer_id(tmp_path) -> None:
    session = _session(tmp_path)
    path = session["control_socket_path"]
    for cmd in ("cancel", "result"):
        for bad_id in ("1", 1.5, True, None):
            reply = control_request(path, {"cmd": cmd, "id": bad_id})
            assert reply == {"ok": False, "error": "'id' must be an integer"}, (cmd, bad_id)


def test_status_reports_the_protocol_version(tmp_path) -> None:
    from agentknit._control import PROTOCOL_VERSION
    session = _session(tmp_path)
    assert _status(session["control_socket_path"])["protocol"] == PROTOCOL_VERSION


def test_repl_reports_a_failed_turn_as_failed(tmp_path, monkeypatch) -> None:
    """A turn the engine ends on an error (no exception) is `failed`, not `done`.

    The engine logs most API errors and returns instead of raising; the
    driver must read the error off the result, or `result` says `done` for
    a turn that produced no reply.
    """
    import io
    from contextlib import redirect_stdout

    from test_injected_client import RecordingOpenAI, _stub_completions, _type_lines

    class FailingOpenAI(RecordingOpenAI):
        def _complete(self, model, messages, **kwargs):
            raise RuntimeError("upstream is down")

    _stub_completions(monkeypatch)
    # The REPL waits at its prompt until the control message wakes it; the
    # typed "exit" then ends the session.  While the turn runs, select()
    # reports an idle stdin so the REPL does not read that exit first.
    stdin = _type_lines(monkeypatch, "exit\n")
    typed = _core.select.select
    idle = {"yes": True}

    def _select(rlist, wlist, xlist, timeout=None):
        if idle["yes"]:
            return ([], [], [])
        return typed(rlist, wlist, xlist, timeout)

    monkeypatch.setattr(_core.select, "select", _select)
    monkeypatch.setattr(_core, "REPL_WAKE_POLL_S", 0.01)
    client = FailingOpenAI()
    session_dir = tmp_path / "sess"
    buf = io.StringIO()
    with redirect_stdout(buf):
        thread = threading.Thread(
            target=lambda: run_repl(_schema(), client=client, session_dir=session_dir,
                                    control_socket=True))
        thread.start()
        path = _wait_for_socket(session_dir)
        message_id = send_control_message(path, "say hello")["id"]
        outcome = _await_result(path, message_id)
        # The REPL is back at its prompt: let it read the typed exit.
        idle["yes"] = False
        thread.join(timeout=20)
    assert not thread.is_alive()
    # The socket file is unlinked when the REPL exits: read the outcome
    # before letting the thread end.
    assert outcome == {
        "ok": True, "id": message_id, "state": "failed",
        "error": "API error: upstream is down",
    }
