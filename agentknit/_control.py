"""Unix-domain-socket control plane for an agentknit session.

Lets another process inject a message into a running session's inbox, or
query whether it is busy, without tmux keystrokes or re-parsing the journal
to infer state.

Wire format: newline-delimited JSON, one request per line, one reply per
line.

* ``{"cmd": "send", "message": "...", "sender": {"type": ..., "name": ...}}``
  -> pushes the message onto the session's inbox; replies ``{"ok": true,
  "id": int}``.  *sender* is optional.
* ``{"cmd": "status"}`` -> replies ``{"ok": true, "protocol": int, "busy":
  bool, "pending": int, "session_id": str}`` from in-memory state, no file
  I/O.
* ``{"cmd": "cancel", "id": int}`` -> drops a queued message that nobody
  has taken yet; replies ``{"ok": true, "id": int, "cancelled": bool}``.
* ``{"cmd": "result", "id": int}`` -> reports what became of a message;
  replies ``{"ok": true, "id": int, "state": str, "error": str | null}``.
* ``{"cmd": "stop"}`` -> asks the session to exit; replies ``{"ok": true}``.
  The server only sets a flag: the driver loop (the REPL) sees it at its
  next iteration and leaves through its normal teardown.
* Anything else (bad JSON, unknown ``cmd``) -> ``{"ok": false,
  "error": "..."}``; the connection stays open — one bad line must not kill
  the socket.

``control-protocol.md`` is the reference for the wire format.

Local, unix-socket only: no network exposure, no auth beyond filesystem
permissions (owner-only, ``0600``, mirroring ``~/secrets/*``).
"""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from ._core import Session

#: Version of the control protocol, reported by every ``status`` reply.
#: Bumped when a request or reply changes in a way an old client must notice.
PROTOCOL_VERSION = 1

#: Sender types accepted by ``send``, and the ``kind`` each maps to for
#: :func:`agentknit._core.sender_header`.  ``human`` is not among them: a
#: message with no sender is the operator's own.
SENDER_TYPES = ("supervisor", "launcher", "peer", "hook")


class ControlMessage(NamedTuple):
    """One message taken from a session's control-socket inbox.

    ``id`` is ``None`` for a message queued before ids existed.  ``sender``
    is ``None`` for a message the operator is understood to have written.
    """

    id: "int | None"
    message: str
    sender: "dict[str, str] | None"


def _control_socket_path(model: str, session_id: str,
                          session_dir: "str | Path | None" = None) -> Path:
    """Mirror ``_journal_path``: ``session_dir/control.sock`` when given,
    else ``LOG_BASE/safe_model_name(model)/{session_id}_control.sock``.

    Deferred import of ``._core`` — this module must stay free of a
    module-level dependency on ``_core`` (which imports :class:`ControlServer`
    from here), so ``LOG_BASE``/``safe_model_name`` are pulled in only when
    this function actually runs.
    """
    if session_dir is not None:
        return Path(session_dir) / "control.sock"
    from ._core import LOG_BASE, safe_model_name
    return LOG_BASE / safe_model_name(model) / f"{session_id}_control.sock"


class ControlServer:
    """Binds *socket_path* and serves the control protocol for *session*.

    One daemon accept-loop thread, one daemon thread per connection.  Reads
    ``session["_busy"]``, ``session["_control_inbox"]`` and
    ``session["session_id"]`` live on every request — no state is cached, so
    replies always reflect the session's current condition.

    The server also keeps two small tables of its own, both guarded by
    :attr:`_lock` because connection threads and the driver thread that
    drains the inbox reach them at the same time:

    * ``_cancelled``: ids of queued messages a ``cancel`` removed.  A
      :class:`queue.Queue` cannot drop one item, so the entry stays in the
      queue and is skipped when it reaches its head.
    * ``_results``: the outcome of each message, filled in by the driver
      loop through :meth:`set_result`.  Only the newest
      :data:`RESULT_HISTORY` are kept.
    """

    #: Outcomes kept for ``result`` requests; older ones are forgotten.
    RESULT_HISTORY = 1000

    def __init__(self, socket_path: "str | Path", session: "Session | dict[str, Any]") -> None:
        self._path = Path(socket_path)
        self._session: "dict[str, Any]" = session  # type: ignore[assignment]
        self._lock = threading.Lock()
        self._next_id = 1
        self._cancelled: set[int] = set()
        self._results: "dict[int, dict[str, Any]]" = {}
        self._stop = threading.Event()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.exists():
            self._path.unlink()
        _prune_stale_sockets(self._path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._sock.bind(str(self._path))
            self._path.chmod(0o600)
            self._sock.listen(8)
        except OSError:
            self._sock.close()
            raise
        self._closed = threading.Event()
        self._accept_thread = threading.Thread(
            target=self._accept_loop, daemon=True,
            name=f"control-accept-{self._path.stem}")
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        while not self._closed.is_set():
            try:
                conn, _addr = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve_conn, args=(conn,),
                             daemon=True, name="control-conn").start()

    def _serve_conn(self, conn: socket.socket) -> None:
        with conn:
            buf = b""
            while not self._closed.is_set():
                try:
                    chunk = conn.recv(65536)
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    reply = self._handle_line(line)
                    try:
                        conn.sendall(json.dumps(reply).encode() + b"\n")
                    except OSError:
                        return

    def _handle_line(self, line: bytes) -> "dict[str, Any]":
        try:
            req = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return {"ok": False, "error": f"invalid JSON: {exc}"}
        if not isinstance(req, dict):
            return {"ok": False, "error": "request must be a JSON object"}
        cmd = req.get("cmd")
        if cmd == "send":
            message = req.get("message")
            if not isinstance(message, str):
                return {"ok": False, "error": "'message' must be a string"}
            sender, error = _parse_sender(req.get("sender"))
            if error is not None:
                return {"ok": False, "error": error}
            inbox = self._session.get("_control_inbox")
            if inbox is None:
                # No inbox to queue into: the message would be lost while the
                # reply says otherwise, so refuse it instead.
                return {"ok": False, "error": "control inbox is not available"}
            with self._lock:
                message_id = self._next_id
                self._next_id += 1
                self._results[message_id] = {"state": "pending", "error": None}
                self._forget_old_results()
            inbox.put({"id": message_id, "message": message, "sender": sender})
            return {"ok": True, "id": message_id}
        if cmd == "status":
            inbox = self._session.get("_control_inbox")
            return {
                "ok": True,
                "protocol": PROTOCOL_VERSION,
                "busy": bool(self._session.get("_busy", False)),
                "pending": self.pending(),
                "session_id": self._session.get("session_id"),
            }
        if cmd in ("cancel", "result"):
            raw_id = req.get("id")
            if not isinstance(raw_id, int) or isinstance(raw_id, bool):
                return {"ok": False, "error": "'id' must be an integer"}
            message_id = int(raw_id)
            if cmd == "cancel":
                return {"ok": True, "id": message_id, "cancelled": self.cancel(message_id)}
            return {"ok": True, "id": message_id, **self.result(message_id)}
        if cmd == "stop":
            self._stop.set()
            return {"ok": True}
        return {"ok": False, "error": f"unknown cmd: {cmd!r}"}

    # ── state shared with the driver loop ────────────────────────────────

    def stop_requested(self) -> bool:
        """True once a ``stop`` request asked the session to exit.

        The driver loop polls this between turns and while idle at its
        prompt; a turn that is running is never interrupted.
        """
        return self._stop.is_set()

    def pending(self) -> int:
        """Messages queued and not yet taken, not counting cancelled ones."""
        inbox = self._session.get("_control_inbox")
        if inbox is None:
            return 0
        with self._lock:
            # `inbox` comes out of an untyped dict, so `qsize()` is `Any` to
            # mypy; the subtraction is plain int arithmetic at run time.
            return int(max(0, inbox.qsize() - len(self._cancelled)))

    def is_cancelled(self, message_id: "int | None") -> bool:
        """True when a ``cancel`` removed the still-queued message *message_id*."""
        if message_id is None:
            return False
        with self._lock:
            return message_id in self._cancelled

    def cancel(self, message_id: int) -> bool:
        """Mark the queued message *message_id* cancelled.

        Returns ``True`` when the message was still waiting and will now be
        skipped, ``False`` when it is unknown or was already taken by the
        driver loop (a running or finished turn is not interrupted).
        """
        with self._lock:
            outcome = self._results.get(message_id)
            if outcome is None or outcome["state"] != "pending":
                return False
            outcome["state"] = "cancelled"
            self._cancelled.add(message_id)
            return True

    def result(self, message_id: int) -> "dict[str, Any]":
        """The outcome of message *message_id*: ``state`` and ``error``.

        An id this server never handed out, or one older than
        :data:`RESULT_HISTORY` messages, reports ``state: "unknown"``.
        """
        with self._lock:
            outcome = self._results.get(message_id)
            if outcome is None:
                return {"state": "unknown", "error": None}
            return dict(outcome)

    def set_result(self, message_id: int, state: str, error: "str | None" = None) -> None:
        """Record the outcome of message *message_id*; called by the driver loop.

        *state* is ``running`` when the turn starts, then ``done`` or
        ``failed``.  Forgetting the oldest outcomes keeps the table bounded.
        """
        with self._lock:
            self._results[message_id] = {"state": state, "error": error}
            self._cancelled.discard(message_id)
            self._forget_old_results()

    def _forget_old_results(self) -> None:
        """Drop the oldest outcomes past :data:`RESULT_HISTORY`.

        A message still waiting to run is never dropped: its client must be
        able to ask about it until it has run.  Called with :attr:`_lock`
        held.
        """
        for message_id in list(self._results):
            if len(self._results) <= self.RESULT_HISTORY:
                break
            if self._results[message_id]["state"] == "pending":
                continue
            del self._results[message_id]

    def close(self) -> None:
        """Stop the accept loop and unlink the socket file.

        A dead session must not leave a stale path a client could connect
        to (and hang on, since nothing would ever accept()).
        """
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._sock.close()
        except OSError:
            pass
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass

def _parse_sender(sender: Any) -> "tuple[dict[str, str] | None, str | None]":
    """Validate the ``sender`` field of a ``send`` request.

    Returns the ``{"kind", "name"}`` dict :func:`run_turn` takes, or an error
    string.  ``None`` (the field absent or ``null``) is the operator's own
    message and gives no sender.
    """
    if sender is None:
        return None, None
    if not isinstance(sender, dict):
        return None, "'sender' must be an object with 'type' and 'name'"
    sender_type = sender.get("type")
    if sender_type not in SENDER_TYPES:
        return None, (f"'sender.type' must be one of {', '.join(SENDER_TYPES)}")
    name = sender.get("name")
    if not isinstance(name, str):
        return None, "'sender.name' must be a string"
    return {"kind": sender_type, "name": name}, None


def _prune_stale_sockets(socket_path: Path) -> None:
    """Remove the ``*_control.sock`` files next to *socket_path* that no
    process serves.

    A session that crashed or was killed leaves its socket file behind, and
    a client that connects to one gets ``ConnectionRefusedError``. The next
    session that binds in the same directory removes them, so a client
    looking for a session's socket does not find a dead one first.

    A socket is stale when a connection attempt is refused. Any other
    outcome (a server answers, a timeout, a permission error) leaves the
    file alone: that is not proof that nobody serves it. Never raises.
    """
    directory = socket_path.parent
    try:
        candidates = sorted(directory.glob("*_control.sock"))
    except OSError:
        return
    for candidate in candidates:
        if candidate == socket_path:
            continue
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            probe.connect(str(candidate))
        except ConnectionRefusedError:
            try:
                candidate.unlink()
            except OSError:
                pass
        except OSError:
            pass
        finally:
            probe.close()


def _control_request(socket_path: "str | Path", request: "dict[str, Any]", *,
                      timeout: float) -> "dict[str, Any]":
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(socket_path))
        sock.sendall(json.dumps(request).encode() + b"\n")
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
        line = buf.split(b"\n", 1)[0]
        result: "dict[str, Any]" = json.loads(line.decode("utf-8"))
        return result
    finally:
        sock.close()


def control_request(socket_path: "str | Path", request: "dict[str, Any]", *,
                    timeout: float = 5.0) -> "dict[str, Any]":
    """Connect to *socket_path*, send one *request* and return the reply.

    The client half of the control protocol, for any request.  The reply is
    returned as is, error replies included: check ``reply["ok"]``.
    """
    return _control_request(socket_path, request, timeout=timeout)


def send_control_message(socket_path: "str | Path", message: str, *,
                          sender: "dict[str, str] | None" = None,
                          timeout: float = 5.0) -> "dict[str, Any]":
    """Connect to *socket_path*, send *message*, and return the reply.

    The reply carries the message's ``id`` (``{"ok": True, "id": 7}``), which
    ``cancel_control_message`` and ``control_result`` take back.

    *sender* names who wrote the message when it is not the operator:
    ``{"type": "supervisor", "name": "kimi-k3"}`` with ``type`` one of
    :data:`SENDER_TYPES`.  The model then reads a header saying so above the
    message; without it the message reaches the model as if typed by the
    operator.
    """
    request: "dict[str, Any]" = {"cmd": "send", "message": message}
    if sender is not None:
        request["sender"] = sender
    return _control_request(socket_path, request, timeout=timeout)


def cancel_control_message(socket_path: "str | Path", message_id: int, *,
                           timeout: float = 5.0) -> "dict[str, Any]":
    """Ask the session to drop the queued message *message_id*.

    The reply is ``{"ok": True, "id": ..., "cancelled": bool}``: ``True``
    only when the message was still waiting to run.
    """
    return _control_request(socket_path, {"cmd": "cancel", "id": message_id},
                            timeout=timeout)


def control_result(socket_path: "str | Path", message_id: int, *,
                   timeout: float = 5.0) -> "dict[str, Any]":
    """Ask what became of the message *message_id*.

    The reply is ``{"ok": True, "id": ..., "state": ..., "error": ...}`` with
    ``state`` one of ``pending``, ``running``, ``done``, ``failed``,
    ``cancelled`` or ``unknown``.
    """
    return _control_request(socket_path, {"cmd": "result", "id": message_id},
                            timeout=timeout)
