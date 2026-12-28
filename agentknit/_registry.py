"""Live-session registry: one ``<pid>.json`` per running session that can be reached.

The same contract as Claude Code's ``~/.claude/sessions/<pid>.json``: the file
exists while the process runs and is removed when it exits normally, so a file
whose pid is dead (or reused: compare ``procStart``) names a session that a
crash or power loss killed. Readers: ``recover-agent-sessions`` (reopens them),
fleet census tools (pid -> session id, which the process arguments only carry
on a resume).

    $AGENTKNIT_STATE_HOME/sessions/<pid>.json   (default ~/.local/state/agentknit)
    {"pid", "procStart", "sessionId", "model", "cwd", "argv", "startedAt",
     "journal", "controlSocket", "nonInteractive"}

``journal`` is the path of the session's write-ahead journal, ``/dev/null`` for
a session that has none (``--no-durable`` and no ``session_dir``).
``controlSocket`` is the path of its control socket, written only while the
session has one: a reader that finds it absent treats it as none (an older
agentknit writes neither key).

A session run from a terminal is registered. A headless one (``non_interactive``)
only when it has a control socket: a long-lived agent that other programs find
here to send it messages. Its record carries ``nonInteractive: true``, a key
absent from the others, so that a reader that reopens sessions can start it again
the same way or leave it. A headless session without a control socket ends by
itself and nobody can reach it: it is not registered.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_registered: Path | None = None


def sessions_dir() -> Path:
    base = os.environ.get("AGENTKNIT_STATE_HOME") or str(Path.home() / ".local" / "state" / "agentknit")
    return Path(base) / "sessions"


def proc_start(pid: int) -> str | None:
    """Field 22 of /proc/PID/stat (start time in clock ticks): tells a reused pid apart. None off Linux."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


def prune_dead() -> int:
    """Remove the records whose process is gone; returns how many.

    A record outlives its session when the process crashes, is killed or
    loses power: only a normal exit removes it. Such a record is proof that
    the session is no longer running, so the next session that starts
    removes it, and the readers of the registry (``recover-agent-sessions``,
    fleet census tools) stop listing a session that is gone.

    A record is dead when its pid has no process, or has one that started at
    another time (a reused pid). A record with no ``procStart``, or one that
    cannot be read, is not proof of anything and is left alone. Never raises.
    """
    removed = 0
    try:
        records = sorted(sessions_dir().glob("*.json"))
    except OSError:
        return 0
    for path in records:
        try:
            rec = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or not rec.get("procStart"):
            continue
        pid = rec.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            continue
        if proc_start(pid) == str(rec["procStart"]):
            continue  # the process still runs: a live session
        try:
            path.unlink()
        except OSError:
            continue
        removed += 1
    return removed


def register(session: Any) -> Path | None:
    """Write (or rewrite, when this process starts another session) the record of *session*.

    First removes the records of sessions whose process is gone
    (:func:`prune_dead`). Never raises: the registry must not get in a
    session's way."""
    global _registered
    headless = bool(session.get("non_interactive"))
    if (headless and not session.get("control_socket_enabled")) or not session.get("session_id"):
        return None
    prune_dead()
    pid = os.getpid()
    path = sessions_dir() / f"{pid}.json"
    rec = {"pid": pid, "procStart": proc_start(pid), "sessionId": session["session_id"],
           "model": session.get("model"), "cwd": os.getcwd(), "argv": list(sys.argv),
           "startedAt": int(time.time() * 1000),
           # The files a reader needs to reach the session, exact whatever the
           # session_dir: a reader cannot derive them from the session id.
           "journal": str(journal.path) if (journal := session.get("_journal")) else "/dev/null"}
    if session.get("control_socket_enabled"):
        rec["controlSocket"] = str(session["control_socket_path"])
    if headless:
        rec["nonInteractive"] = True
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, path)
    except OSError:
        return None
    if _registered is None:
        atexit.register(unregister)
    _registered = path
    return path


def unregister() -> None:
    global _registered
    if _registered is not None:
        try:
            _registered.unlink()
        except OSError:
            pass
        _registered = None
