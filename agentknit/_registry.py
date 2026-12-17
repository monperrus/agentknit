"""Live-session registry: one ``<pid>.json`` per running interactive session.

The same contract as Claude Code's ``~/.claude/sessions/<pid>.json``: the file
exists while the process runs and is removed when it exits normally, so a file
whose pid is dead (or reused: compare ``procStart``) names a session that a
crash or power loss killed. Readers: ``recover-agent-sessions`` (reopens them),
fleet census tools (pid -> session id, which the process arguments only carry
on a resume).

    $AGENTKNIT_STATE_HOME/sessions/<pid>.json   (default ~/.local/state/agentknit)
    {"pid", "procStart", "sessionId", "model", "cwd", "argv", "startedAt"}

Headless sessions (``non_interactive``) are not registered: nothing reopens them.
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


def register(session: Any) -> Path | None:
    """Write (or rewrite, when this process starts another session) the record of *session*.

    Never raises: the registry must not get in a session's way."""
    global _registered
    if session.get("non_interactive") or not session.get("session_id"):
        return None
    pid = os.getpid()
    path = sessions_dir() / f"{pid}.json"
    rec = {"pid": pid, "procStart": proc_start(pid), "sessionId": session["session_id"],
           "model": session.get("model"), "cwd": os.getcwd(), "argv": list(sys.argv),
           "startedAt": int(time.time() * 1000)}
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
