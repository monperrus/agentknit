# Control socket protocol

The control socket lets another process on the same machine send a message
to a running agentknit session and ask whether it is busy, without tmux
keystrokes and without re-parsing the session journal.

This document is the reference for the protocol. The implementation is
[`agentknit/_control.py`](agentknit/_control.py); its module docstring and
the "Control Socket" section of the [README](README.md#control-socket) are
summaries of what is defined here. When they disagree, this document and the
code are corrected together.

## Summary

| Property | Value |
|---|---|
| Transport | Unix domain socket, `SOCK_STREAM` (`AF_UNIX`) |
| Address | `<session_dir>/control.sock`, or `~/.local/share/agent_probe/<model>/<session_id>_control.sock` |
| Encoding | One JSON object per line, UTF-8, terminated by `\n` |
| Requests | `send`, `status` |
| Direction | A client sends a request line; the server answers one reply line |
| Authentication | None: filesystem permissions on the socket file (`0600`) |
| Network | None: the socket is never exposed on a network interface |
| Durability | None: messages live in process memory and are lost when the process ends |
| Opt-in | Off unless the session is started with `control_socket=True` / `--control-socket` |

## Enabling the socket

The socket is off by default: a session started without it runs no control
thread and creates no socket file.

| Interface | How to enable |
|---|---|
| SDK, `init_session` | `init_session(schema, ..., control_socket=True)` |
| SDK, `run_repl` | `run_repl(schema, control_socket=True)` |
| CLI | `agentknit <model> --control-socket` |

`run_task` and `run_async_repl` take no `control_socket` argument and never
open a socket.

A session resumed with `--session <id>` (or `resumed_from=<id>`) does not
inherit the setting from the session it resumes: the socket is enabled only
when `control_socket=True` is passed again. A session dict passed back into
`init_session(session=...)` is the exception: a live control server it still
holds is closed first, then the argument decides.

Once enabled, the session carries:

| Key on the session | Kind | Meaning |
|---|---|---|
| `control_socket_enabled` | `bool` | The socket is on |
| `control_socket_path` | `Path` | Where it is bound |
| `_control_inbox` | `queue.Queue[str]` | Runtime only: pending messages, FIFO |
| `_control_server` | `ControlServer` | Runtime only: the server |
| `_busy` | `bool` | Runtime only: a turn is running |

The two runtime keys are never saved in a session snapshot.

## Socket path

The path depends on whether the session was given a `session_dir`:

```
<session_dir>/control.sock                                          # session_dir given
~/.local/share/agent_probe/<safe_model_name>/<session_id>_control.sock  # otherwise
```

`safe_model_name` replaces every `/` and `:` in the model name with `_`
(`qwen/qwen3` becomes `qwen_qwen3`). `~` is the home directory of the user
running the session.

A client that knows the session id but not the model finds the socket by
matching `*/<session_id>_control.sock` under `~/.local/share/agent_probe/`.

The socket file is created with mode `0600`. A file already at the path is
removed before the socket is bound, so a new session with the same path
takes over the path from a stale one.

## Wire format

Every request is one line: a JSON object encoded in UTF-8 and terminated by
`\n`. Every reply is one line in the same format. A connection may carry
several requests in sequence; each one is answered before the next is read.

Blank lines are ignored: a blank line gets no reply. A client that sends
one and then waits for a reply waits until its own timeout.

### `send`

Queues a message for the session.

Request:

```json
{"cmd": "send", "message": "say hello"}
```

| Field | Type | Meaning |
|---|---|---|
| `cmd` | string | Must be `"send"` |
| `message` | string | The message, used verbatim as a turn's task |

Reply on success:

```json
{"ok": true}
```

The message is appended to the session's in-memory inbox. `{"ok": true}`
means *queued*, not *delivered to the model* and not *started*: see
[Delivery](#delivery).

### `status`

Reports the session's state. It changes nothing.

Request:

```json
{"cmd": "status"}
```

Reply:

```json
{"ok": true, "busy": false, "pending": 0, "session_id": "3762aa54ac3d"}
```

| Field | Type | Meaning |
|---|---|---|
| `ok` | `bool` | Always `true` for `status` |
| `busy` | `bool` | A turn (`run_turn`) is running |
| `pending` | `int` | Messages queued and not yet taken from the inbox |
| `session_id` | string | The session the socket serves |

`busy` and `pending` are read from the session's memory on each request;
nothing is cached and no file is read.

### Errors

A request that cannot be served gets a reply with `ok` set to `false`:

```json
{"ok": false, "error": "unknown cmd: 'stop'"}
```

| Situation | `error` |
|---|---|
| The line is not valid JSON | `invalid JSON: <detail>` |
| The line is not valid UTF-8 | `invalid JSON: <detail>` |
| The JSON value is not an object | `request must be a JSON object` |
| `cmd` is missing or unknown | `unknown cmd: <repr of the value>` |
| `send` without a string `message` | `'message' must be a string` |

The connection stays open after an error: the client may send another
request on it.

## Delivery

`send` only queues. A message reaches the model when the session's driver
loop takes it from the inbox and runs it as a turn.

| Session state when the message is queued | When it runs |
|---|---|
| Idle at the prompt of the interactive REPL | Within about a quarter of a second, as the next turn |
| Idle in `agentknit-tui` | Within about half a second, as the next turn |
| Busy in a turn | After the current turn ends, as the next turn |
| Started with a task, or with a piped stdin task | Never: the process runs that one task and exits |
| Driven by `run_async_repl` or a custom loop that does not poll | Never, unless the loop polls the inbox |

The interactive REPL (`run_repl`, the default mode of the `agentknit` CLI)
is the reference consumer. It polls the inbox before each prompt and, while
idle at the prompt, four times a second; a message found is run as that
turn's task, exactly as if it had been typed, and is echoed on the terminal
as `[control] <message>`.

`agentknit-tui` (a separate package) starts its session with the control
socket on, unless the socket cannot be bound, and polls the inbox twice a
second while idle and again at the end of each turn.

A custom driver loop drains the inbox itself:

```python
from agentknit import poll_control_inbox

message = poll_control_inbox(session)   # oldest queued message, or None
if message is not None:
    run_turn(client, model, session, message)
```

`poll_control_inbox` returns the oldest queued message and removes it from
the inbox, or `None` when the inbox is empty or the socket is disabled. It
never blocks.

Messages are delivered in the order they were queued. A message taken from
the inbox is gone: if the turn that runs it fails, or the process dies
before it runs, the message is not put back and is not recoverable.

A control message is not a side question: it does not reach the model while
a turn is running, and it cannot interrupt a turn.

## Client

`agentknit.send_control_message(socket_path, message, timeout=5.0)` connects,
sends one `send` request and returns the reply as a dict. It raises
`OSError` (`ConnectionRefusedError`, `FileNotFoundError`, `PermissionError`,
`socket.timeout`) when no server answers; it does not return an error reply
in that case.

```python
from agentknit import send_control_message

reply = send_control_message("~/.local/share/agent_probe/m/m_123_control.sock", "say hello")
assert reply == {"ok": True}
```

There is no client helper for `status`: open the socket and write the
request line as the tests do ([`test_control_socket.py`](test_control_socket.py)).

## Lifecycle

| Event | Effect on the socket |
|---|---|
| `init_session(control_socket=True)` | The socket file is created and the server thread starts |
| REPL exits normally (`exit`, `quit`, `q`, Ctrl-D) | The socket file is removed |
| One-shot task or stdin task finishes | The socket file is removed |
| `ControlServer.close()` | The socket file is removed |
| The process crashes or is killed | The socket file stays, with no server behind it |

A socket file that remains after a crash is stale. A client that connects
to it gets `ConnectionRefusedError`; one that finds it later should treat
the file as proof of nothing and resume the session instead.

## Security

* The socket is reachable only by processes that can open the socket file,
  which means the same user account (mode `0600`), on the same machine.
* There is no authentication and no authorisation beyond that: any process
  of the same user can queue a message and read the status.
* A queued message runs as a turn with the session's full tool set, so the
  socket grants everything the session's user can do.
* The socket is never bound on a network interface.

## Limits

* No acknowledgement of delivery: `status` shows `pending` going down, but
  nothing reports whether the turn succeeded.
* No way to cancel, interrupt or reorder a queued message.
* No sender identity: a control message reaches the model without a sender
  header, as if the operator had typed it.
* No size limit on `message` beyond what one line can hold.
* No protocol version: a client cannot ask which requests the server knows.
* No delivery guarantee across a restart of the session.
* `busy` reflects `run_turn` only: a side question (`side_query`) running
  does not set it.

## Other ways to reach a session

| Need | Use |
|---|---|
| A message that must survive the session being restarted | `wake add --then agentknit:<session_id>`: delivered through the control socket while one is open, else by resuming the session headless |
| A message from another agent, with a reply route and a sender the model can see | `agent-inbox post <topic> "text"` to a TUI started with `--inbox <topic>` |
| The session's id, model and process id from inside a tool's shell | `AGENTKNIT_SESSION_ID`, `AGENTKNIT_MODEL`, `AGENTKNIT_PID` |

`wake` and `agent-inbox` are separate tools, not part of agentknit; see
their own `--help`.
