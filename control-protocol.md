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
| Requests | `send`, `status`, `cancel`, `result`, `stop` |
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

The `Resume:` line a session prints when it ends is built for the way that
session ran: it ends with `--control-socket` when the session had the
socket, so following the line gives the resumed session a socket again.

Once enabled, the session carries:

| Key on the session | Kind | Meaning |
|---|---|---|
| `control_socket_enabled` | `bool` | The socket is on |
| `control_socket_path` | `Path` | Where it is bound |
| `_control_inbox` | `queue.Queue[dict]` | Runtime only: pending messages, FIFO; each holds `id`, `message` and `sender` |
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

When a session binds its socket, the other `*_control.sock` files of the
same directory that no process serves (a connection to them is refused) are
removed too: they were left by sessions that crashed or were killed. A
socket that answers, or that cannot be reached for another reason, is left
alone.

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
| `sender` | object or `null`, optional | Who wrote the message when it is not the operator; see below |

Reply on success:

```json
{"ok": true, "id": 7}
```

| Field | Type | Meaning |
|---|---|---|
| `ok` | `bool` | `true`: the message is queued |
| `id` | `int` | The message's id, for `cancel` and `result` |

The message is appended to the session's in-memory inbox. `{"ok": true}`
means *queued*, not *delivered to the model* and not *started*: see
[Delivery](#delivery).

Ids start at `1` and increase by one for each message the server accepts.
They are not reused within one server, and a restarted session starts again
at `1`.

#### `sender`

Without `sender`, the message reaches the model as if the operator had
typed it. With it, the model reads a line above the message saying who
wrote it:

```json
{"cmd": "send", "message": "status?", "sender": {"type": "supervisor", "name": "kimi-k3"}}
```

| Field | Type | Meaning |
|---|---|---|
| `sender.type` | string | One of `supervisor`, `launcher`, `peer`, `hook` |
| `sender.name` | string | A name for the sender, used in the header |

| `type` | Header the model reads |
|---|---|
| `supervisor` | `[supervisor <name>, answering in the operator's place; not typed by the operator]` |
| `launcher` | `[launcher <name>; not typed by the operator]` |
| `peer` | `[agent session <name>; not typed by the operator]` |
| `hook` | `[<name>, automated; not typed by the operator]` |

`human` is not an accepted `type`: a message from the operator is sent
without `sender`. A `sender` that is not an object with a valid `type` and
a string `name` is refused and nothing is queued.

### `status`

Reports the session's state. It changes nothing.

Request:

```json
{"cmd": "status"}
```

Reply:

```json
{"ok": true, "protocol": 1, "busy": false, "pending": 0, "session_id": "3762aa54ac3d"}
```

| Field | Type | Meaning |
|---|---|---|
| `ok` | `bool` | Always `true` for `status` |
| `protocol` | `int` | The protocol version the server speaks; currently `1` |
| `busy` | `bool` | A turn (`run_turn`) is running |
| `pending` | `int` | Messages queued and not yet taken from the inbox, not counting cancelled ones |
| `session_id` | string | The session the socket serves |

`busy` and `pending` are read from the session's memory on each request;
nothing is cached and no file is read.

The version is `1` for the protocol with `send`, `status`, `cancel`,
`result` and `stop`. A server that predates versions replies without
`protocol`: a client should treat a missing `protocol` as older than `1`
and use `send` and `status` only. The version changes when a request or a
reply changes in a way an old client must notice. `stop` was added to
version `1` without a new version: a client that sends `stop` to a server
of the first releases of version `1` gets
`{"ok": false, "error": "unknown cmd: 'stop'"}` and must take that answer
as "this server cannot be stopped through the socket".

### `cancel`

Drops a message that is still waiting in the inbox. It changes nothing
else.

Request:

```json
{"cmd": "cancel", "id": 7}
```

| Field | Type | Meaning |
|---|---|---|
| `cmd` | string | Must be `"cancel"` |
| `id` | `int` | The id from a `send` reply |

Reply:

```json
{"ok": true, "id": 7, "cancelled": true}
```

| Field | Type | Meaning |
|---|---|---|
| `cancelled` | `bool` | `true`: the message was waiting and will not run |

`cancelled` is `false` when the message was already taken from the inbox,
whatever became of it since, or when the id is unknown. A turn that is
running is never interrupted and a message that ran is not undone.

A cancelled message is skipped when its turn would have come, so the
messages behind it are delivered sooner. Its `result` is `cancelled`.

### `result`

Reports what became of a message. It changes nothing.

Request:

```json
{"cmd": "result", "id": 7}
```

Reply:

```json
{"ok": true, "id": 7, "state": "done", "error": null}
```

| Field | Type | Meaning |
|---|---|---|
| `state` | string | One of the states below |
| `error` | string or `null` | Why the turn failed, when `state` is `failed` |

| `state` | Meaning |
|---|---|
| `pending` | Queued, not yet taken from the inbox |
| `running` | The turn that runs the message has started |
| `done` | The turn ended without error |
| `failed` | The turn ended on an error or was interrupted; `error` says which. An error the engine handles itself (API error, rate limit, content filter, context overflow, token budget, loop, missing cache proof) counts |
| `cancelled` | Removed by `cancel` before it ran |
| `unknown` | The server never accepted this id, or no longer remembers it |

`done` means the turn ended without error, not that the model did what the
message asked: the reply itself is in the session's messages.

The server keeps the outcome of the last 1000 messages that finished
running or were cancelled. The outcome of a message still waiting is never
dropped. An older id reports `unknown`.

### `stop`

Asks the session to exit. The server answers at once and only sets a flag.

Request:

```json
{"cmd": "stop"}
```

| Field | Type | Meaning |
|---|---|---|
| `cmd` | string | Must be `"stop"` |

Reply:

```json
{"ok": true}
```

| Field | Type | Meaning |
|---|---|
| `ok` | `bool` | Always `true` for `stop` |

`{"ok": true}` means *the session was asked to exit*, not *it has exited*:
the client learns that the process is gone when a connection to the socket
is refused.

The session's driver loop polls the flag. The interactive REPL checks it
before each prompt and four times a second while it waits at the prompt,
then exits as `exit` does: the snapshot is saved, the `session_end` record
is written, the socket file is removed and the `Resume:` line is printed.
A turn that is running is never interrupted: the REPL exits once that turn
is over, without running the messages still queued.

A driver loop that does not poll the flag (a custom loop, `run_async_repl`,
a one-shot task) is not stopped by `stop`: the request is answered and
nothing happens. Such a loop reads the flag with
`session["_control_server"].stop_requested()`.

A second `stop` is answered the same way. `status` keeps answering until
the session has exited.

### Errors

A request that cannot be served gets a reply with `ok` set to `false`:

```json
{"ok": false, "error": "unknown cmd: 'halt'"}
```

| Situation | `error` |
|---|---|
| The line is not valid JSON | `invalid JSON: <detail>` |
| The line is not valid UTF-8 | `invalid JSON: <detail>` |
| The JSON value is not an object | `request must be a JSON object` |
| `cmd` is missing or unknown | `unknown cmd: <repr of the value>` |
| `send` without a string `message` | `'message' must be a string` |
| `send` with a `sender` that is not an object | `'sender' must be an object with 'type' and 'name'` |
| `send` with a `sender.type` that is not one of the four types | `'sender.type' must be one of supervisor, launcher, peer, hook` |
| `send` with a `sender.name` that is not a string | `'sender.name' must be a string` |
| `cancel` or `result` without an integer `id` | `'id' must be an integer` |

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
turn's task, under its sender header when it has one, and is echoed on the
terminal as `[control] <message>`. The REPL reports each message's outcome,
so `result` follows it from `pending` to `done` or `failed`.

`agentknit-tui` (a separate package) starts its session with the control
socket on, unless the socket cannot be bound, and polls the inbox twice a
second while idle and again at the end of each turn. It runs a message
under its sender header and reports its outcome as the REPL does.

A custom driver loop drains the inbox itself:

```python
from agentknit import poll_control_message, report_control_result, run_turn

message = poll_control_message(session)   # oldest queued message, or None
if message is not None:
    report_control_result(session, message.id, "running")
    try:
        result = run_turn(client, model, session, message.message, sender=message.sender)
    except Exception as error:
        report_control_result(session, message.id, "failed", str(error))
    else:
        # The engine handles most errors itself: the result carries the error.
        if result.error:
            report_control_result(session, message.id, "failed", result.error)
        else:
            report_control_result(session, message.id, "done")
```

`poll_control_message` returns the oldest queued message and removes it
from the inbox, or `None` when the inbox is empty or the socket is
disabled. It never blocks. The message it returns has three fields:

| Field | Meaning |
|---|---|
| `id` | The message's id, to pass to `report_control_result` |
| `message` | The text, used as the turn's task |
| `sender` | `None`, or `{"kind": ..., "name": ...}` to pass to `run_turn(sender=)` |

A message removed by `cancel` while it waited is skipped by
`poll_control_message`, and its outcome is recorded as `cancelled` without
the caller doing anything.

A driver loop that reports outcomes lets a client follow its message with
`result`. One that does not leaves the outcome at `pending` for the client,
even after the turn ran.

`poll_control_inbox(session)` is the older reader: it returns the message
text alone and drops the id and the sender, so the model gets no header and
no outcome can be reported. It still works.

Messages are delivered in the order they were queued. A message taken from
the inbox is gone: if the turn that runs it fails, or the process dies
before it runs, the message is not put back and is not recoverable.

A control message is not a side question: it does not reach the model while
a turn is running, and it cannot interrupt a turn.

## Client

Each helper opens the socket, sends one request and returns the reply as a
dict. Each raises `OSError` (`ConnectionRefusedError`,
`FileNotFoundError`, `PermissionError`, `socket.timeout`) when no server
answers; an error reply from the server is returned as is, so check `ok`.

| Helper | Request |
|---|---|
| `send_control_message(socket_path, message, sender=None, timeout=5.0)` | `send` |
| `cancel_control_message(socket_path, message_id, timeout=5.0)` | `cancel` |
| `control_result(socket_path, message_id, timeout=5.0)` | `result` |
| `control_request(socket_path, request, timeout=5.0)` | Any request, given as a dict |

```python
from agentknit import control_request, control_result, send_control_message

path = "~/.local/share/agent_probe/m/m_123_control.sock"
assert control_request(path, {"cmd": "status"})["protocol"] == 1
message_id = send_control_message(path, "say hello")["id"]
send_control_message(path, "status?", sender={"type": "peer", "name": "a1"})["id"]
assert control_result(path, message_id)["state"] in ("pending", "running", "done")
```

`send_control_message` takes the sender as on the wire, with `type` and
`name`.

## Lifecycle

| Event | Effect on the socket |
|---|---|
| `init_session(control_socket=True)` | The socket file is created and the server thread starts; stale `*_control.sock` files of the same directory are removed |
| REPL exits normally (`exit`, `quit`, `q`, Ctrl-D) | The socket file is removed |
| `stop` request, session driven by the interactive REPL | The session exits as above; the socket file is removed |
| One-shot task or stdin task finishes | The socket file is removed |
| `ControlServer.close()` | The socket file is removed |
| The process crashes or is killed | The socket file stays, with no server behind it, until a session next binds a socket in the same directory |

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

* `result` reports whether the turn ended in an error, not whether the
  model did what the message asked.
* `cancel` removes a message that has not started; it cannot interrupt a
  running turn, and queued messages cannot be reordered.
* `stop` ends the session only when its driver loop polls the flag: the
  interactive REPL does, a custom loop or `run_async_repl` does not. It
  never interrupts a running turn.
* A sender is a declared name, not an authenticated identity: any process
  that can open the socket may name any sender.
* No size limit on `message` beyond what one line can hold.
* No delivery guarantee across a restart of the session: a message that has
  not run when the process ends is lost, and its id means nothing to the
  restarted session.
* A server that predates version 1 answers `send` without `id` and does not
  know `cancel` or `result`. A server of the first releases of version 1
  answers `stop` with `{"ok": false, "error": "unknown cmd: 'stop'"}`.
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
