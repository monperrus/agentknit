"""A detected loop restarts the same turn from a handoff prompt in a clear context."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any

import pytest

import agentknit
from agentknit import CancelToken, init_session, run_turn
from agentknit._journal import replay_journal
from agentknit.openai_compat import wire_messages

TASK = "fix the {parser} bug"
EVENTS = ("loop_detected", "loop_handoff_started", "loop_handoff", "loop_handoff_failed")


def _text(text: str | None, usage: Any = None) -> Any:
    return NS(choices=[NS(message=NS(content=text, tool_calls=None))], usage=usage)


def _stuck(structured: bool) -> Any:
    if not structured:
        return _text(json.dumps({"name": "read_file", "arguments": {"path": "a"}}))
    call = NS(id="c", type="function", custom_input=None,
              function=NS(name="read_file", arguments='{"path": "a"}'))
    return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))], usage=None)


class _Client:
    """Repeats one tool call; answers a handoff request with the next of *handoffs*.

    After *loops* handoffs it finishes the task.
    """

    def __init__(self, handoffs: list[Any], structured: bool = True) -> None:
        self.handoffs = list(handoffs)
        self.loops = len(handoffs)
        self.structured = structured
        self.requests: list[dict[str, Any]] = []
        self.handoff_requests: list[dict[str, Any]] = []
        self.on_handoff: Any = None
        self.chat = NS(completions=NS(create=self._create))
        self.base_url = NS(host="example.test")

    def _create(self, **kwargs: Any) -> Any:
        kwargs = {**kwargs, "messages": [dict(m) for m in kwargs["messages"]]}
        self.requests.append(kwargs)
        assert len(self.requests) < 40, "the turn does not end"
        if "about to be cleared" in str(kwargs["messages"][-1].get("content")):
            self.handoff_requests.append(kwargs)
            if self.on_handoff:
                self.on_handoff()
            answer = self.handoffs.pop(0) if self.handoffs else "again"
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, NS) else _text(answer)
        if len(self.handoff_requests) >= self.loops:
            return _text("done")
        return _stuck(self.structured)


def _session(tmp_path: Any, spec: dict[str, Any] | None = None, **overrides: Any) -> Any:
    specs, dispatch = agentknit.default_tool_spec()

    def probe(path: str = "") -> tuple[str, dict[str, Any]]:
        return "same", {"result": "ok"}

    dispatch["read_file"]["python_function"] = probe
    return init_session({"model": "m", "endpoint": "https://example.test/v1",
                         "tool_specs": specs, "tool_dispatch": dispatch, **(spec or {})},
                        non_interactive=True, strict_cache_proof=False,
                        session_dir=tmp_path / "session", **overrides)


def _record(session: Any) -> list[tuple[str, dict[str, Any]]]:
    seen: list[tuple[str, dict[str, Any]]] = []
    for kind in EVENTS:
        agentknit.subscribe(session, kind, lambda k, data: seen.append((k, data)))
    return seen


@pytest.mark.parametrize("structured", [True, False])
def test_loop_restarts_the_turn_in_a_clear_context(tmp_path: Any, structured: bool) -> None:
    session = _session(tmp_path)
    session["structured"] = structured
    seen = _record(session)
    client = _Client(["HANDOFF {x}: grep instead"], structured)

    result = run_turn(client, "m", session, TASK)

    assert result.final_reply == "done"
    assert result.error is None
    assert [k for k, _ in seen] == ["loop_detected", "loop_handoff_started", "loop_handoff"]
    assert len(client.requests) == 3 + 1 + 1
    # The handoff is asked with the whole looping history in view.
    assert "Loop detected" in str(client.handoff_requests[0]["messages"])
    # The next request holds the system prompt and one user message, no more.
    after = client.requests[-1]["messages"]
    assert [m["role"] for m in after] == ["system", "user"]
    assert TASK in after[1]["content"]
    assert "HANDOFF {x}: grep instead" in after[1]["content"]
    assert result.messages is session["messages"]


def test_no_private_key_reaches_the_provider(tmp_path: Any) -> None:
    session = _session(tmp_path)
    client = _Client(["h"])
    run_turn(client, "m", session, TASK)
    assert any(m.get("loop_handoff") for m in session["messages"])
    assert not any("loop_handoff" in m for r in client.requests for m in r["messages"])
    assert not any("loop_handoff" in m for m in wire_messages(session["messages"]))


def test_console_shows_the_loop_error_and_the_restart(
        tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    run_turn(_Client(["my handoff"]), "m", _session(tmp_path), TASK)
    out = capsys.readouterr().out
    order = [out.index(text) for text in
             ("⛔ Loop detected: 3 consecutive", "asking for a handoff prompt",
              "context cleared", "my handoff", "done")]
    assert order == sorted(order)


def test_restarts_are_bounded_and_the_last_loop_ends_the_turn(tmp_path: Any) -> None:
    session = _session(tmp_path)
    seen = _record(session)
    client = _Client(["one", "two", "three"])
    result = run_turn(client, "m", session, TASK)
    assert "Loop detected" in str(result.final_reply)
    assert "Loop detected" in str(result.error)
    assert len(client.handoff_requests) == 2
    assert [k for k, _ in seen].count("loop_detected") == 3
    assert seen[-1][0] == "loop_handoff_failed"


@pytest.mark.parametrize("answer", ["", None, RuntimeError("503")])
def test_no_handoff_prompt_ends_the_turn_on_the_loop_error(tmp_path: Any, answer: Any) -> None:
    session = _session(tmp_path)
    seen = _record(session)
    result = run_turn(_Client([answer if isinstance(answer, Exception) else _text(answer)]),
                      "m", session, TASK)
    assert "Loop detected" in str(result.error)
    assert seen[-1][0] == "loop_handoff_failed"
    # Nothing was cleared.
    assert any(m.get("role") == "tool" for m in session["messages"])


def test_disabled_ends_the_turn_without_a_handoff_request(tmp_path: Any) -> None:
    client = _Client(["h"])
    result = run_turn(client, "m", _session(tmp_path, loop_handoff_enabled=False), TASK)
    assert "Loop detected" in str(result.error)
    assert len(client.requests) == 3


def test_handoff_usage_is_counted(tmp_path: Any) -> None:
    usage = NS(prompt_tokens=100, completion_tokens=7, total_tokens=107, cached_tokens=90,
               cache_creation_tokens=0, reasoning_tokens=0)
    session = _session(tmp_path)
    run_turn(_Client([_text("h", usage)]), "m", session, TASK)
    assert session["usage_totals"]["total"] == 107


def test_cancel_during_the_handoff_request_interrupts(tmp_path: Any) -> None:
    client, cancel = _Client(["h"]), CancelToken()
    client.on_handoff = cancel.cancel
    with pytest.raises(KeyboardInterrupt):
        run_turn(client, "m", _session(tmp_path), TASK, cancel=cancel)


def test_journal_replays_the_cleared_context(tmp_path: Any) -> None:
    session = _session(tmp_path)
    run_turn(_Client(["h"]), "m", session, TASK)
    path = tmp_path / "session" / "journal.jsonl"
    replayed = [m["role"] for m in replay_journal(path).messages if m["role"] != "system"]
    assert replayed == ["user", "assistant"]


def test_configuration(tmp_path: Any) -> None:
    default = _session(tmp_path / "a")
    assert default["loop_handoff_enabled"] is True
    assert default["loop_handoff_max_restarts"] == 2
    spec = _session(tmp_path / "b", {"loop_handoff_enabled": False, "loop_handoff_max_restarts": 5})
    assert spec["loop_handoff_enabled"] is False
    assert spec["loop_handoff_max_restarts"] == 5
    with pytest.raises(ValueError, match="loop_handoff_max_restarts"):
        _session(tmp_path / "c", loop_handoff_max_restarts=0)
    # A snapshot older than the feature gets the defaults.
    old = {k: v for k, v in default.items() if not k.startswith("loop_handoff")}
    restored = _session(tmp_path / "d", session=old)
    assert restored["loop_handoff_enabled"] is True
    assert restored["loop_handoff_max_restarts"] == 2
