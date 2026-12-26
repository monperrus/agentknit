"""Structured error diagnostics for issue #20."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx

from agentknit._core import _run_turn
from agentknit.exceptions import CompletionTimeoutError, RateLimitError


class _FailingCompletions:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def create(self, **kwargs):
        raise self.exc


class _FailingClient:
    def __init__(self, exc: Exception) -> None:
        self.base_url = SimpleNamespace(host="api.example.test")
        self.chat = SimpleNamespace(completions=_FailingCompletions(exc))


def _session(tmp_path, endpoint: str = "https://api.example.test/v1") -> tuple[dict, list]:
    events = []
    return {
        "messages": [{"role": "system", "content": "system"}],
        "tools": [],
        "structured": True,
        "tool_dispatch": {},
        "session_id": "error-test",
        "cache_key": "error-test",
        "model": "m",
        "endpoint": endpoint,
        "options": [],
        "streaming": False,
        "provider": None,
        "max_output_tokens": None,
        "usage_totals": {"prompt": 0, "completion": 0, "total": 0,
                         "cached": 0, "cache_write": 0},
        "strict_cache_proof": False,
        "llm_call_count": 0,
        "non_interactive": True,
        "log_path": tmp_path / "session.jsonl",
        "on_event": lambda event_type, data: events.append((event_type, data)),
        "_event_handlers": {},
    }, events


def test_http_error_event_and_log_include_structured_fields(tmp_path) -> None:
    request = httpx.Request("POST", "https://api.example.test/v1")
    response = httpx.Response(500, request=request)
    exc = httpx.HTTPStatusError("server error", request=request, response=response)
    session, events = _session(tmp_path)

    _run_turn(_FailingClient(exc), "model", session, "hello")

    event = next(data for event_type, data in events if event_type == "error")
    assert event["error_class"] == "HTTPStatusError"
    assert event["http_status"] == 500
    assert event["adapter"] == "http"
    assert isinstance(event["elapsed_s"], float)
    assert event["elapsed_s"] >= 0

    record = json.loads(session["log_path"].read_text().splitlines()[-1])
    assert {key: record[key] for key in ("error_class", "http_status", "adapter")} == {
        "error_class": "HTTPStatusError", "http_status": 500, "adapter": "http",
    }
    assert record["elapsed_s"] == event["elapsed_s"]


def test_run_endpoint_errors_are_classified_as_subprocess(tmp_path) -> None:
    session, events = _session(tmp_path, endpoint="run:///tmp/completions")

    _run_turn(_FailingClient(RuntimeError("binary failed")), "run:///tmp/completions",
              session, "hello")

    event = next(data for event_type, data in events if event_type == "error")
    assert event["error_class"] == "RuntimeError"
    assert event["http_status"] is None
    assert event["adapter"] == "subprocess"
    assert isinstance(event["elapsed_s"], float)


def test_provider_error_details_are_included_in_error_event(tmp_path) -> None:
    session, events = _session(tmp_path, endpoint="https://api.z.ai/api/coding/paas/v4")
    exc = RateLimitError("rate limited", error_code="1305",
                         error_message="The service may be temporarily overloaded")

    _run_turn(_FailingClient(exc), "model", session, "hello")

    event = next(data for event_type, data in events if event_type == "error")
    assert event["error_code"] == "1305"
    assert event["error_message"] == "The service may be temporarily overloaded"
    record = json.loads(session["log_path"].read_text().splitlines()[-1])
    assert record["error_code"] == "1305"
    assert record["error_message"] == "The service may be temporarily overloaded"


def test_completion_timeout_error_names_the_retry_action(tmp_path) -> None:
    """Known-positive: the timeout error says what happened and what to do.

    The cap message alone left the operator with no retry trace and no next
    step; the event text must carry both, and the log record its kind.
    """
    exc = CompletionTimeoutError(
        "Completion exceeded the 300s cap (command_timeout) after 2 chars "
        "(1 retry, 5s waiting for the provider). Raise command_timeout in "
        "the agent spec if this model legitimately needs longer.",
        timeout=300.0, received_chars=2, retries=1, provider_wait_seconds=5.0)
    session, events = _session(tmp_path)
    session["non_interactive"] = False

    _run_turn(_FailingClient(exc), "model", session, "hello")

    event = next(data for event_type, data in events if event_type == "error")
    text = event["text"]
    assert "1 retry" in text
    assert "5s waiting for the provider" in text
    assert "2 chars" in text
    assert f"/c" in text
    assert "--session error-test" in text
    record = json.loads(session["log_path"].read_text().splitlines()[-1])
    assert record["error_kind"] == "completion_timeout"
    assert record["error"] == text


def test_completion_timeout_error_in_one_shot_mode_names_the_session(tmp_path) -> None:
    """Known-negative: without a REPL there is no /c to type, so the text
    must not offer it."""
    exc = CompletionTimeoutError("Completion exceeded the 300s cap (command_timeout)",
                                 timeout=300.0)
    session, events = _session(tmp_path)
    session["non_interactive"] = True

    _run_turn(_FailingClient(exc), "model", session, "hello")

    text = next(data for event_type, data in events if event_type == "error")["text"]
    assert "/c" not in text
    assert "--session error-test" in text


def test_completion_timeout_error_says_the_retry_action_once(tmp_path) -> None:
    """The exception and the turn error each used to give a retry
    instruction, so the operator read the same advice twice."""
    exc = CompletionTimeoutError(
        "Completion exceeded the 300s cap (command_timeout) — the provider "
        "did not finish the response in time. Raise command_timeout in the "
        "agent spec if this model legitimately needs longer.",
        timeout=300.0)
    session, events = _session(tmp_path)
    session["non_interactive"] = False

    _run_turn(_FailingClient(exc), "model", session, "hello")

    text = next(d for t, d in events if t == "error")["text"]
    assert text.count("/c") == 1
    assert text.count("--session") == 1
    assert text.count("Raise command_timeout") == 1


def _timeout_turn_text(tmp_path, *, non_interactive: bool) -> str:
    """Run a turn that times out and return the text of its error event."""
    exc = CompletionTimeoutError("Completion exceeded the 300s cap (command_timeout)",
                                 timeout=300.0)
    session, events = _session(tmp_path)
    session["non_interactive"] = non_interactive
    _run_turn(_FailingClient(exc), "model", session, "hello")
    return next(data for event_type, data in events if event_type == "error")["text"]


def test_completion_timeout_error_gives_a_resume_command_to_paste(
        tmp_path, monkeypatch) -> None:
    """Known-positive: the resume hint is the whole command, as the
    ``Resume:`` line prints it at the end of a one-shot run, not a bare
    flag the operator still has to complete."""
    monkeypatch.delenv("AGENTKNIT_RESUME_COMMAND", raising=False)
    monkeypatch.setattr("agentknit._core.sys.argv",
                        ["/opt/bin/agentknit", "m", "do something"])

    text = _timeout_turn_text(tmp_path, non_interactive=True)

    assert "Resume with /opt/bin/agentknit m --session error-test to retry" in text


def test_completion_timeout_error_resume_command_differs_from_the_end_of_run_hint(
        tmp_path, monkeypatch) -> None:
    """Known-boundary: the ``Resume:`` line at the end of a run honours
    AGENTKNIT_RESUME_COMMAND, because a wrapper sets it to the command that
    starts it. The error inside a turn does not: the variable is inherited
    by every process the wrapper starts, so it can name a program other
    than the one reporting the error. The error names the running program.
    """
    monkeypatch.setenv("AGENTKNIT_RESUME_COMMAND", "/opt/bin/agent-zen")
    monkeypatch.setattr("agentknit._core.sys.argv", ["/opt/bin/agentknit", "m"])

    text = _timeout_turn_text(tmp_path, non_interactive=True)

    assert "/opt/bin/agent-zen" not in text
    assert "/opt/bin/agentknit m --session error-test" in text


def test_completion_timeout_error_in_repl_offers_both_ways_to_retry(
        tmp_path, monkeypatch) -> None:
    """Known-boundary: in a REPL the slash command comes first, and the
    resume command is the alternative for a later run."""
    monkeypatch.delenv("AGENTKNIT_RESUME_COMMAND", raising=False)
    monkeypatch.setattr("agentknit._core.sys.argv", ["/opt/bin/agentknit", "m"])

    text = _timeout_turn_text(tmp_path, non_interactive=False)

    assert "Retry with /c (same conversation, no new message), or resume with /opt/bin/agentknit m --session error-test." in text


def test_completion_timeout_error_ignores_the_shell_resume_override(
        tmp_path, monkeypatch) -> None:
    """Known-negative: a resume override exported by the shell this process
    runs in (a wrapper's exported variable, a test runner) must not replace
    the command that is actually running."""
    monkeypatch.setenv("AGENTKNIT_RESUME_COMMAND", "/opt/bin/some-other-agent")
    monkeypatch.setattr("agentknit._core.sys.argv", ["/opt/bin/agentknit", "m"])

    text = _timeout_turn_text(tmp_path, non_interactive=True)

    assert "/opt/bin/some-other-agent" not in text
    assert "/opt/bin/agentknit m --session error-test" in text
