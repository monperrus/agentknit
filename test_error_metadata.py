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
