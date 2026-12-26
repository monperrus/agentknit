"""A provider content-filter refusal must end the turn with an actionable
message, not a raw JSON blob.

Azure AI Foundry reports a filtered completion as HTTP 400 whose body is a
successful-looking chat.completion with ``finish_reason: "content_filter"``
and ``content_filter_results.error.message: "Response content blocked by
label 'Jailbreak'."``.  The generic ``API error: {exc}`` path dumps that whole
blob at the operator with no hint of what to do.

Positive: a content-filter 400 is classified and named.
Negative: an ordinary 400 (bad request) is not.
Boundary: a filter body without a label still classifies.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx

from agentknit._core import _content_filter_label, _run_turn

_AZURE_BODY = json.dumps({
    "id": "chatcmpl-d37ddb6469e745fdaf4dda806d90f",
    "model": "",
    "choices": [{
        "index": 0,
        "message": {"role": "assistant", "content": ""},
        "finish_reason": "content_filter",
        "content_filter_results": {
            "error": {"code": "content_filter",
                      "message": "Response content blocked by label 'Jailbreak'."},
        },
    }],
    "usage": {"prompt_tokens": 42642, "total_tokens": 42642},
    "object": "chat.completion",
})


class _FailingCompletions:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def create(self, **kwargs):
        raise self.exc


class _FailingClient:
    def __init__(self, exc: Exception) -> None:
        self.base_url = SimpleNamespace(host="assert-service.services.ai.azure.com")
        self.chat = SimpleNamespace(completions=_FailingCompletions(exc))


def _session(tmp_path) -> tuple[dict, list]:
    events = []
    return {
        "messages": [{"role": "system", "content": "system"}],
        "tools": [],
        "structured": True,
        "tool_dispatch": {},
        "session_id": "content-filter-test",
        "cache_key": "content-filter-test",
        "endpoint": "https://assert-service.services.ai.azure.com/openai/deployments/m",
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


def _http_400(body: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://assert-service.services.ai.azure.com/x")
    response = httpx.Response(400, request=request, text=body)
    return httpx.HTTPStatusError(
        f"400 Bad Request for url: {request.url} \u2014 {body}",
        request=request, response=response)


def test_content_filter_label_extracts_provider_label() -> None:
    assert _content_filter_label(RuntimeError(_AZURE_BODY)) == "Jailbreak"


def test_content_filter_label_none_for_ordinary_bad_request() -> None:
    assert _content_filter_label(RuntimeError("400 Bad Request: invalid model")) is None


def test_content_filter_label_without_label_still_classifies() -> None:
    body = '{"choices":[{"finish_reason":"content_filter"}]}'
    assert _content_filter_label(RuntimeError(body)) == ""


def test_content_filter_error_is_actionable_and_logged(tmp_path) -> None:
    session, events = _session(tmp_path)

    _run_turn(_FailingClient(_http_400(_AZURE_BODY)), "model", session, "hello")

    event = next(data for event_type, data in events if event_type == "error")
    assert "Content filter blocked" in event["text"]
    assert "Jailbreak" in event["text"]
    # The raw JSON blob must not be what the operator reads.
    assert "chatcmpl-d37ddb6469e745fdaf4dda806d90f" not in event["text"]
    record = json.loads(session["log_path"].read_text().splitlines()[-1])
    assert record["error_kind"] == "content_filter"


def test_content_filter_error_names_only_a_registered_command(tmp_path) -> None:
    """Known-negative: the hint must not name a slash command that does not
    exist (/new is not registered), and in one-shot mode it must not offer a
    slash command at all."""
    session, events = _session(tmp_path)
    assert session["non_interactive"] is True

    _run_turn(_FailingClient(_http_400(_AZURE_BODY)), "model", session, "hello")

    text = next(d for t, d in events if t == "error")["text"]
    assert "/new" not in text
    assert "/clear" not in text
    assert "rephrase" in text


def test_content_filter_error_names_the_command_that_drops_history(tmp_path) -> None:
    """Known-positive: in a REPL the hint names /clear, which is registered
    and resets the message history."""
    session, events = _session(tmp_path)
    session["non_interactive"] = False

    _run_turn(_FailingClient(_http_400(_AZURE_BODY)), "model", session, "hello")

    text = next(d for t, d in events if t == "error")["text"]
    assert "/clear" in text
    assert "/new" not in text
    assert "rephrase" in text
