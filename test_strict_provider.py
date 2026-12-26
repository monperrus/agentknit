"""A provider that validates strictly (Mistral) must accept every request.

Mistral answers 422 "Extra inputs are not permitted" for any field outside its
schema, and its GLM models return ``content`` as a list of typed parts.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import httpx
import pytest

import agentknit._core as core
from agentknit.openai_compat import OpenAI, SubprocessOpenAI
from test_hooks_integration import _ScriptedClient, _session, _text_response

STAMPED = [{"role": "system", "content": "s", "ts": "2026-12-26T12:09:48+01:00"},
           {"role": "user", "content": "hi", "ts": "2026-12-26T12:09:58+01:00", "sender": {"kind": "human"}}]
CLEAN = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]


def _http_client(body: bytes) -> tuple[OpenAI, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=body)

    client = OpenAI(api_key="x", base_url="https://strict.test/v1", max_rpm=1000)
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    return client, sent


def _sse(*deltas: dict[str, Any]) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'index': 0, 'delta': d}]})}\n\n" for d in deltas]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


@pytest.mark.parametrize("streaming", [True, False])
def test_private_message_keys_never_reach_the_wire(streaming: bool) -> None:
    client, sent = _http_client(
        _sse({"content": "ok"}) if streaming else b'{"choices":[{"message":{"content":"ok"}}]}')
    kwargs: dict[str, Any] = {"on_content_delta": lambda _: None} if streaming else {}
    client.chat.completions.create(model="m", messages=STAMPED, **kwargs)
    assert sent[0]["messages"] == CLEAN
    assert "ts" in STAMPED[0]  # the caller's history keeps its timestamps


def test_private_message_keys_never_reach_a_subprocess() -> None:
    echo = ("import json,sys; m=json.load(sys.stdin)['messages'];"
            "print(json.dumps({'choices':[{'message':{'content':json.dumps(m)}}]}))")
    resp = SubprocessOpenAI([sys.executable, "-c", echo]).chat.completions.create(model="m", messages=STAMPED)
    assert json.loads(resp.choices[0].message.content or "") == CLEAN


def test_a_turn_sends_no_timestamp_and_keeps_it_in_history(tmp_path: Any, monkeypatch: Any) -> None:
    session = _session(tmp_path, monkeypatch)
    client = _ScriptedClient([_text_response("ok")])
    core.run_turn(client, "test/model", session, "hi")
    assert all("ts" not in m for m in client.requests[-1]["messages"])
    assert any("ts" in m for m in session["messages"])


@pytest.mark.parametrize("options, sent", [([], True), (["exclude-user"], False)])
def test_the_user_field_can_be_left_out(tmp_path: Any, monkeypatch: Any, options: list[str], sent: bool) -> None:
    session = _session(tmp_path, monkeypatch)
    session["options"] = options
    client = _ScriptedClient([_text_response("ok"), _text_response("ok")])
    core.run_turn(client, "test/model", session, "hi")
    core.side_query(client, "test/model", session, "why?")
    assert [bool(r.get("user")) for r in client.requests] == [sent, sent]
