"""One HTTP completion must not outlive its ``command_timeout`` cap.

httpx's client ``timeout`` is per socket read and the SSE stall watchdog only
fires on silence, so a response that keeps trickling SSE lines (or a
non-streaming one that never returns) holds a turn open indefinitely. The cap
is the spec's ``command_timeout`` — the same field that bounds a ``run://``
subprocess — applied to an HTTP completion as a total wall-clock deadline.

Positive: a stream that trickles forever is aborted at the cap.
Negative: a fast response is untouched, and no cap means no deadline.
Boundary: a provider-dictated 429 wait pushes the deadline past the pause.
"""

from __future__ import annotations

import http.server
import socketserver
import threading
import time

import pytest

from agentknit import openai_compat
from agentknit.exceptions import CompletionTimeoutError
from agentknit.openai_compat import OpenAI, _Deadline

_SSE_BODY = (b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
             b'data: [DONE]\n\n')


class _FastHandler(http.server.BaseHTTPRequestHandler):
    """An SSE response that ends immediately."""

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 — http.server's API
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(_SSE_BODY)))
        self.end_headers()
        self.wfile.write(_SSE_BODY)
        self.wfile.flush()

    def log_message(self, *args) -> None:  # noqa: D102 — silence the server
        pass


class _TrickleHandler(http.server.BaseHTTPRequestHandler):
    """An SSE response that emits one line, then goes silent forever."""

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 — http.server's API
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        chunk = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
        self.wfile.flush()
        time.sleep(30)

    def log_message(self, *args) -> None:  # noqa: D102 — silence the server
        pass


def _serve(handler) -> str:
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture()
def fast_server():
    yield _serve(_FastHandler)


@pytest.fixture()
def trickle_server():
    yield _serve(_TrickleHandler)


def _client(base_url: str, **kwargs) -> OpenAI:
    return OpenAI(api_key="x", base_url=base_url, max_rpm=1000, **kwargs)


def test_deadline_remaining_and_extend():
    deadline = _Deadline(10.0)
    assert 0 < deadline.remaining() <= 10.0
    assert not deadline.exceeded()
    deadline.extend(5.0)
    assert deadline.remaining() > 10.0


def test_streaming_completion_is_aborted_at_the_cap(trickle_server):
    """Known-positive: a stream that never ends dies at the cap, not at 30s."""
    client = _client(trickle_server, completion_timeout=1.0)
    t0 = time.monotonic()
    with pytest.raises(CompletionTimeoutError) as excinfo:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}],
            on_content_delta=lambda _piece: None)
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"cap did not fire ({elapsed:.1f}s)"
    assert "command_timeout" in str(excinfo.value)
    assert excinfo.value.timeout == 1.0


def test_fast_completion_is_unaffected(fast_server):
    """Known-negative: a response that ends promptly is not touched."""
    client = _client(fast_server, completion_timeout=30.0)
    pieces: list[str] = []
    resp = client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "hi"}],
        on_content_delta=pieces.append)
    assert resp.choices[0].message.content == "hi"
    assert pieces == ["hi"]


def test_no_cap_means_no_deadline(fast_server):
    """Known-negative: without command_timeout the historical behaviour holds."""
    client = _client(fast_server)
    assert client._completion_timeout is None


def test_non_streaming_completion_is_aborted_at_the_cap(trickle_server):
    """Known-positive: a non-streaming body that never arrives dies at the cap.

    httpx reads a non-streaming body inside ``send()``, so the deadline has to
    be applied by sending lazily and reading under the watchdog.
    """
    client = _client(trickle_server, completion_timeout=1.0)
    t0 = time.monotonic()
    with pytest.raises(CompletionTimeoutError):
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}])
    assert time.monotonic() - t0 < 10.0


def test_provider_wait_extends_the_deadline(monkeypatch):
    """Boundary: a 429 reset wait is not model time and must not trip the cap."""
    deadline = _Deadline(1.0)
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _s: None)
    client = _client("https://example.test/v1", completion_timeout=1.0)

    class _Resp:
        status_code = 429
        headers = {"retry-after": "5"}
        text = ""
        extensions: dict = {}

        def read(self) -> None:
            pass

    calls = {"n": 0}

    def _fake_send(request, stream=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp()
        raise AssertionError("second attempt should not be reached")

    monkeypatch.setattr(client.chat.completions._client._http, "send", _fake_send)
    monkeypatch.setattr(client.chat.completions._client._http, "build_request",
                        lambda *a, **k: object())
    with pytest.raises(AssertionError):
        client.chat.completions._retry_post("https://x", {}, {}, deadline=deadline)
    # The 5s provider wait was added to the budget, so the deadline is not
    # what stopped the loop.
    assert deadline.remaining() > 1.0
