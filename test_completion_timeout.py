"""One HTTP completion must not outlive its ``command_timeout`` cap.

httpx's client ``timeout`` is per socket read and the SSE stall watchdog only
fires on silence, so a response that keeps trickling SSE lines (or a
non-streaming one that never returns) holds a turn open indefinitely. The cap
is the spec's ``command_timeout`` — the same field that bounds a ``run://``
subprocess — applied to an HTTP completion as a total wall-clock deadline.

Positive: a stream that trickles forever is aborted at the cap, and so is
a provider that has not sent its first byte.
Negative: a fast response is untouched, and no cap means no deadline.
Boundary: a provider-dictated 429 wait pushes the deadline past the pause;
a budget that is already spent is reported as the cap, a budget too small
for the next retry delay as a dropped retry; the request's own read timeout
never outlives what is left of the budget.
"""

from __future__ import annotations

import http.server
import socketserver
import threading
import time

import httpx
import pytest

from agentknit import _core, openai_compat
from agentknit.exceptions import CompletionTimeoutError
from agentknit.openai_compat import OpenAI, _Deadline, _bound_read_timeout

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


class _SilentHandler(http.server.BaseHTTPRequestHandler):
    """A provider that accepts the request and answers nothing, not even headers.

    A reasoning model that has not produced its first byte looks exactly like
    this from the client side.
    """

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 — http.server's API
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


@pytest.fixture()
def silent_server():
    yield _serve(_SilentHandler)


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


@pytest.mark.parametrize("streaming", [False, True])
def test_cap_fires_before_response_headers(silent_server, streaming):
    """Known-positive: a provider that sends no headers is stopped at the cap.

    The deadline watchdog only sees a response, so before the provider's
    first byte the request's own read timeout is what ends the wait: it is
    bounded by the remaining budget, and the error then reports the cap.
    """
    # The per-read timeout is far longer than the cap: only the cap can fire.
    client = _client(silent_server, timeout=60.0, completion_timeout=1.0)
    callbacks = ({"on_content_delta": lambda _piece: None} if streaming else {})
    t0 = time.monotonic()
    with pytest.raises(CompletionTimeoutError) as excinfo:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}], **callbacks)
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"cap did not fire before the headers ({elapsed:.1f}s)"
    err = excinfo.value
    assert err.budget_exhausted_before_send is False
    assert "exceeded the 1s cap" in str(err)
    assert "aborted before" not in str(err)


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
                        lambda *a, **k: httpx.Request("POST", "https://x"))
    with pytest.raises(AssertionError):
        client.chat.completions._retry_post("https://x", {}, {}, deadline=deadline)
    # The 5s provider wait was added to the budget, so the deadline is not
    # what stopped the loop.
    assert deadline.remaining() > 1.0


class _RetryThenTrickleHandler(http.server.BaseHTTPRequestHandler):
    """A 503, then a stream that emits one line and goes silent forever.

    The 503 carries a Retry-After of 0s so the retry is immediate; the
    handler records how many requests it saw.
    """

    protocol_version = "HTTP/1.1"
    requests = 0

    def do_POST(self) -> None:  # noqa: N802 — http.server's API
        type(self).requests += 1
        if type(self).requests == 1:
            body = b'{"error": "upstream overloaded"}'
            self.send_response(503)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.send_header("retry-after", "0")
            # The client keeps the connection alive; a body it has not read
            # would be parsed as the next request line.
            self.send_header("connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            self.close_connection = True
            return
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


def test_timeout_error_reports_retries_and_received_text(monkeypatch):
    """Known-positive: the error says what happened before the cap.

    A retry that only printed to stdout left no trace once the turn failed;
    the error must carry the retry count and how much text had arrived.
    """
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _s: None)
    base = _serve(_RetryThenTrickleHandler)
    _RetryThenTrickleHandler.requests = 0
    client = _client(base, completion_timeout=1.0)
    with pytest.raises(CompletionTimeoutError) as excinfo:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}],
            on_content_delta=lambda _piece: None)
    err = excinfo.value
    assert err.retries == 1
    assert err.received_chars == 2  # "hi"
    assert err.provider_wait_seconds == 0.0
    text = str(err)
    assert "1 retry" in text
    assert "2 chars" in text
    # The retry instruction belongs to the turn error, which knows whether
    # a slash command can be typed; the exception only says how to raise
    # the cap.
    assert "/c" not in text
    assert "Raise command_timeout" in text


def test_timeout_error_reports_provider_wait(monkeypatch):
    """Boundary: a 429 wait is not model time, and the error says so.

    The cap is 1s of model time; the provider then made agentknit wait 5s.
    The error must report the wait separately, never as part of the cap.
    """
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _s: None)
    deadline = _Deadline(1.0)
    client = _client("https://example.test/v1", completion_timeout=1.0)

    class _Resp:
        def __init__(self, status: int, headers: dict[str, str]) -> None:
            self.status_code = status
            self.headers = headers
            self.text = ""
            self.extensions: dict = {}

        def read(self) -> None:
            pass

    calls = {"n": 0}

    def _fake_send(request, stream=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp(429, {"retry-after": "5"})
        # The retry after the wait gets a 503 whose backoff delay (30s) no
        # longer fits the budget that is left (6s): the loop stops there.
        return _Resp(503, {"retry-after": "30"})

    monkeypatch.setattr(client.chat.completions._client._http, "send", _fake_send)
    monkeypatch.setattr(client.chat.completions._client._http, "build_request",
                        lambda *a, **k: httpx.Request("POST", "https://x"))
    # The 503 is read through the deadline watchdog, which needs a socket.
    monkeypatch.setattr(openai_compat, "_response_socket", lambda _resp: None)
    with pytest.raises(CompletionTimeoutError) as excinfo:
        client.chat.completions._retry_post("https://x", {}, {}, deadline=deadline)
    err = excinfo.value
    assert err.provider_wait_seconds == 5.0
    assert err.retries == 1
    assert err.budget_exhausted_before_send is True
    assert "5s waiting for the provider" in str(err)
    assert calls["n"] == 2


def test_retry_delay_that_does_not_fit_is_not_reported_as_exceeded_cap():
    """Known-negative: a budget too small for the next retry delay is not a
    completion that ran out of time — the error must not claim it was."""
    deadline = _Deadline(10.0)
    deadline.extend(-9.9)  # 0.1s left: the cap itself was not reached
    with pytest.raises(CompletionTimeoutError) as excinfo:
        openai_compat._check_deadline_budget(deadline, 60.0)
    err = excinfo.value
    assert err.budget_exhausted_before_send is True
    assert "aborted before" in str(err)
    assert "exceeded" not in str(err)


def test_spent_budget_is_reported_as_the_cap():
    """Known-positive: a budget that is already spent is the cap being reached.

    No retry was planned here: the one request sent used the whole budget,
    so the error must not blame the delay of a retry.
    """
    deadline = _Deadline(300.0)
    deadline.extend(-300.0)
    with pytest.raises(CompletionTimeoutError) as excinfo:
        openai_compat._check_deadline_budget(deadline, 60.0)
    err = excinfo.value
    assert err.budget_exhausted_before_send is False
    assert "exceeded the 300s cap" in str(err)
    assert "aborted before" not in str(err)


def test_deadline_records_how_much_it_was_extended():
    """The deadline remembers provider waits, so the error can tell model
    time from time spent waiting for a rate-limit reset."""
    deadline = _Deadline(10.0)
    assert deadline.extended_by == 0.0
    deadline.extend(4.0)
    deadline.extend(3.5)
    assert deadline.extended_by == 7.5


# ── the per-read timeout against the cap ───────────────────────────────────

class _SilentThenFastHandler(http.server.BaseHTTPRequestHandler):
    """Silent on every request but the last, which answers at once.

    ``silent_requests`` requests get no answer at all; the request after
    them is served with a JSON body. The handler records how many requests
    it received.
    """

    protocol_version = "HTTP/1.1"
    requests = 0
    silent_requests = 0

    def do_POST(self) -> None:  # noqa: N802 — http.server's API
        type(self).requests += 1
        if type(self).requests <= type(self).silent_requests:
            time.sleep(30)
            return
        body = b'{"choices": [{"message": {"role": "assistant", "content": "hi"}}]}'
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def log_message(self, *args) -> None:  # noqa: D102 — silence the server
        pass


def test_silent_provider_is_retried_when_the_read_timeout_is_below_the_cap(monkeypatch):
    """Known-positive: a provider silent past the per-read timeout is retried.

    With the per-read timeout below the cap, a request that gets no answer
    ends in a read timeout that leaves budget for the retry ladder; the
    retry is sent and the completion succeeds.
    """
    monkeypatch.setattr(openai_compat, "_READ_TIMEOUT_INITIAL_DELAY_SECONDS", 0.05)
    _SilentThenFastHandler.silent_requests = 2
    client = _client(_serve(_SilentThenFastHandler), timeout=0.3, completion_timeout=30.0)
    resp = client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "hi"
    assert _SilentThenFastHandler.requests == 3


def test_request_read_timeout_is_bounded_by_the_remaining_budget():
    """Known-positive: the request never waits for a byte longer than the
    budget allows, and keeps the client's shorter per-read timeout.

    Boundary: a per-read timeout already below what is left is untouched.
    """
    request = httpx.Request("POST", "https://x")
    _bound_read_timeout(request, httpx.Timeout(300.0), _Deadline(40.0))
    assert request.extensions["timeout"]["read"] <= 40.0
    assert request.extensions["timeout"]["connect"] == 300.0

    request = httpx.Request("POST", "https://x")
    _bound_read_timeout(request, httpx.Timeout(10.0), _Deadline(40.0))
    assert "timeout" not in request.extensions

    request = httpx.Request("POST", "https://x")
    _bound_read_timeout(request, httpx.Timeout(300.0), None)
    assert "timeout" not in request.extensions


def test_default_per_read_timeout_equals_the_cap():
    """Boundary: the default per-read timeout is the cap, neither more nor less.

    A non-streaming response arrives as one silent wait of its whole
    duration, so a per-read timeout below the cap would cut every healthy
    completion that takes longer than it. Above the cap it would let a
    provider that answers nothing hold the request past the cap; the
    request's read timeout is bounded to what is left of the budget, so
    that case is covered without a lower default.
    """
    from agentknit._core import DEFAULT_REQUEST_TIMEOUT_S

    assert DEFAULT_REQUEST_TIMEOUT_S == openai_compat.DEFAULT_SUBPROCESS_TIMEOUT


def _client_for(monkeypatch, schema: dict) -> OpenAI:
    """A client for *schema* on a key that needs no secret service."""
    monkeypatch.setenv("AGENTKNIT_TEST_TIMEOUT_KEY", "k")
    schema = {**schema, "key_env": "AGENTKNIT_TEST_TIMEOUT_KEY"}
    from agentknit._core import create_client

    return create_client(schema)  # type: ignore[return-value]


def test_explicit_request_timeout_is_kept(monkeypatch):
    """Known-negative: a spec that names ``request_timeout`` keeps its value.

    The request's read timeout is bounded by the budget, never by a
    default the spec did not ask for.
    """
    schema = {"model": "m", "endpoint": "https://example.test/v1", "request_timeout": 900}
    assert _client_for(monkeypatch, schema)._timeout == 900.0


def test_default_request_timeout_is_the_cap(monkeypatch):
    """Known-positive: a spec that names no timeout gets the default per-read
    timeout, which is the cap."""
    client = _client_for(monkeypatch, {"model": "m", "endpoint": "https://example.test/v1"})
    assert client._timeout == _core.DEFAULT_REQUEST_TIMEOUT_S
    assert client._timeout == openai_compat.DEFAULT_SUBPROCESS_TIMEOUT
