"""Minimal OpenAI-compatible client backed by httpx (HTTP/2 enabled).

Implements only the surface used by agent_probe.py:
  OpenAI(api_key, base_url)
    .base_url.host
    .chat.completions.create(model, messages, temperature, tools,
                             tool_choice, user, extra_body)
  -> response.choices[0].message
       .content
       .tool_calls[i].id / .function.name / .function.arguments
  -> response.usage.total_tokens

SubprocessOpenAI(binary_path)  — same interface but pipes JSON to a binary's
  stdin and reads the OpenAI-format JSON response from its stdout.  The path
  may be an argument vector, and the child's environment and timeout are
  configurable, so a spec can parameterise its backend.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import socket
import subprocess
import time
import urllib.parse
import httpx
import threading
import collections
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

from .exceptions import CompletionTimeoutError, RateLimitError

# Zhipu (Z.ai / BigModel) endpoints never send Retry-After or X-RateLimit-*
# headers on a 429. Instead the reset timestamp is embedded in the JSON body:
#   {"error":{"code":"1308","message":"Usage limit reached for 5 hour.
#    Your limit will reset at 2026-08-16 05:42:29"}}
# (the Anthropic-style /api/anthropic/v1/messages variant wraps the same
# sentence in brackets). The timestamp is Beijing time (UTC+8): a request at
# 18:52 UTC got "reset at 05:42:29", i.e. 21:42 UTC — ~2.8h into a 5-hour
# window. Read as UTC it would be 11h away, which the window forbids.
_ZHIPU_HOSTS = ("z.ai", "bigmodel.cn")
_BEIJING_TZ = _dt.timezone(_dt.timedelta(hours=8))  # no DST in China
_RESET_AT_RE = re.compile(
    r"reset at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", re.IGNORECASE
)
# A reset further away than its quota window means the body parse (or its
# timezone assumption) went wrong. The default window is 5 hours (code 1308);
# code 1310 is "Weekly/Monthly Limit Exhausted", reset up to a month out
# (seen 2026-10-10: "reset at 2026-10-12 00:27:25", 34h away).
_MAX_AUTO_RETRY_SECONDS = 6 * 3600
_LONG_WINDOW_RE = re.compile(r"\b(weekly|monthly)\b", re.IGNORECASE)
_MAX_LONG_WINDOW_RETRY_SECONDS = 32 * 86400
# Transient read timeouts are common on long-running inference proxies. Retry
# five times after the initial attempt, waiting 1, 2, 4, 8, then 16 minutes.
_MAX_READ_TIMEOUT_RETRIES = 5
_READ_TIMEOUT_INITIAL_DELAY_SECONDS = 60
# A streaming response that delivers no SSE line at all for this long is a
# stalled connection, not a thinking model: the server has gone quiet
# mid-stream (dead proxy hop, half-open socket after suspend/resume) and
# would otherwise hang iter_lines() until the flat client read timeout (and
# its retry loop) burned 30+ minutes without a word to the operator. The
# stall watchdog below closes the response after this idle bound, surfacing
# as a ReadTimeout that the existing retry path handles — with one retry
# budget shared by pre-response and mid-stream stalls alike. Must stay well
# above the slowest observed time-between-chunks (long thinking pauses on
# Kimi k3 measure ~60 s).
_STREAM_STALL_TIMEOUT_SECONDS = 180.0
_STALL_WATCHDOG_POLL_SECONDS = 1.0
# 5xx answers (502 Bad Gateway, 503 overloaded, …) are usually a proxy hiccup
# that clears in seconds: retry five times after the initial attempt, waiting
# 5, 10, 20, 40, then 80 seconds (or the server's Retry-After when given).
# The sentence a completion timeout ends with, saying where to raise the cap.
# It starts with the full stop that ends the sentence before it, so the turn
# error can swap it for one that names the spec file the session was started
# from (see _core._completion_timeout_text).
RAISE_CAP_HINT = ". Raise command_timeout in the agent spec if this model legitimately needs longer."
_MAX_SERVER_ERROR_RETRIES = 5
_SERVER_ERROR_INITIAL_DELAY_SECONDS = 5
_RETRYABLE_STATUS_CODES = frozenset({500, 502, 503, 504, 529})
# A connection that cannot be opened (host network down, DNS failure, connect
# timeout) means the request never reached the server, so retrying cannot
# duplicate work. Outages last minutes (Wi-Fi drop, suspend/resume): retry six
# times after the initial attempt, waiting 10, 20, 40, 80, 160, then 320 s.
_MAX_CONNECT_ERROR_RETRIES = 6
_CONNECT_ERROR_INITIAL_DELAY_SECONDS = 10
# Kimi's Coding Plan endpoint answers an exhausted quota window with HTTP 403
# (not 429) and no Retry-After header; the reset time lives on a side
# endpoint, ``GET <base>/usages``, so a 403 there is resolved by asking it.
_KIMI_HOSTS = ("api.kimi.com", "api.moonshot.cn", "api.moonshot.ai")
# A quota 403 is waited through at most this many times per request: the
# reset time is authoritative, so a 403 still standing after it means
# something other than the window is refusing the call.
_MAX_QUOTA_RETRIES = 2
# Body wording that marks a 403 as "out of quota" rather than "not allowed".
_QUOTA_DENIAL_RE = re.compile(
    r"quota|rate.?limit|exceed|usage limit|too many requests|out of credit"
    r"|insufficient", re.IGNORECASE)


class StreamStallError(httpx.ReadTimeout):
    """A streaming response went silent mid-body longer than the stall bound.

    Raised by the watchdog path in ``_create_streaming``; a subclass of
    :class:`httpx.ReadTimeout` so ``_retry_post``'s existing read-timeout
    retry handles it exactly like a pre-response timeout. Carries the
    assembled prefix so a final (unretryable) stall can still say how much
    of the reply had already arrived when the connection died.
    """

    def __init__(self, stall_seconds: float, received: str) -> None:
        preview = " ".join(received.split())[:200]
        detail = f" after {len(received)} chars ({preview!r}…)" if preview else ""
        super().__init__(
            f"stream stalled: no SSE line for {stall_seconds:.0f}s{detail} — "
            "treating the connection as dead")
        self.received = received


class _Deadline:
    """Budget on the model time of one completion.

    ``command_timeout`` bounds a ``run://`` subprocess; the same field bounds
    an HTTP completion, which otherwise has no total bound at all: httpx's
    ``timeout`` is per socket read, and the stall watchdog only fires on
    silence, so a response that keeps trickling SSE lines holds the turn open
    indefinitely. Announced provider waits (a 429/403 reset the operator can
    see on the terminal) are not model time, so :meth:`extend` pushes the
    deadline past them and the retry-until-reset behaviour survives the cap.
    """

    def __init__(self, timeout: float) -> None:
        self.timeout = timeout
        self._at = time.monotonic() + timeout
        # Retries and provider waits are not model time; they are counted
        # here so a timeout error can say what happened before the cap.
        self.retries = 0
        self.extended_by = 0.0

    def remaining(self) -> float:
        return self._at - time.monotonic()

    def exceeded(self) -> bool:
        return self.remaining() <= 0

    def extend(self, seconds: float) -> None:
        self._at += seconds
        if seconds > 0:
            self.extended_by += seconds


def _completion_timeout_error(deadline: _Deadline | None, received: str = "",
                             *, before_send: bool = False) -> CompletionTimeoutError:
    """The error for a completion that outlived its ``command_timeout``.

    *received* is the text the model produced before the cap; *before_send*
    marks a retry that was abandoned because its delay no longer fit the
    budget — the cap itself was then not reached.
    """
    timeout = deadline.timeout if deadline is not None else 0.0
    retries = deadline.retries if deadline is not None else 0
    waited = deadline.extended_by if deadline is not None else 0.0
    if before_send:
        head = (f"Completion aborted before its request was sent: the "
                f"{timeout:.0f}s budget (command_timeout) had too little "
                f"left for the next retry delay")
    else:
        detail = f" after {len(received)} chars" if received else ""
        head = (f"Completion exceeded the {timeout:.0f}s cap (command_timeout)"
                f"{detail} — the provider did not finish the response in time")
    history = []
    if retries:
        history.append(f"{retries} retr{'y' if retries == 1 else 'ies'}")
    if waited > 0:
        history.append(f"{waited:.0f}s waiting for the provider")
    trace = f" ({', '.join(history)})" if history else ""
    return CompletionTimeoutError(
        f"{head}{trace}{RAISE_CAP_HINT}",
        timeout=timeout, received_chars=len(received), retries=retries,
        provider_wait_seconds=waited, budget_exhausted_before_send=before_send)


def _count_retry(deadline: _Deadline | None) -> None:
    """Record one retry on *deadline*, so a later timeout error can report it."""
    if deadline is not None:
        deadline.retries += 1


def _check_deadline_budget(deadline: _Deadline | None, delay: float = 0.0) -> None:
    """Raise if waiting *delay* more seconds would pass the completion deadline.

    A budget that is already spent is the cap being reached, whatever the
    caller was about to do next, and is reported as such. Only a budget
    that still has time in it, but less than the *delay* of the next retry,
    is a retry dropped before it was sent.
    """
    if deadline is not None and deadline.remaining() <= delay:
        raise _completion_timeout_error(
            deadline, before_send=delay > 0 and not deadline.exceeded())


def _read_body_under_deadline(resp: httpx.Response, deadline: _Deadline) -> None:
    """Read a non-streaming response body, aborting at *deadline*.

    httpx reads a non-streaming body inside ``send()``, so the deadline
    cannot be applied by the caller after the fact: the request is sent with
    ``stream=True`` and the body read here, under a watchdog that aborts the
    socket when the budget runs out.
    """
    watchdog = _StallWatchdog(resp, stall_timeout=deadline.remaining(),
                              deadline=deadline)
    watchdog.start()
    try:
        resp.read()
    except Exception:
        if watchdog.fired():
            raise _completion_timeout_error(deadline) from None
        raise
    finally:
        watchdog.stop()
    if watchdog.fired():
        raise _completion_timeout_error(deadline)


def _read_body(resp: httpx.Response, deadline: _Deadline | None) -> None:
    """Read a lazily-sent response body, bounded by *deadline* when set."""
    if deadline is None:
        resp.read()
    else:
        _read_body_under_deadline(resp, deadline)


def _bound_read_timeout(request: httpx.Request, timeout: httpx.Timeout | None,
                        deadline: _Deadline | None) -> None:
    """Keep the request's socket read timeout within what is left of *deadline*.

    The deadline watchdog can only abort a response it can see, and httpx
    has none to show before the provider's first byte: a provider that
    accepts the request and then stays silent is otherwise waited for until
    the per-read timeout, whatever is left of the budget. Bounding the
    request's read timeout by the remaining budget makes that wait end no
    later than the cap, so the cap is what a silent provider hits.

    httpx reads the timeout of each request from ``request.extensions`` and
    falls back to the client's, so a request without a deadline is left
    untouched.
    """
    if deadline is None:
        return
    remaining = deadline.remaining()
    timeouts = dict(timeout.as_dict()) if timeout is not None else {}
    read = timeouts.get("read")
    if read is None or read > remaining:
        timeouts["read"] = max(remaining, 0.0)
        request.extensions["timeout"] = timeouts


def _response_socket(resp: httpx.Response) -> socket.socket | None:
    """The TCP socket under *resp*, when the transport exposes one.

    httpcore publishes the connection's network stream in the response
    extensions and ``get_extra_info("socket")`` is its documented accessor.
    Mock transports (tests) expose nothing, so the caller falls back to
    ``close()``.
    """
    stream = resp.extensions.get("network_stream")
    if stream is None:
        return None
    try:
        sock = stream.get_extra_info("socket")
    except Exception:  # noqa: BLE001 — a transport without the accessor
        return None
    return sock if isinstance(sock, socket.socket) else None


class _StallWatchdog:
    """Abort a streaming response that goes silent, or outlives its deadline.

    httpx applies its read timeout per socket read; a connection that
    delivered a few SSE lines and then goes quiet (dead proxy hop, half-open
    socket after suspend/resume) can sit inside ``iter_lines()`` for the
    whole flat timeout, five minutes of silence with no signal that anything
    is wrong. The watchdog thread aborts the response after *stall_timeout*
    seconds without a line, or at *deadline* (a :class:`_Deadline`), whichever
    comes first, which makes ``iter_lines()`` return on the consumer thread;
    :meth:`_create_streaming` turns that early return into
    :class:`StreamStallError` (stall) or :class:`CompletionTimeoutError`
    (deadline).

    The abort must ``shutdown(2)`` the socket, not merely ``close()`` it:
    closing an fd does not wake a thread already blocked in ``recv()`` on it
    (the blocked syscall keeps the fd alive), so a close-only watchdog leaves
    the consumer stuck until the flat read timeout — the very hang it exists
    to prevent. ``shutdown`` makes the blocked read return EOF.
    """

    def __init__(self, resp: httpx.Response,
                 stall_timeout: float | None = None,
                 deadline: _Deadline | None = None) -> None:
        self._resp = resp
        # Read at construction, not as a default argument: the default would
        # freeze the module constant's value at import time.
        self._stall_timeout = (stall_timeout if stall_timeout is not None
                               else _STREAM_STALL_TIMEOUT_SECONDS)
        self._deadline = deadline
        self._last_activity = time.monotonic()
        self._done = threading.Event()
        self._reason: str | None = None
        self._thread = threading.Thread(
            target=self._watch, name="sse-stall-watchdog", daemon=True)

    @property
    def stall_timeout(self) -> float:
        return self._stall_timeout

    @property
    def reason(self) -> str | None:
        """``"stall"``, ``"deadline"``, or ``None`` for a clean stream end."""
        return self._reason

    def start(self) -> None:
        self._thread.start()

    def beat(self) -> None:
        """Record stream activity (any SSE line received)."""
        self._last_activity = time.monotonic()

    def stop(self) -> None:
        self._done.set()
        self._thread.join(timeout=_STALL_WATCHDOG_POLL_SECONDS * 2 + 1)

    def fired(self) -> bool:
        """Whether the watchdog aborted the response (vs. a clean stream end)."""
        return self._reason is not None

    def _watch(self) -> None:
        while not self._done.wait(_STALL_WATCHDOG_POLL_SECONDS):
            now = time.monotonic()
            if self._deadline is not None and self._deadline.exceeded():
                self._reason = "deadline"
                self._abort()
                return
            if now - self._last_activity >= self._stall_timeout:
                self._reason = "stall"
                self._abort()
                return

    def _abort(self) -> None:
        sock = _response_socket(self._resp)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        try:
            self._resp.close()
        except Exception:  # noqa: BLE001 — best effort
            pass


# ── rate limiter (token-bucket) ───────────────────────────────────────────────

class RateLimiter:
    """Token-bucket rate limiter for API requests.

    Ensures no more than *max_rpm* requests per minute are made.
    Uses a sliding-window approach with per-second granularity.
    """

    def __init__(self, max_rpm: int = 40) -> None:
        self._max_rpm = max_rpm
        self._lock = threading.Lock()
        # ring buffer of timestamps for the last *max_rpm* requests
        self._timestamps: collections.deque[float] = collections.deque(maxlen=max_rpm)

    def acquire(self) -> None:
        """Block until a request slot is available."""
        with self._lock:
            now = time.monotonic()
            # If the ring buffer is full, the oldest entry is at index 0.
            if len(self._timestamps) == self._max_rpm:
                oldest = self._timestamps[0]
                elapsed = now - oldest
                if elapsed < 60.0:
                    wait = 60.0 - elapsed
                    print(
                        f"  [rate-limit] {self._max_rpm} RPM limit reached — "
                        f"waiting {wait:.1f}s …",
                        flush=True,
                    )
                    time.sleep(wait)
                    now = time.monotonic()
            self._timestamps.append(now)


def _retry_delay_for_z_ai(text: str) -> float | None:
    """Return the retry delay (seconds) parsed from a Z.ai 429 JSON body, or None.

    Zhipu (Z.ai / BigModel) reports the quota reset time only in the error
    body — ``"Your limit will reset at 2026-08-16 05:42:29"`` — with no
    ``Retry-After`` header. The naive timestamp is Beijing time (UTC+8).
    Returns ``None`` when no timestamp is found or it is implausibly far
    in the future (guards against a misparsed date).
    """
    if not text:
        return None
    match = _RESET_AT_RE.search(text)
    if not match:
        return None
    try:
        reset = _dt.datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    reset = reset.replace(tzinfo=_BEIJING_TZ)
    delay = (reset - _dt.datetime.now(_dt.timezone.utc)).total_seconds()
    cap = (_MAX_LONG_WINDOW_RETRY_SECONDS if _LONG_WINDOW_RE.search(text)
           else _MAX_AUTO_RETRY_SECONDS)
    if delay > cap:
        return None
    return max(0.0, delay)


def _z_ai_error_details(text: str) -> tuple[str | None, str | None]:
    """Extract Z.ai's business error code and message from an error body."""
    try:
        error = json.loads(text).get("error")
    except (TypeError, ValueError, AttributeError):
        return None, None
    if not isinstance(error, dict):
        return None, None
    code = error.get("code")
    message = error.get("message")
    return (str(code) if code is not None else None,
            str(message) if message is not None else None)


def _kimi_quota_reset_delay(http: httpx.Client, base_url: str,
                            headers: collections.abc.Mapping[str, str]
                            ) -> float | None:
    """Return seconds until the exhausted Kimi quota window resets, or None.

    ``GET <base>/usages`` reports one entry per rate-limit window plus the
    subscription bucket, each with ``remaining`` and an ISO ``resetTime``.
    Only a window that is actually exhausted justifies waiting; the soonest
    such reset is returned. None when the endpoint is unreachable, no window
    is exhausted (the 403 then means something else), or the reset is
    implausibly far away.
    """
    url = base_url.rstrip("/").split("?", 1)[0] + "/usages"
    try:
        resp = http.get(url, headers={k: v for k, v in headers.items()
                                      if k.lower() != "content-type"},
                        timeout=30)
        if resp.status_code >= 400:
            return None
        data = resp.json()
    except (httpx.RequestError, ValueError):
        return None

    buckets = [entry.get("detail") or {} for entry in (data.get("limits") or [])]
    if isinstance(data.get("usage"), dict):
        buckets.append(data["usage"])

    now = _dt.datetime.now(_dt.timezone.utc)
    delays = []
    for bucket in buckets:
        try:
            remaining = int(str(bucket.get("remaining")))
        except (TypeError, ValueError):
            continue
        if remaining > 0:
            continue
        reset = _parse_iso_utc(bucket.get("resetTime"))
        if reset is None:
            continue
        delays.append(max(0.0, (reset - now).total_seconds()))
    if not delays:
        return None
    delay = min(delays)
    return None if delay > _MAX_AUTO_RETRY_SECONDS else delay


def _parse_iso_utc(value: object) -> "_dt.datetime | None":
    """Parse an ISO-8601 timestamp (``Z`` suffix included) as aware UTC."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed.astimezone(_dt.timezone.utc)


def _http_error(resp: httpx.Response) -> httpx.HTTPStatusError:
    """An HTTPError carrying the provider's body, not just the status line.

    ``resp.raise_for_status()`` produces "403 Client Error: Forbidden for
    url: …", which says nothing about *why*. Front-ends (the TUI) show only
    the exception, so the body — where every provider puts the reason —
    belongs in the message.
    """
    body = ""
    try:
        body = (resp.text or "").strip()
    except Exception:  # noqa: BLE001 — a consumed stream must not mask the error
        pass
    reason = getattr(resp, "reason_phrase", None) or "Error"
    url = getattr(resp, "url", None) or ""
    message = f"{resp.status_code} {reason} for url: {url}"
    if body:
        message += f" — {body[:2000]}"
    return httpx.HTTPStatusError(message, request=resp.request, response=resp)


def _retry_delay_seconds(headers: collections.abc.Mapping[str, str]) -> float | None:
    """Return the retry delay (seconds) a 429 response tells us to wait, or None.

    Checked in order of precedence: ``retry-after-ms``, ``retry-after``
    (RFC 7231 — either delta-seconds or an HTTP-date), then
    ``x-ratelimit-reset-requests``. Returns ``None`` when no header gives
    a usable, well-formed delay. (Z.ai's body-embedded delay is handled
    separately by :func:`_retry_delay_for_z_ai`.)
    """
    if headers.get("retry-after-ms"):
        try:
            return float(headers["retry-after-ms"]) / 1000
        except (TypeError, ValueError):
            pass
    if headers.get("retry-after"):
        raw = headers["retry-after"]
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            pass
        try:
            from email.utils import parsedate_to_datetime
            import datetime as _dt
            dt = parsedate_to_datetime(raw)
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=_dt.timezone.utc)
                delta = (dt - _dt.datetime.now(_dt.timezone.utc)).total_seconds()
                return max(0.0, delta)
        except (TypeError, ValueError):
            pass
    if headers.get("x-ratelimit-reset-requests"):
        try:
            return max(0.0, float(headers["x-ratelimit-reset-requests"]))
        except (TypeError, ValueError):
            pass
    return None


class _Function:
    __slots__ = ("name", "arguments")

    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _ToolCall:
    """One tool call as returned by the provider.

    ``type`` is ``"function"`` for standard JSON tool calls and ``"custom"``
    for OpenAI custom tool calls (``{"type": "custom", "custom": {...}}``),
    whose raw text input is kept in :data:`custom_input` (and mirrored into
    ``function.arguments`` so legacy readers still see it).

    ``extra`` holds provider-specific sibling fields of the call, which must
    be echoed back verbatim in the assistant history: Gemini 3 attaches a
    ``thought_signature`` under ``extra_content`` and rejects (400 "Function
    call is missing a thought_signature") any request whose history carries a
    function call without it, which is exactly the follow-up after a tool
    result.
    """

    __slots__ = ("id", "type", "function", "custom_input", "extra")

    def __init__(self, id: str, function: _Function,
                 type: str = "function", custom_input: str | None = None,
                 extra: dict[str, Any] | None = None) -> None:
        self.id = id
        self.type = type
        self.function = function
        # Raw text input for custom tool calls; None for function calls.
        self.custom_input = custom_input
        # Provider-specific fields to replay with the call (e.g. extra_content).
        self.extra = extra


class _Message:
    __slots__ = ("role", "content", "tool_calls")

    def __init__(self, role: str, content: str | None,
                 tool_calls: list[_ToolCall] | None) -> None:
        self.role = role
        self.content = content
        self.tool_calls = tool_calls


class _Choice:
    __slots__ = ("message",)

    def __init__(self, message: _Message) -> None:
        self.message = message


class _Usage:
    __slots__ = ("total_tokens", "prompt_tokens", "completion_tokens",
                 "cached_tokens", "cache_creation_tokens", "has_cache_proof",
                 "reasoning_tokens")

    def __init__(self, total_tokens: int = 0, prompt_tokens: int = 0,
                 completion_tokens: int = 0, cached_tokens: int = 0,
                 cache_creation_tokens: int = 0,
                 has_cache_proof: bool = False, reasoning_tokens: int = 0) -> None:
        self.total_tokens = total_tokens
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        # OpenAI nests this under completion_tokens_details; Azure may report
        # it directly in usage. It is a completion subset, never extra total.
        self.reasoning_tokens = reasoning_tokens
        # cached_tokens = portion of prompt_tokens served from a prefix cache
        # (OpenAI: usage.prompt_tokens_details.cached_tokens; Anthropic cache reads).
        self.cached_tokens = cached_tokens
        # cache_creation_tokens = tokens written to the cache this call
        # (Anthropic-specific; surfaced by claude-haiku-completions.py).
        self.cache_creation_tokens = cache_creation_tokens
        # True when the provider returned an explicit cache-read or cache-write field.
        self.has_cache_proof = has_cache_proof


class _Response:
    __slots__ = ("choices", "usage", "provider", "reasoning")

    def __init__(self, choices: list[_Choice], usage: _Usage,
                 provider: str | None = None) -> None:
        self.choices = choices
        self.usage = usage
        # OpenRouter reports which upstream provider served the request.
        self.provider = provider
        # Reasoning trace: assembled from the stream, or from the thinking
        # parts of a list-shaped content; None when there is none.
        self.reasoning: str | None = None


# Keys agentknit records on a message for itself: when it was appended, who
# wrote it, and that it is a compaction summary or a loop handoff. Strict
# providers (Mistral) answer 422 for any key they do not know.
_PRIVATE_MESSAGE_KEYS = frozenset({"ts", "sender", "compacted_summary", "loop_handoff"})


def wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return *messages* without agentknit's private keys, as a provider gets them."""
    return [{k: v for k, v in m.items() if k not in _PRIVATE_MESSAGE_KEYS} for m in messages]


class _Completions:
    def __init__(self, client: "OpenAI") -> None:
        self._client = client

    def _build_url_and_headers(self) -> tuple[str, dict[str, str]]:
        base = self._client._base_url.rstrip("/")
        if "?" in base:
            _path, _qs = base.split("?", 1)
            url = _path + "/chat/completions?" + _qs
        else:
            url = base + "/chat/completions"
        auth_hdr = self._client._auth_header
        auth_val = (self._client._api_key if auth_hdr != "Authorization"
                    else f"Bearer {self._client._api_key}")
        # X-Title is the OpenRouter-style attribution header: gateways and
        # routers use it to label traffic by client. agentknit sets it so
        # per-agent token accounting can tell agentknit traffic apart from
        # claude-cli / codex_cli_rs (which identify via User-Agent).
        headers = {auth_hdr: auth_val, "Content-Type": "application/json",
                   "X-Title": "agentknit"}
        extra_headers = getattr(self._client, "_extra_headers", None)
        if extra_headers:
            headers.update(extra_headers)
        return url, headers

    def _retry_post(self, url: str, headers: dict[str, str], payload: dict[str, Any],
                    stream: bool = False, on_rate_limit_wait: "Callable[..., None] | None" = None,
                    on_request_attempt: "Callable[[Any], None] | None" = None,
                    read_timeout_retries: int = 0,
                    deadline: _Deadline | None = None) -> httpx.Response:
        server_error_retries = 0
        connect_error_retries = 0
        quota_retries = 0
        while True:
            _check_deadline_budget(deadline)
            self._client._rate_limiter.acquire()
            try:
                if on_request_attempt is not None:
                    on_request_attempt({"payload": payload})
                request = self._client._http.build_request(
                    "POST", url, headers=headers, json=payload)
                _bound_read_timeout(request, self._client._http.timeout, deadline)
                # A non-streaming body is read by httpx inside send(), which
                # would bypass the completion deadline; send lazily and read
                # it below instead. Without a deadline the old eager send is
                # kept, so a caller that never sets one sees no change.
                lazy = stream or deadline is not None
                resp = self._client._http.send(request, stream=lazy)
                if lazy and (resp.status_code >= 400 or not stream):
                    # An errored streaming response is handled below via
                    # resp.text/.json(), which httpx forbids on an unread
                    # stream — read it now while the 2xx path stays lazy
                    # for iter_lines().
                    _read_body(resp, deadline)
            except httpx.ReadTimeout:
                retry = self._should_retry_read_timeout(read_timeout_retries)
                if retry is None:
                    raise
                read_timeout_retries, delay = retry
                _check_deadline_budget(deadline, delay)
                _count_retry(deadline)
                print(
                    f"  [read-timeout] request/stream timed out (no response or "
                    f"no SSE line for too long) — retry "
                    f"{read_timeout_retries}/{_MAX_READ_TIMEOUT_RETRIES} in {delay // 60}m …",
                    flush=True,
                )
                time.sleep(delay)
                continue
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if connect_error_retries >= _MAX_CONNECT_ERROR_RETRIES:
                    raise
                connect_error_retries += 1
                delay = _CONNECT_ERROR_INITIAL_DELAY_SECONDS * (2 ** (connect_error_retries - 1))
                _check_deadline_budget(deadline, delay)
                _count_retry(deadline)
                print(
                    f"  [connect-error] {type(exc).__name__}: {exc} — retry "
                    f"{connect_error_retries}/{_MAX_CONNECT_ERROR_RETRIES} in {delay}s …",
                    flush=True,
                )
                time.sleep(delay)
                continue
            if resp.status_code in _RETRYABLE_STATUS_CODES:
                if server_error_retries >= _MAX_SERVER_ERROR_RETRIES:
                    print(f"  [HTTP {resp.status_code}] {resp.text[:2000]}", flush=True)
                    raise _http_error(resp)
                server_error_retries += 1
                server_delay: float | None = _retry_delay_seconds(resp.headers)
                delay = (server_delay if server_delay is not None
                         else _SERVER_ERROR_INITIAL_DELAY_SECONDS * (2 ** (server_error_retries - 1)))
                _check_deadline_budget(deadline, delay)
                _count_retry(deadline)
                print(
                    f"  [HTTP {resp.status_code}] transient server error — retry "
                    f"{server_error_retries}/{_MAX_SERVER_ERROR_RETRIES} in {delay:.0f}s …",
                    flush=True,
                )
                time.sleep(delay)
                continue
            if resp.status_code == 429:
                host = (self._client.base_url.host or "").lower()
                # Reading the body consumes the stream — only do it for the
                # one provider family known to hide the reset time there.
                is_z_ai = any(h in host for h in _ZHIPU_HOSTS)
                retry_429: float | None = _retry_delay_seconds(resp.headers)
                if retry_429 is None and is_z_ai:
                    retry_429 = _retry_delay_for_z_ai(resp.text)
                if retry_429 is None:
                    # No header or body told us when it's safe to retry —
                    # guessing a delay risks looping forever against a hard
                    # block. Surface a typed error instead so the caller
                    # (CLI/TUI) can show a clear message and stop.
                    error_code, error_message = (
                        _z_ai_error_details(resp.text) if is_z_ai else (None, None)
                    )
                    raise RateLimitError(
                        "Rate limited (HTTP 429) and the server did not "
                        "specify a retry delay (no Retry-After / "
                        "retry-after-ms / x-ratelimit-reset-requests "
                        "header and no reset time in the response body) "
                        "— stopping instead of retrying blindly.",
                        headers=dict(resp.headers),
                        error_code=error_code,
                        error_message=error_message,
                    )
                self._sleep_until_reset(retry_429, on_rate_limit_wait)
                if deadline is not None:
                    # A provider-dictated wait is not model time: push the
                    # deadline past it so the retry-until-reset behaviour
                    # survives the completion cap.
                    deadline.extend(retry_429)
                    _count_retry(deadline)
                continue
            if resp.status_code == 403:
                # A 403 is normally "not allowed", but Kimi's Coding Plan
                # endpoint uses it for an exhausted quota window too — the
                # same condition other providers report as 429. Ask the
                # provider when the window resets; wait only if it says one
                # is actually exhausted, and never blindly.
                host = (self._client.base_url.host or "").lower()
                retry_403: float | None = _retry_delay_seconds(resp.headers)
                if retry_403 is None and any(h in host for h in _KIMI_HOSTS):
                    retry_403 = _kimi_quota_reset_delay(self._client._http,
                                                        self._client._base_url, headers)
                if retry_403 is not None and quota_retries < _MAX_QUOTA_RETRIES:
                    quota_retries += 1
                    self._sleep_until_reset(retry_403, on_rate_limit_wait,
                                            label="quota exhausted (HTTP 403)",
                                            body=resp.text)
                    if deadline is not None:
                        deadline.extend(retry_403)
                        _count_retry(deadline)
                    continue
                body = (resp.text or "").strip()
                if retry_403 is not None or _QUOTA_DENIAL_RE.search(body):
                    raise RateLimitError(
                        "Quota exhausted (HTTP 403) and the window did not "
                        "reopen in time — stopping instead of retrying "
                        f"blindly. Provider said: {body[:2000] or '(no body)'}",
                        status_code=403,
                        headers=dict(resp.headers),
                        error_message=body[:2000] or None,
                    )
                raise _http_error(resp)
            return resp

    @staticmethod
    def _should_retry_read_timeout(retries: int) -> "tuple[int, float] | None":
        """Return ``(new_retry_count, delay)`` for one more read-timeout
        retry, or ``None`` when the budget is exhausted."""
        if retries >= _MAX_READ_TIMEOUT_RETRIES:
            return None
        return retries + 1, _READ_TIMEOUT_INITIAL_DELAY_SECONDS * (2 ** retries)

    @staticmethod
    def _sleep_until_reset(delay: float,
                           on_rate_limit_wait: "Callable[..., None] | None",
                           label: str = "rate-limited",
                           body: str | None = None) -> None:
        """Announce a provider-dictated wait, then sleep through it.

        When the provider pins the reset time it also shows its own reason
        (the first 200 chars of the error body): an empty wait line is the
        one pause the operator cannot tell apart from a stalled stream.
        """
        resume_at = _dt.datetime.now().astimezone() + _dt.timedelta(seconds=delay)
        fmt = (f"  [{label}] waiting {delay:.1f}s "
               f"(resuming at {resume_at.strftime('%H:%M:%S %Z')}) …")
        if body:
            reason = " ".join((body or "").split())[:200]
            if reason:
                fmt += f" — {reason}"
        if on_rate_limit_wait is not None:
            on_rate_limit_wait(delay, resume_at, fmt)
        print(fmt, flush=True)
        time.sleep(delay)

    def create(self, *, model: str, messages: list[dict[str, Any]], temperature: float = 0,
               tools: list[dict[str, Any]] | None = None, tool_choice: str | None = None,
               user: str | None = None, extra_body: dict[str, Any] | None = None,
               max_tokens: int | None = None,
               on_content_delta: "Callable[[str], None] | None" = None,
               on_reasoning_delta: "Callable[[str], None] | None" = None,
               on_raw_response: "Callable[[Any], None] | None" = None,
               on_request_attempt: "Callable[[Any], None] | None" = None,
               on_rate_limit_wait: "Callable[..., None] | None" = None) -> _Response:
        payload: dict[str, Any] = {"model": model, "messages": wire_messages(messages),
                         "temperature": temperature}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if user is not None:
            payload["user"] = user
        if extra_body:
            payload.update(extra_body)

        url, headers = self._build_url_and_headers()
        # getattr: test doubles and older callers build a client without the
        # attribute; absent means "no cap", the historical behaviour.
        completion_timeout = getattr(self._client, "_completion_timeout", None)
        deadline = _Deadline(completion_timeout) if completion_timeout else None

        if on_content_delta is not None:
            return self._create_streaming(url, headers, payload,
                                          on_content_delta, on_reasoning_delta,
                                          on_rate_limit_wait, on_raw_response,
                                          on_request_attempt, deadline)

        resp = self._retry_post(url, headers, payload, on_rate_limit_wait=on_rate_limit_wait,
                                on_request_attempt=on_request_attempt,
                                deadline=deadline)
        if resp.status_code >= 400:
            print(f"  [HTTP {resp.status_code}] {resp.text[:2000]}", flush=True)
            raise _http_error(resp)
        data = resp.json()
        if on_raw_response is not None:
            on_raw_response({"kind": "payload", "payload": data})
        return _parse_response(data)

    def _create_streaming(self, url: str, headers: dict[str, str], payload: dict[str, Any],
                          on_content_delta: "Callable[[str], None] | None" = None,
                          on_reasoning_delta: "Callable[[str], None] | None" = None,
                          on_rate_limit_wait: "Callable[..., None] | None" = None,
                          on_raw_response: "Callable[[Any], None] | None" = None,
                          on_request_attempt: "Callable[[Any], None] | None" = None,
                          deadline: _Deadline | None = None) -> _Response:
        payload = {**payload, "stream": True,
                   # Chat-completions servers only attach usage to a stream
                   # when asked; without it the final chunk carries no usage
                   # and cache accounting looks permanently absent (observed
                   # on Kimi k3: cached_tokens is top-level and nested in the
                   # non-streaming body, missing entirely from SSE chunks).
                   "stream_options": {"include_usage": True}}
        read_timeout_retries = 0

        while True:
            assembled_content = ""
            assembled_reasoning = ""
            assembled_tool_calls: dict[int, dict[str, Any]] = {}
            usage_data: dict[str, Any] = {}

            # _retry_post loops internally while a retryable 429 is seen, and
            # raises RateLimitError for a non-retryable one — it never returns
            # a 429 response here.
            resp = self._retry_post(url, headers, payload, stream=True,
                                    on_rate_limit_wait=on_rate_limit_wait,
                                    on_request_attempt=on_request_attempt,
                                    read_timeout_retries=read_timeout_retries,
                                    deadline=deadline)
            if resp.status_code >= 400:
                print(f"  [HTTP {resp.status_code}] {resp.text[:2000]}", flush=True)
                raise _http_error(resp)

            try:
                watchdog = _StallWatchdog(resp, deadline=deadline)
                watchdog.start()
                try:
                    for raw_line in resp.iter_lines():
                        watchdog.beat()
                        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                        if on_raw_response is not None:
                            on_raw_response({"kind": "sse", "line": line})
                        if not line:
                            continue
                        if line == "data: [DONE]":
                            break
                        if not line.startswith("data: "):
                            continue
                        try:
                            chunk = json.loads(line[6:])
                        except json.JSONDecodeError:
                            continue

                        if chunk.get("usage"):
                            usage_data = chunk["usage"]

                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}

                            content_piece, thought = _split_content(delta.get("content"))

                            # reasoning_content (nvidia/stepfun), reasoning
                            # (OpenRouter) or thinking parts (Mistral)
                            reasoning_piece = (delta.get("reasoning_content")
                                               or delta.get("reasoning") or thought)
                            if reasoning_piece and on_reasoning_delta:
                                assembled_reasoning += reasoning_piece
                                on_reasoning_delta(reasoning_piece)

                            if content_piece:
                                assembled_content += content_piece
                                if on_content_delta:
                                    on_content_delta(content_piece)

                            for tc_delta in delta.get("tool_calls") or []:
                                idx = tc_delta.get("index", 0)
                                if idx not in assembled_tool_calls:
                                    assembled_tool_calls[idx] = {
                                        "id": "", "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    }
                                entry = assembled_tool_calls[idx]
                                if tc_delta.get("id"):
                                    entry["id"] += tc_delta["id"]
                                # Provider extras (Gemini's thought_signature
                                # under extra_content) arrive as an opaque
                                # blob in one delta; keep it for the replay.
                                for key, value in tc_delta.items():
                                    if key not in _TOOL_CALL_KNOWN_KEYS:
                                        entry[key] = value
                                custom_delta = tc_delta.get("custom") or {}
                                if custom_delta:
                                    # Custom tool call streamed as deltas: input
                                    # fragments arrive under custom.input.
                                    entry["type"] = "custom"
                                    entry.setdefault("custom", {"name": "", "input": ""})
                                    if custom_delta.get("name"):
                                        entry["custom"]["name"] += custom_delta["name"]
                                    if custom_delta.get("input"):
                                        entry["custom"]["input"] += custom_delta["input"]
                                    continue
                                fn = tc_delta.get("function") or {}
                                if fn.get("name"):
                                    entry["function"]["name"] += fn["name"]
                                if fn.get("arguments"):
                                    entry["function"]["arguments"] += fn["arguments"]
                finally:
                    watchdog.stop()
            except Exception as exc:
                # The watchdog aborts the socket, which surfaces here as a
                # transport error (ReadError/RemoteProtocolError), not as the
                # ReadTimeout a stall used to raise. A deadline is final; a
                # stall is swallowed so control reaches the shared retry path
                # below, exactly as the old close()-based watchdog did.
                if watchdog.reason == "deadline":
                    assert deadline is not None
                    raise _completion_timeout_error(
                        deadline, assembled_reasoning + assembled_content) from None
                if watchdog.reason is None:
                    # The request's own read timeout, with the budget spent:
                    # the wait for the provider's bytes was bounded by what
                    # was left of the cap, so this is the cap being reached.
                    if (deadline is not None and deadline.exceeded()
                            and isinstance(exc, httpx.ReadTimeout)):
                        raise _completion_timeout_error(
                            deadline, assembled_reasoning + assembled_content) from None
                    raise
            finally:
                resp.close()

            if not watchdog.fired():
                break

            if watchdog.reason == "deadline":
                # The completion outlived its cap: a retry would only start
                # another full-length wait, so surface it now.
                assert deadline is not None
                raise _completion_timeout_error(
                    deadline, assembled_reasoning + assembled_content) from None

            # The stream stalled mid-response: retry it like a pre-response
            # read timeout, sharing the same budget. The retry starts a fresh
            # request, so the assembled_* state from the dead attempt is
            # discarded — the model regenerates from scratch.
            retry = self._should_retry_read_timeout(read_timeout_retries)
            if retry is None:
                raise StreamStallError(
                    watchdog.stall_timeout,
                    assembled_reasoning + assembled_content) from None
            read_timeout_retries, delay = retry
            _check_deadline_budget(deadline, delay)
            _count_retry(deadline)
            print(
                f"  [read-timeout] stream stalled (no SSE line for "
                f"{watchdog.stall_timeout:.0f}s) — retry "
                f"{read_timeout_retries}/{_MAX_READ_TIMEOUT_RETRIES} in {delay // 60}m …",
                flush=True,
            )
            time.sleep(delay)

        tool_calls_list = [assembled_tool_calls[i]
                           for i in sorted(assembled_tool_calls)] or None
        data = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": assembled_content or None,
                    "tool_calls": tool_calls_list,
                }
            }],
            "usage": usage_data,
        }
        parsed = _parse_response(data)
        parsed.reasoning = assembled_reasoning or None
        return parsed


# Fields of a chat-completions tool call that agentknit interprets itself.
# Anything else (Gemini's ``extra_content.google.thought_signature``) belongs
# to the provider and is carried through to the next request unchanged.
_TOOL_CALL_KNOWN_KEYS = frozenset({"id", "index", "type", "function", "custom"})


def _parse_tool_call(tc: dict[str, Any]) -> _ToolCall:
    """Build a _ToolCall from one raw chat-completions tool_call dict.

    Supports both shapes:

    - function call: ``{"type": "function", "function": {"name", "arguments"}}``
    - custom call:   ``{"type": "custom", "custom": {"name", "input": "<raw text>"}}``

    For custom calls the raw input is kept in ``custom_input`` and mirrored
    into ``function.arguments`` so readers that only look at ``function``
    still see the payload.
    """
    extra = {key: value for key, value in tc.items()
             if key not in _TOOL_CALL_KNOWN_KEYS}
    fn = tc.get("function") or {}
    custom = tc.get("custom") or {}
    if custom:
        raw_input = custom.get("input", "")
        if not isinstance(raw_input, str):
            raw_input = json.dumps(raw_input, ensure_ascii=False)
        return _ToolCall(
            id=tc.get("id", ""),
            function=_Function(name=custom.get("name", ""), arguments=raw_input),
            type="custom",
            custom_input=raw_input,
            extra=extra or None,
        )
    return _ToolCall(
        id=tc.get("id", ""),
        function=_Function(
            name=fn.get("name", ""),
            arguments=fn.get("arguments", "{}"),
        ),
        extra=extra or None,
    )


def _split_content(content: Any) -> tuple[Any, str]:
    """Return ``(text, reasoning)`` for a message or delta ``content``.

    Usually a string, returned as is. Mistral sends a list of typed parts for
    reasoning models: ``{"type": "thinking", "thinking": [text parts]}`` and
    ``{"type": "text", "text": ...}``.
    """
    if not isinstance(content, list):
        return content, ""
    text = ""
    reasoning = ""
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "thinking":
            inner = part.get("thinking")
            reasoning += inner if isinstance(inner, str) else (_split_content(inner)[0] or "")
        else:
            text += part.get("text") or ""
    return text or None, reasoning


def _parse_response(data: dict[str, Any]) -> _Response:
    """Build a _Response from a parsed OpenAI-format dict (shared by HTTP and subprocess)."""
    choices = []
    reasoning = ""
    for c in data.get("choices", []):
        m = c.get("message", {})
        raw_tcs = m.get("tool_calls")
        tool_calls = None
        if raw_tcs:
            tool_calls = [_parse_tool_call(tc) for tc in raw_tcs]
        content, thought = _split_content(m.get("content"))
        reasoning = reasoning or thought
        choices.append(_Choice(_Message(
            role=m.get("role", "assistant"),
            content=content,
            tool_calls=tool_calls,
        )))
    u = data.get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    completion_details = u.get("completion_tokens_details") or {}
    cached_candidates = [
        details.get("cached_tokens"),
        u.get("cache_read_input_tokens"),
        u.get("cache_read_tokens"),
        details.get("cache_read_tokens"),
        details.get("cache_read_input_tokens"),
    ]
    cache_creation_candidates = [
        u.get("cache_creation_input_tokens"),
        u.get("cache_write_tokens"),
        details.get("cache_write_tokens"),
        details.get("cache_creation_input_tokens"),
    ]
    cached_tokens = next((int(v) for v in cached_candidates if v is not None), 0)
    cache_creation = next((int(v) for v in cache_creation_candidates if v is not None), 0)
    has_cache_proof = any(v is not None for v in [*cached_candidates, *cache_creation_candidates])
    response = _Response(choices, _Usage(
        total_tokens=u.get("total_tokens", 0) or 0,
        prompt_tokens=u.get("prompt_tokens", 0) or 0,
        completion_tokens=u.get("completion_tokens", 0) or 0,
        reasoning_tokens=int(completion_details.get("reasoning_tokens")
                             or u.get("reasoning_tokens") or 0),
        cached_tokens=cached_tokens,
        cache_creation_tokens=cache_creation,
        has_cache_proof=has_cache_proof,
    ), provider=data.get("provider"))
    if reasoning:
        response.reasoning = reasoning
    return response


class _Chat:
    def __init__(self, client: "OpenAI") -> None:
        self.completions = _Completions(client)


DEFAULT_SUBPROCESS_TIMEOUT = 300.0
"""Seconds a `run://` backend may take for one completion."""


class _BaseURL:
    """Exposes .host so agent_probe can check for openrouter.ai."""

    def __init__(self, url: str) -> None:
        self.host = urllib.parse.urlparse(url).hostname or ""


class OpenAI:
    # Class-level rate limiter shared across all instances targeting the same
    # base URL.  NVIDIA NIM free-tier endpoints are limited to 40 RPM.
    _rate_limiters: dict[str, RateLimiter] = {}
    _rate_limiters_lock = threading.Lock()

    @classmethod
    def _get_rate_limiter(cls, base_url: str, max_rpm: int = 40) -> RateLimiter:
        """Return a per-base-url RateLimiter (shared across instances)."""
        with cls._rate_limiters_lock:
            if base_url not in cls._rate_limiters:
                cls._rate_limiters[base_url] = RateLimiter(max_rpm)
            return cls._rate_limiters[base_url]

    def __init__(self, *, api_key: str, base_url: str, auth_header: str = "Authorization",
                 max_rpm: int = 40, extra_headers: dict[str, str] | None = None,
                 timeout: float = 300.0,
                 completion_timeout: float | None = None) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._auth_header = auth_header
        self._extra_headers = dict(extra_headers) if extra_headers else None
        self._timeout = timeout
        # Cap on the model time of one completion (the spec's
        # ``command_timeout``, the same field that bounds a run://
        # subprocess; a wait the provider asks for is added on top).
        # ``timeout`` above is per socket read and cannot bound a response
        # that keeps trickling; None keeps the historical unbounded behaviour.
        self._completion_timeout = completion_timeout
        # http2=True negotiates HTTP/2 with providers that offer it via ALPN
        # (all four in-use endpoints do) and falls back to HTTP/1.1
        # transparently with those that don't. One persistent client per
        # instance also means repeated calls reuse the connection instead of
        # paying a fresh TCP+TLS handshake each time.
        self._http = httpx.Client(http2=True, timeout=timeout)
        self.base_url = _BaseURL(base_url)
        self.chat = _Chat(self)
        # Acquire a per-base-url rate limiter (default 40 RPM for NVIDIA NIM).
        self._rate_limiter = self._get_rate_limiter(base_url, max_rpm)


# ── subprocess backend ────────────────────────────────────────────────────────

class _SubprocessCompletions:
    def __init__(self, client: "SubprocessOpenAI") -> None:
        self._client = client

    def create(self, *, model: str, messages: list[dict[str, Any]], temperature: float = 0,
               tools: list[dict[str, Any]] | None = None, tool_choice: str | None = None,
               user: str | None = None, extra_body: dict[str, Any] | None = None,
               max_tokens: int | None = None,
               on_content_delta: "Callable[[str], None] | None" = None,
               on_reasoning_delta: "Callable[[str], None] | None" = None,
               on_raw_response: "Callable[[Any], None] | None" = None,
               on_request_attempt: "Callable[[Any], None] | None" = None,
               on_rate_limit_wait: "Callable[..., None] | None" = None) -> _Response:
        # No HTTP retry loop here — the subprocess binary owns its own
        # rate-limit handling, so on_rate_limit_wait is accepted but unused.
        payload: dict[str, Any] = {"messages": wire_messages(messages), "temperature": temperature}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        # Strip run:// model identifiers so the binary uses its own default.
        if not model.startswith("run://"):
            payload["model"] = model
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if user is not None:
            payload["user"] = user
        if extra_body:
            payload.update(extra_body)

        if on_request_attempt is not None:
            on_request_attempt({"payload": payload})
        child_env = None
        if self._client._env:
            child_env = {**os.environ, **self._client._env}
        proc = subprocess.run(
            self._client._command,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=self._client._timeout or DEFAULT_SUBPROCESS_TIMEOUT,
            env=child_env,
        )
        if proc.stderr:
            print(f"  [subprocess stderr] {proc.stderr}", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Binary {self._client._binary_path!r} exited {proc.returncode}: "
                f"{proc.stderr}"
            )
        data = json.loads(proc.stdout)
        # The parsed response drops fields it does not know; a subprocess
        # backend may stamp provenance on the payload (best-effort-completions
        # adds `best_effort: {tier, backend, model}`), and the session journal
        # needs the raw dict to record which model actually answered.
        self._client._last_raw = data
        if on_raw_response is not None:
            on_raw_response({"kind": "subprocess", "stdout": proc.stdout,
                             "stderr": proc.stderr})
        return _parse_response(data)


class _SubprocessChat:
    def __init__(self, client: "SubprocessOpenAI") -> None:
        self.completions = _SubprocessCompletions(client)


class SubprocessOpenAI:
    """Client that routes completions to a local binary via stdin/stdout.

    ``binary_path`` may be a bare path or a full argument vector. A vector lets
    a spec parameterise its backend -- ``["my-shim", "--model", "grok-4.6"]`` --
    instead of the launcher having to smuggle the value through a process-wide
    environment variable, which would also make two models in one process
    impossible.

    ``env`` adds variables for the child only, leaving ``os.environ`` alone.
    """

    def __init__(
        self,
        binary_path: "str | list[str]",
        *,
        env: "dict[str, str] | None" = None,
        timeout: "float | None" = None,
    ) -> None:
        self._command: list[str] = (
            [binary_path] if isinstance(binary_path, str) else list(binary_path)
        )
        # Kept for backward compatibility: callers and tests read _binary_path.
        self._binary_path = self._command[0]
        # The last raw payload the child produced. _parse_response drops fields
        # it does not know, and a backend's provenance stamp
        # (best-effort-completions adds `best_effort`) is exactly such a field,
        # so the journal reads it from here.
        self._last_raw: dict[str, Any] | None = None
        self._env = dict(env) if env else None
        self._timeout = timeout
        self.base_url = _BaseURL("")   # empty host → no openrouter-specific headers
        self.chat = _SubprocessChat(self)
