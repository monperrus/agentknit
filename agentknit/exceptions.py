"""Typed exceptions for agentknit."""


class AgentProbeError(Exception):
    """Base class for all agentknit exceptions."""


class AuthenticationError(AgentProbeError):
    """Raised when an API key or auth token cannot be obtained."""


class AgentSpecDisabledError(AgentProbeError):
    """Raised when an agent spec has ``disabled: true`` set."""

    def __init__(self, message: str, *, comment: str = "") -> None:
        super().__init__(message)
        self.comment = comment


class AgentSpecInvalidError(AgentProbeError):
    """Raised when a spec is missing required fields (e.g. inferred_tool_schema)."""

    def __init__(self, message: str, *, model: str = "") -> None:
        super().__init__(message)
        self.model = model


class PricingLimitExceededError(AgentProbeError):
    """Raised when the live model price exceeds the schema-defined limit."""

    def __init__(self, message: str, *, model: str, direction: str,
                 current_price: float, limit: float) -> None:
        super().__init__(message)
        self.model         = model
        self.direction     = direction
        self.current_price = current_price
        self.limit         = limit


class ContextWindowExceededError(AgentProbeError):
    """Raised (or detected) when the provider rejects the request because the
    prompt exceeds the model's token limit (typically HTTP 400/413).

    This is a per-request fit problem, not a rate limit: retrying the same
    payload can never succeed.  The agent loop treats it as a signal to
    compact the history and retry immediately.
    """

    def __init__(self, message: str, *, status_code: int = 400,
                 requested_tokens: int | None = None,
                 limit_tokens: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.requested_tokens = requested_tokens
        self.limit_tokens = limit_tokens


class CacheProofError(AgentProbeError):
    """Raised when strict cache-proof mode does not observe a cache hit."""


class RateLimitError(AgentProbeError):
    """Raised when the server returns HTTP 429 with no usable retry delay.

    A retry is only attempted automatically when the response tells us
    *when* it's safe to retry (``Retry-After``, ``retry-after-ms``, or
    ``x-ratelimit-reset-requests``). Without one of those headers we have
    no basis for guessing a delay, so the call is aborted instead of
    looping forever.
    """

    def __init__(self, message: str, *, status_code: int = 429,
                 headers: "dict[str, str] | None" = None, error_code: str | None = None,
                 error_message: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}
        # Provider business-error details, when the response exposes them.
        self.error_code = error_code
        self.error_message = error_message


class CompletionTimeoutError(AgentProbeError):
    """Raised when one model completion exceeds its cap on model time.

    The cap is the spec's ``command_timeout`` (the same field that bounds a
    ``run://`` subprocess), applied to an HTTP completion as a deadline on
    model time: a wait the provider asked for (429, quota window) extends
    it. Without it a streaming response that keeps trickling SSE lines (or
    a non-streaming one that never returns) can hold a turn open
    indefinitely: httpx's ``timeout`` is per socket read, and the SSE stall
    watchdog only fires on silence, so neither bounds the total duration.

    The attributes say what happened before the error, so an operator can
    tell a slow model from a provider that kept agentknit waiting:

    * ``timeout``: the cap, in seconds.
    * ``received_chars``: length of the text the model produced before it.
    * ``retries``: requests sent again before the error (read timeout,
      connect error, server error, rate limit, quota, stalled stream).
    * ``provider_wait_seconds``: time spent in waits the provider asked for.
    * ``budget_exhausted_before_send``: True when the cap was not reached
      and a retry was dropped because its delay no longer fit the budget.
    """

    def __init__(self, message: str, *, timeout: float,
                 received_chars: int = 0, retries: int = 0,
                 provider_wait_seconds: float = 0.0,
                 budget_exhausted_before_send: bool = False) -> None:
        super().__init__(message)
        self.timeout = timeout
        self.received_chars = received_chars
        self.retries = retries
        self.provider_wait_seconds = provider_wait_seconds
        self.budget_exhausted_before_send = budget_exhausted_before_send
