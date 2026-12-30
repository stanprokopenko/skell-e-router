"""Controlled provider diagnostics shared by the router's public boundaries."""

import re

_MESSAGES = {
    "authentication": "Provider authentication failed. Check the configured credential.",
    "permission": "Provider permission denied. Check account access.",
    "rate_limit": "Provider rate limit or quota exceeded.",
    "timeout": "Provider request timed out.",
    "connection": "Provider connection failed.",
    "invalid_request": "Provider rejected the request.",
    "unavailable": "Provider service is unavailable.",
    "dependency": "A required provider dependency is unavailable.",
    "provider_error": "Provider request failed.",
    "malformed_response": "Provider returned a malformed response.",
    "cancelled": "Cancelled before a request was sent.",
    "tls": "Provider secure connection could not be set up or verified.",
}

# Newer Claude models sign each thinking block over the system prompt, the
# tools and every message in front of it. When one of those changed since, they
# can refuse the request with a 400 that is known only by this phrase.
# https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation
_BOUND_ELSEWHERE = "bound to a different conversation"

# The input is longer than the model takes. There is no shared code for it, so
# in order: OpenAI (code, words), Anthropic (tokens, and the size of the whole
# request with a 413), Google, xAI. A max_tokens that is too large is not one.
_INPUT_TOO_LONG = re.compile(
    "context_length_exceeded|input exceeds the context window|prompt is too long|request_too_large"
    r"|input token count\b.{0,40}\bexceeds the maximum number of tokens|input_too_large", re.IGNORECASE)


class MalformedProviderResponse(Exception):
    """A provider finished a generation by reporting its own output as malformed.

    Carries only values the router sets itself, so provider_error can report them.
    """

    def __init__(self, finish_reason: str, attempts: int, partial_output: bool = False):
        super().__init__(finish_reason)
        self.finish_reason = finish_reason
        self.attempts = attempts
        self.partial_output = partial_output


class CancelledBeforeRequest(Exception):
    """The caller's cancel_event was set, so the next request was not sent."""


class MalformedProviderSuccess(Exception):
    """A provider answered with success, but the body is not a usable answer.

    Carries nothing. The request was answered and may be billed, so the
    caller that raises it marks the failure not retryable.
    """


class ProviderTLSError(Exception):
    """The secure connection could not be set up or verified: a certificate
    or hostname that fails the check, or no shared protocol version or cipher.

    Carries nothing. Kept apart from a dropped connection: it fails the same
    way on the next try, so it is not retryable and it is not an outage.
    """


def _status_code(exc):
    # Provider properties and non-integer values are untrusted too. Never render
    # them, their exception type names, response bodies, headers, or error notes.
    try:
        for obj, field in ((exc, "status_code"), (exc, "code"),
                           (getattr(exc, "response", None), "status_code")):
            value = getattr(obj, field, None)
            if type(value) is int and 100 <= value <= 599:
                return value
    except Exception:
        pass
    return None


def provider_error(exc, error_type, *, code="PROVIDER_ERROR", details=None):
    """Build a fresh error using only fixed categories and an HTTP status number.

    Do not copy the provider exception or call str/repr on it. Replacement of
    known keys cannot cover escaped, truncated, or otherwise encoded secrets.
    """
    if isinstance(exc, MalformedProviderResponse):
        safe_details = dict(details or {})
        safe_details.update(category="malformed_response", finish_reason=exc.finish_reason,
                            attempts=exc.attempts, partial_output=exc.partial_output)
        return error_type(code=code, message=_MESSAGES["malformed_response"], details=safe_details)
    if isinstance(exc, CancelledBeforeRequest):
        return error_type(code="CANCELLED", message=_MESSAGES["cancelled"], details=dict(details or {}))
    status = _status_code(exc)
    name = type(exc).__name__.lower()
    if isinstance(exc, ProviderTLSError):
        category = "tls"
    elif isinstance(exc, MalformedProviderSuccess):
        category = "malformed_response"
    elif status == 401 or "authentication" in name:
        category = "authentication"
    elif status == 403 or "permission" in name:
        category = "permission"
    elif status == 429 or "ratelimit" in name:
        category = "rate_limit"
    elif status in (408, 504) or "timeout" in name:
        category = "timeout"
    elif "connection" in name or "connecterror" in name:
        category = "connection"
    elif status is not None and status >= 500:
        category = "unavailable"
    elif status is not None and status >= 400:
        category = "invalid_request"
    elif isinstance(exc, ImportError):
        category = "dependency"
    else:
        category = "provider_error"
    safe_details = dict(details or {})
    safe_details["category"] = category
    if status is not None:
        safe_details["status_code"] = status
    if status == 400 and _BOUND_ELSEWHERE in str(getattr(exc, "message", "")):
        # The caller decides: drop_mismatched_thinking=True on the next try.
        safe_details["thinking_prefix_mismatch"] = True
    if status in (400, 413) and (name == "contextwindowexceedederror"
                                 or _INPUT_TOO_LONG.search(str(getattr(exc, "message", "")))):
        # The same request fails again. The caller has to send less.
        safe_details["context_overflow"] = True
    return error_type(code=code, message=_MESSAGES[category], details=safe_details)


def call_provider(call, error_type, *, code="PROVIDER_ERROR", details=None):
    """Raise after leaving except so the raw exception is not even __context__."""
    try:
        return call()
    except Exception as exc:
        error = provider_error(exc, error_type, code=code, details=details)
    raise error from None


class _SafeIterator:
    """Forward iteration and explicit close without closing on temporary access."""

    def __init__(self, iterator, error_type, code, details):
        self._error_type, self._code, self._details = error_type, code, details
        self._iterator = self._call(lambda: iter(iterator))

    def _call(self, call):
        return call_provider(call, self._error_type, code=self._code, details=self._details)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            raise
        except Exception as exc:
            error = provider_error(exc, self._error_type, code=self._code, details=self._details)
        raise error from None

    def close(self):
        close = self._call(lambda: getattr(self._iterator, "close", None))
        if close is not None:
            return self._call(close)


def safe_iterator(iterator, error_type, *, code="PROVIDER_ERROR", details=None):
    """Protect failures occurring after a streaming API has returned to its caller."""
    return _SafeIterator(iterator, error_type, code, details)


class SafeStream:
    """Protect Anthropic stream entry, iteration, properties, methods and exit."""

    def __init__(self, stream, error_type, *, details=None):
        self._stream = stream
        self._error_type = error_type
        self._details = details
        self._events = None
        self._text = None

    def _call(self, call):
        return call_provider(call, self._error_type, details=self._details)

    def __enter__(self):
        stream = self._call(lambda: self._stream.__enter__())
        return SafeStream(stream, self._error_type, details=self._details)

    def __exit__(self, exc_type, exc, tb):
        return self._call(lambda: self._stream.__exit__(exc_type, exc, tb))

    def __iter__(self):
        if self._events is None:
            self._events = safe_iterator(self._stream, self._error_type, details=self._details)
        return self._events

    def __next__(self):
        return next(iter(self))

    def __getattr__(self, name):
        if name == "text_stream":
            if self._text is None:
                value = self._call(lambda: getattr(self._stream, name))
                self._text = safe_iterator(value, self._error_type, details=self._details)
            return self._text
        value = self._call(lambda: getattr(self._stream, name))
        if callable(value):
            return lambda *args, **kwargs: self._call(lambda: value(*args, **kwargs))
        return value


def _redact_keys(message, config):
    """Legacy private helper. Provider error boundaries must not rely on this."""
    for value in (config or {}).values():
        if isinstance(value, str) and value:
            message = message.replace(value, "[REDACTED]")
    return message
