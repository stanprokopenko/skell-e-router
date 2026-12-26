"""A request the provider refused because the input is longer than the model
takes is named in the error details. The refusals are real ones from 2026-12-26.
"""
from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest

anthropic = pytest.importorskip("anthropic")
if int(anthropic.__version__.split(".")[0]) >= 1:  # both can be installed, the SDK takes only its own
    import httpx2 as httpx
else:
    import httpx
from litellm.exceptions import BadRequestError, ContextWindowExceededError, RateLimitError

from skell_e_router import RouterError, anthropic_direct, ask_ai, gemini_direct
from skell_e_router.errors import provider_error

OPENAI = ('OpenAIException - {"error": {"code": "context_length_exceeded", "message": "Your input exceeds the '
          'context window of this model. Please adjust your input and try again.", "param": "input", '
          '"type": "invalid_request_error"}}')
ANTHROPIC = "prompt is too long: 1300387 tokens > 1000000 maximum"
GOOGLE = "The input token count exceeds the maximum number of tokens allowed (1048576)."
XAI = ('XaiException - {"code":"invalid-argument","error":"Failed to start sampling: [input_too_large] The prompt '
       'is too long for this model\'s context window (701308 tokens > 500000 tokens)"}')


def litellm_error(message, kind=BadRequestError):
    return kind(message=message, model="m", llm_provider="p")


def google_error(message, status=400):
    errors = pytest.importorskip("google.genai.errors")
    return errors.ClientError(status, {"error": {"code": status, "message": message, "status": "INVALID_ARGUMENT"}})


def details(exc):
    error = provider_error(exc, RouterError)
    assert not any(words in repr(error.details) + str(error) for words in ("tokens", "too long", "context window"))
    return error.details


@pytest.mark.parametrize("message", [
    OPENAI, XAI, OPENAI.upper(), "Your input exceeds the context window of this model.",
    '{"error": {"code": "context_length_exceeded"}}', "[input_too_large]"])
def test_a_refusal_through_litellm(message):
    assert details(litellm_error(message)) == {
        "category": "invalid_request", "status_code": 400, "context_overflow": True}


def test_litellms_own_class_whatever_it_says():
    assert details(litellm_error("Current length is 9000 while limit is 8192",
                                 ContextWindowExceededError))["context_overflow"] is True


@pytest.mark.parametrize("message", [
    GOOGLE, "The input token count (1300000) exceeds the maximum number of tokens allowed (1048576)."])
def test_googles_refusal(message):
    assert details(google_error(message))["context_overflow"] is True


@pytest.mark.parametrize("exc", [
    litellm_error("max_tokens is too large: 200000. This model supports at most 128000 completion tokens."),
    litellm_error("max_tokens: 200000 > 128000, which is the maximum allowed number of output tokens for m"),
    litellm_error("input length and `max_tokens` exceed context limit: 190000 + 20000 > 200000"),
    litellm_error("Invalid 'user': string too long."),
    litellm_error("Request too large for m on tokens per min. context_length_exceeded", RateLimitError),
    ValueError("prompt is too long"),
])
def test_another_failure_is_not_named(exc):
    assert "context_overflow" not in details(exc)


def test_googles_output_limit_is_not_named():
    assert "context_overflow" not in details(google_error("max_output_tokens must be at most 65536, got 100000."))


# --- through ask_ai -------------------------------------------------------------------


def refused(alias, stream, **config):
    """The details of the RouterError, raised by the call or by reading its stream."""
    with pytest.raises(RouterError) as caught:
        result = ask_ai(alias, "hi", stream=stream, max_tokens=100, config=config)
        with result if hasattr(type(result), "__enter__") else nullcontext():
            list(result)
    return caught.value.details


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status, kind, message, named", [
    (400, "invalid_request_error", ANTHROPIC, True),
    (413, "request_too_large", "Request exceeds the maximum size", True),
    (413, "something_else", "Request exceeds the maximum size", False),
    (400, "invalid_request_error", "max_tokens: 200000 > 128000, which is the maximum allowed", False),
])
def test_claude_through_the_real_sdk(monkeypatch, stream, status, kind, message, named):
    client = anthropic.Anthropic(api_key="offline", max_retries=0, http_client=httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(status, json={
            "type": "error", "error": {"type": kind, "message": message}, "request_id": "r"}))))
    monkeypatch.setattr(anthropic_direct, "_get_anthropic_client", lambda key: client)
    found = refused("claude-fable-5-2", stream, anthropic_api_key="offline")
    assert found["status_code"] == status
    assert found.get("context_overflow", False) is named


@pytest.mark.parametrize("stream", [False, True])
def test_gemini_on_googles_sdk(monkeypatch, stream):
    def late():
        raise google_error(GOOGLE)
        yield

    client = MagicMock()
    client.models.generate_content.side_effect = google_error(GOOGLE)
    client.models.generate_content_stream.return_value = late()
    monkeypatch.setattr(gemini_direct, "_get_gemini_client", lambda *a, **k: client)
    assert refused("gemini-3.8-flash", stream, gemini_api_key="offline")["context_overflow"] is True
