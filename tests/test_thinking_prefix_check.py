"""Newer Claude models tie a thinking block to everything in front of it and
can refuse a request in which that changed. The router names that refusal in
the error details and takes ``drop_mismatched_thinking`` for the next try.

Everything runs through ``ask_ai`` and the real Anthropic SDK. Only the HTTP
transport is replaced.
"""
import json

import pytest

anthropic = pytest.importorskip("anthropic")
if int(anthropic.__version__.split(".")[0]) >= 1:  # both can be installed, the SDK takes only its own
    import httpx2 as httpx
else:
    import httpx

from skell_e_router import RouterError, anthropic_direct, ask_ai
from skell_e_router.model_config import MODEL_CONFIG

FABLE = "claude-fable-5-2"
BETA = "thinking-binding-controls-2026-08-01"
DROP = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
SECRET = "private-words-of-the-provider"
REFUSAL = ("messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a "
           f"different conversation. {SECRET}")


class Wire:
    def __init__(self):
        self.sent, self.headers, self.refuse = [], [], None

    def __call__(self, request):
        self.sent.append(json.loads(request.content))
        self.headers.append(request.headers.get("anthropic-beta"))
        if self.refuse:
            return httpx.Response(400, json={"type": "error", "error": {
                "type": "invalid_request_error", "message": self.refuse}})
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": FABLE,
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})


@pytest.fixture
def wire(monkeypatch):
    w = Wire()
    client = anthropic.Anthropic(api_key="offline", max_retries=0,
                                 http_client=httpx.Client(transport=httpx.MockTransport(w)))
    monkeypatch.setattr(anthropic_direct, "_get_anthropic_client", lambda key: client)
    return w


def ask(alias=FABLE, **kwargs):
    return ask_ai(alias, "hi", rich_response=True, config={"anthropic_api_key": "offline"},
                  **{"max_tokens": 100, **kwargs})


def test_the_refusal_is_named_without_the_providers_words(wire):
    wire.refuse = REFUSAL
    with pytest.raises(RouterError) as caught:
        ask(reasoning_effort="low")
    assert caught.value.details["thinking_prefix_mismatch"] is True
    assert caught.value.details["status_code"] == 400
    assert SECRET not in repr(caught.value.details) + str(caught.value)
    assert len(wire.sent) == 1


@pytest.mark.parametrize("message", ["max_tokens: too large", "Invalid `signature` in `thinking` block"])
def test_another_refusal_is_not_named(wire, message):
    wire.refuse = message
    with pytest.raises(RouterError) as caught:
        ask(reasoning_effort="low")
    assert "thinking_prefix_mismatch" not in caught.value.details


def test_a_stream_names_the_refusal_too(wire):
    """The request leaves when the caller enters the stream, after ask_ai returned."""
    wire.refuse = REFUSAL
    stream = ask(reasoning_effort="low", stream=True)
    with pytest.raises(RouterError) as caught:
        with stream:
            pass
    assert caught.value.details["thinking_prefix_mismatch"] is True
    assert SECRET not in repr(caught.value.details) + str(caught.value)


def test_the_setting_goes_out_with_its_beta(wire):
    ask(reasoning_effort="low", drop_mismatched_thinking=True)
    assert wire.sent[0]["thinking"] == DROP
    assert wire.sent[0]["output_config"] == {"effort": "low"}
    assert "drop_mismatched_thinking" not in wire.sent[0]
    assert wire.headers == [BETA]


THINKS_BY_DEFAULT = [
    "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5",
    "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-sonnet-5", "claude-haiku-5-5"]
THINKS_WHEN_ASKED = [
    "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-5", "claude-sonnet-4-6",
    "claude-haiku-4-5"]


def test_every_claude_model_is_in_one_of_the_two_lists():
    claude = {alias for alias, model in MODEL_CONFIG.items() if model.is_anthropic and "/" not in alias}
    assert claude == {*THINKS_BY_DEFAULT, *THINKS_WHEN_ASKED}


@pytest.mark.parametrize("alias", THINKS_BY_DEFAULT)
def test_a_model_that_thinks_by_default_needs_no_thinking_parameter(wire, alias):
    ask(alias, drop_mismatched_thinking=True)
    assert wire.sent[0]["thinking"] == DROP
    assert wire.headers == [BETA]


@pytest.mark.parametrize("alias", THINKS_WHEN_ASKED)
def test_the_setting_never_switches_thinking_on(wire, alias):
    ask(alias)
    ask(alias, drop_mismatched_thinking=True)
    assert "thinking" not in wire.sent[0]
    assert wire.sent[0] == wire.sent[1]
    assert wire.headers == [None, None]


def test_betas_of_a_wrong_type_with_the_setting_are_the_callers_error(wire):
    for betas in (7, True, b"one", ["one", 7]):
        with pytest.raises(RouterError) as caught:
            ask(betas=betas, drop_mismatched_thinking=True)
        assert caught.value.code == "INVALID_PARAM"
    assert not wire.sent


def test_the_callers_betas_and_thinking_stay_as_they_are(wire):
    betas, thinking = ["one", "two"], {"type": "adaptive", "display": "summarized"}
    ask(betas=betas, thinking=thinking, drop_mismatched_thinking=True)
    ask(betas="one,two", drop_mismatched_thinking=True)
    assert wire.headers == [f"one,two,{BETA}"] * 2
    assert wire.sent[0]["thinking"] == {**DROP, "display": "summarized"}
    assert betas == ["one", "two"] and thinking == {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize("thinking", [
    {"type": "disabled"}, {"type": "between_tools"}, {"type": "enabled", "budget_tokens": 1024}])
def test_with_thinking_off_or_manual_the_request_is_unchanged(wire, thinking):
    ask(thinking=thinking, max_tokens=2000)
    ask(thinking=thinking, max_tokens=2000, drop_mismatched_thinking=True)
    assert wire.sent[0]["thinking"] == thinking
    assert wire.sent[0] == wire.sent[1]
    assert wire.headers == [None, None]


@pytest.mark.parametrize("alias", [FABLE, "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"])
def test_without_the_setting_the_request_is_unchanged(wire, alias):
    ask(alias, reasoning_effort="low")
    ask(alias, reasoning_effort="low", drop_mismatched_thinking=False)
    assert wire.sent[0] == wire.sent[1]
    assert wire.sent[0]["thinking"] == {"type": "adaptive"}
    assert wire.headers == [None, None]
