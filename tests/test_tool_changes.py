"""A ``tool_changes`` message changes the tools in the middle of a conversation.

Every test reads the JSON body that would leave, built by the real Anthropic
SDK and by LiteLLM. Only the HTTP transport is replaced.
"""
import contextlib
import copy

import pytest

from skell_e_router import RouterError, ask_ai
from skell_e_router.anthropic_direct import INLINE_TOOLS_BETA
from skell_e_router.model_config import MODEL_CONFIG
from tests.test_audit_fixes import captured_bodies  # noqa: F401
from tests.test_thinking_prefix_check import BETA as THINKING_BETA, wire  # noqa: F401

KEYS = {name: "offline" for name in ("anthropic_api_key", "openai_api_key", "gemini_api_key")}
CLAUDE, GPT = "claude-opus-5-5", "gpt-6-luna"
SUPPORTED = {
    "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8",
    "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5",
    "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-haiku-5-5",
    "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna",
}
MARK = {"cache_control": {"type": "ephemeral", "ttl": "1h"}}


def _tool(name, text, **properties):
    return {"type": "function", "function": {"name": name, "description": text, "parameters": {
        "type": "object", "properties": properties}}}


SHORT = [_tool("trim", "Trims."), _tool("manuals", "Opens manuals.")]
FULL = _tool("trim", "Trims a clip. Frames, not seconds.", frame={"type": "integer"})
CHANGE = {"role": "tool_changes", "add": [FULL], "remove": ["manuals"]}
CALL = {"role": "assistant", "content": "I look.", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "trim", "arguments": "{}"}}]}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "done"}


def _history(change=CHANGE):
    return [{"role": "user", "content": [{"type": "text", "text": "How long?", **MARK}]},
            *([change] if change else []), CALL, RESULT, {"role": "user", "content": "Trim it."}]


def _claude(wire, messages, **kwargs):
    ask_ai(CLAUDE, messages, "Be brief.", tools=SHORT, enable_caching=True, max_tokens=100, config=KEYS, **kwargs)
    return wire.sent[-1], wire.headers[-1]


def _gpt(bodies, messages, alias=GPT):
    ask_ai(alias, messages, "Be brief.", tools=SHORT, config=KEYS, reasoning_effort="low")
    path, body = bodies[-1]
    assert path.endswith("/responses")
    return body


def _items(body):
    """The conversation. LiteLLM 1.114 can put the system text in front of it, as a message of its own."""
    return [item for item in body["input"] if item.get("role") != "system"]


def test_the_models_that_take_tool_changes():
    assert {alias for alias, model in MODEL_CONFIG.items()
            if model.supports_late_tools and "/" not in alias} == SUPPORTED


def test_every_openai_model_with_the_flag_always_uses_the_responses_api():
    assert all(model.use_responses_api for model in MODEL_CONFIG.values()
               if model.supports_late_tools and model.is_openai)


def test_claude_gets_a_system_message_and_the_beta(wire):
    body, betas = _claude(wire, _history())
    assert body["messages"][1] == {"role": "system", "content": [
        {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
            "name": "trim", "description": "Trims a clip. Frames, not seconds.",
            "input_schema": FULL["function"]["parameters"]}}},
        {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "manuals"}}]}
    assert [message["role"] for message in body["messages"]] == ["user", "system", "assistant", "user"]
    assert betas == INLINE_TOOLS_BETA


def test_claude_the_message_is_the_only_difference(wire):
    changed, _ = _claude(wire, _history())
    plain, betas = _claude(wire, _history(change=None))
    del changed["messages"][1]
    assert changed == plain
    assert betas is None


def test_claude_keeps_the_callers_betas(wire):
    _, betas = _claude(wire, _history(), betas="one-beta", reasoning_effort="low", drop_mismatched_thinking=True)
    assert betas.split(",") == ["one-beta", THINKING_BETA, INLINE_TOOLS_BETA]
    _, betas = _claude(wire, _history(), betas=[INLINE_TOOLS_BETA])
    assert betas == INLINE_TOOLS_BETA


def test_openai_gets_an_item_between_the_messages(captured_bodies):
    body = _gpt(captured_bodies, _history())
    assert [item.get("type") for item in _items(body)] == [
        "message", "additional_tools", "message", "function_call", "function_call_output", "message"]
    item = _items(body)[1]
    assert item["role"] == "developer"
    # The tool looks the way it would in the list at the start.
    ask_ai(GPT, "hi", tools=[FULL], config=KEYS, reasoning_effort="low")
    assert item["tools"] == captured_bodies[-1][1]["tools"]
    assert "manuals" not in str(item)


def test_openai_the_item_is_the_only_difference(captured_bodies):
    changed = _gpt(captured_bodies, _history())
    plain = _gpt(captured_bodies, _history(change=None))
    changed["input"] = [item for item in changed["input"] if item.get("type") != "additional_tools"]
    assert changed == plain
    assert str(changed).count("Be brief.") == 1


def test_openai_sends_nothing_for_a_removal(captured_bodies):
    removal = _gpt(captured_bodies, _history({"role": "tool_changes", "remove": ["manuals"]}))
    assert removal == _gpt(captured_bodies, _history(change=None))


# Claude and GPT stand in tests of their own: ``captured_bodies`` replaces httpx for the whole
# process, and Anthropic's SDK before 1.0 sends through httpx too.
TWO_CHANGES = [*_history(), {"role": "tool_changes", "add": [_tool("split", "Splits.")]}]


def test_claude_two_changes_and_one_at_the_end(wire):
    body, _ = _claude(wire, TWO_CHANGES)
    assert [m["role"] for m in body["messages"]] == ["user", "system", "assistant", "user", "system"]


def test_openai_two_changes_and_one_at_the_end(captured_bodies):
    items = _items(_gpt(captured_bodies, TWO_CHANGES))
    assert [i for i, item in enumerate(items) if item["type"] == "additional_tools"] == [1, 6]


def test_claude_a_stream_sends_the_same_request(wire):
    """The answer is not read, only what leaves."""
    plain, betas = _claude(wire, _history())
    with ask_ai(CLAUDE, _history(), "Be brief.", tools=SHORT, enable_caching=True, max_tokens=100, config=KEYS, stream=True):
        pass
    assert wire.sent[-1] == {**plain, "stream": True} and wire.headers[-1] == betas


def test_openai_a_stream_sends_the_same_request(captured_bodies):
    plain = _gpt(captured_bodies, _history())
    captured_bodies.clear()
    with contextlib.suppress(RouterError):  # the stand-in's answer is no stream
        ask_ai(GPT, _history(), "Be brief.", tools=SHORT, config=KEYS, reasoning_effort="low", stream=True)
    path, streamed = captured_bodies[-1]
    # No look at "stream" itself: LiteLLM leaves it out for a model its own list does not know.
    assert path.endswith("/responses")
    assert streamed["input"] == plain["input"] and streamed["tools"] == plain["tools"]


def test_claude_the_callers_messages_stay_as_they_are(wire):
    messages = _history()
    before = copy.deepcopy(messages)
    _claude(wire, messages)
    assert messages == before


def test_openai_the_callers_messages_stay_as_they_are(captured_bodies):
    messages = _history()
    before = copy.deepcopy(messages)
    _gpt(captured_bodies, messages)
    assert messages == before


USER, ANSWER = {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}


@pytest.mark.parametrize("alias", [CLAUDE, GPT])
@pytest.mark.parametrize("messages", [
    [CHANGE, ANSWER, USER],              # first
    [USER, ANSWER, CHANGE],              # behind an answer
    [USER, CHANGE, USER],                # in front of a user message
    [USER, CHANGE, CHANGE, ANSWER, USER],
    [USER, {"role": "tool_changes"}],
    [USER, {"role": "tool_changes", "remove": "manuals"}],
    [USER, {"role": "tool_changes", "add": [{"name": "trim"}]}],
    [USER, {**CHANGE, "content": "Tools changed."}],
])
def test_a_wrong_change_is_refused_before_sending(wire, captured_bodies, alias, messages):
    with pytest.raises(RouterError) as caught:
        ask_ai(alias, messages, tools=SHORT, config=KEYS)
    assert caught.value.code == "INVALID_INPUT"
    assert caught.value.details["role"] == "tool_changes"
    assert not wire.sent and not captured_bodies


@pytest.mark.parametrize("alias, kwargs", [
    ("gpt-5.4-mini", {}), ("gpt-5.6-luna", {}), ("gemini-4-neon", {}), ("claude-sonnet-4-6", {}),
    (CLAUDE, {"direct_sdk": False})])
def test_a_model_or_route_without_support_is_refused_before_sending(wire, captured_bodies, alias, kwargs):
    with pytest.raises(RouterError) as caught:
        ask_ai(alias, _history(), tools=SHORT, config=KEYS, **kwargs)
    assert caught.value.code == "INVALID_INPUT"
    assert not wire.sent and not captured_bodies
