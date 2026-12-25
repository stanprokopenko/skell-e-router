"""A caller's ``cache_control`` marker becomes OpenAI's explicit cache breakpoint.

From GPT-5.6 on, OpenAI saves the cache at the end of the newest message. An
agent that ends each request with text it does not repeat in the next one
therefore never reads its conversation back, unless it also marks the block in
front of that text. Every test here reads the JSON body that would leave.
"""

import copy

import pytest

from skell_e_router import ask_ai
from skell_e_router.model_config import MODEL_CONFIG
from skell_e_router.openai_responses import MAX_CACHE_BREAKPOINTS
from tests.test_audit_fixes import _DUMMY_KEYS, _LOOKUP_TOOL, captured_bodies  # noqa: F401

EXPLICIT = {"mode": "explicit"}
CC = {"type": "ephemeral"}
PNG = "data:image/png;base64,iVBORw0KGgo="

# The models OpenAI documents as "GPT-5.6 and later".
SUPPORTED = {
    "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra",
    "gpt-6-sol", "gpt-6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
}


def _call(call_id):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]}


def _history(marked=True):
    """A tool loop whose last durable message is a tool result, then a throwaway note."""
    tool = {"role": "tool", "tool_call_id": "c1", "content": "42"}
    if marked:
        tool["cache_control"] = {**CC, "ttl": "1h"}
    return [{"role": "user", "content": "How many?"}, _call("c1"), tool,
            {"role": "user", "content": "note for this request only"}]


def _send(bodies, alias, messages, **kwargs):
    kwargs.setdefault("reasoning_effort", "low")
    ask_ai(alias, messages, config=_DUMMY_KEYS, tools=_LOOKUP_TOOL, **kwargs)
    path, body = bodies[-1]
    return path, body


def _blocks(body):
    for item in body["input"]:
        content = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
        yield from (block for block in content or [] if isinstance(block, dict))


def _marked(body):
    return [block for block in _blocks(body) if "prompt_cache_breakpoint" in block]


def _without_markers(body):
    body = copy.deepcopy(body)
    for block in _marked(body):
        del block["prompt_cache_breakpoint"]
    return body


def test_the_models_that_take_breakpoints():
    """GPT-5.4 Mini answers a request that carries one with a 400, so the flag is per model."""
    assert {alias for alias, model in MODEL_CONFIG.items()
            if getattr(model, "supports_cache_breakpoints", False) and "/" not in alias} == SUPPORTED


@pytest.mark.parametrize("alias", sorted(SUPPORTED))
def test_a_marked_tool_result_carries_the_breakpoint(captured_bodies, alias):
    path, body = _send(captured_bodies, alias, _history())
    assert path.endswith("/responses")
    assert _marked(body) == [
        {"type": "input_text", "text": "42", "prompt_cache_breakpoint": EXPLICIT}]


def test_the_marker_is_the_only_difference(captured_bodies):
    _, plain = _send(captured_bodies, "gpt-6-luna", _history(marked=False))
    _, marked = _send(captured_bodies, "gpt-6-luna", _history())
    assert marked != plain
    assert _without_markers(marked) == plain
    # The automatic breakpoint stays on. In explicit-only mode the provider
    # looks for a saved prefix only at markers in the new request, and the
    # previous request's marker has moved, so nothing would ever match.
    assert "prompt_cache_options" not in marked


@pytest.mark.parametrize("alias", ["gpt-5.4-mini", "gpt-5.5"])
def test_an_unsupported_model_gets_the_request_it_got_before(captured_bodies, alias):
    path, plain = _send(captured_bodies, alias, _history(marked=False))
    assert path.endswith("/responses")
    _, marked = _send(captured_bodies, alias, _history())
    assert marked == plain
    assert "cache" not in str(marked["input"])


def test_user_text_and_image_blocks(captured_bodies):
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "a", "cache_control": CC},
                                     {"type": "text", "text": "b"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok", "cache_control": CC}]},
        {"role": "user", "content": [{"type": "text", "text": "look"},
                                     {"type": "image_url", "image_url": {"url": PNG}, "cache_control": CC}]},
    ]
    _, body = _send(captured_bodies, "gpt-6-luna", messages)
    first, last = _marked(body)
    assert first == {"type": "input_text", "text": "a", "prompt_cache_breakpoint": EXPLICIT}
    assert last["type"] == "input_image" and last["image_url"] == PNG
    # OpenAI takes breakpoints on input blocks only, never on an assistant's own text.
    assert "cache_control" not in str(body["input"])


def test_a_tool_result_made_of_blocks(captured_bodies):
    messages = _history()
    messages[2] = {"role": "tool", "tool_call_id": "c1", "cache_control": CC,
                   "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}
    _, body = _send(captured_bodies, "gpt-6-luna", messages)
    assert _marked(body) == [
        {"type": "input_text", "text": "two", "prompt_cache_breakpoint": EXPLICIT}]


def test_no_more_breakpoints_than_the_provider_writes(captured_bodies):
    """OpenAI writes four per request and the automatic one takes a slot. The newest three stay."""
    assert MAX_CACHE_BREAKPOINTS == 3
    messages = [{"role": "user", "content": [{"type": "text", "text": str(n), "cache_control": CC}]}
                for n in range(6)]
    _, body = _send(captured_bodies, "gpt-6-luna", messages)
    assert [block["text"] for block in _marked(body)] == ["3", "4", "5"]


def test_the_callers_messages_are_not_changed(captured_bodies):
    messages = _history()
    before = copy.deepcopy(messages)
    _send(captured_bodies, "gpt-6-luna", messages)
    assert messages == before


def test_chat_completions_requests_carry_no_marker(captured_bodies):
    """GPT-5.6 without an effort stays on chat completions, where nothing changes."""
    messages = [{"role": "user", "content": "hi"}, _call("c1"),
                {"role": "tool", "tool_call_id": "c1", "content": "42"},
                {"role": "user", "content": "note"}]
    ask_ai("gpt-5.6-luna", messages, config=_DUMMY_KEYS)
    path, plain = captured_bodies[-1]
    assert path.endswith("/chat/completions")
    marked = copy.deepcopy(messages)
    marked[2]["cache_control"] = CC
    ask_ai("gpt-5.6-luna", marked, config=_DUMMY_KEYS)
    assert captured_bodies[-1] == (path, plain)
