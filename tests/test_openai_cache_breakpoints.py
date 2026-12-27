"""A caller's ``cache_control`` marker becomes OpenAI's explicit cache breakpoint.

From GPT-5.6 on, OpenAI saves the cache at the end of the newest message. An
agent that ends each request with text it does not repeat in the next one
therefore never reads its conversation back, unless it also marks the block in
front of that text. Every test here reads the JSON body that would leave.
"""

import copy

import httpx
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
    "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra",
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
        yield from (block for block in content or [] if isinstance(block, dict))  # a string yields nothing


def _marked(body):
    return [block for block in _blocks(body) if "prompt_cache_breakpoint" in block]


def _without_markers(body):
    """The body with the breakpoints off and a text tool result in one spelling.

    LiteLLM 1.106 and later send it as a string when it carries no breakpoint.
    OpenAI reads both spellings as the same prefix (checked live 2026-12-25).
    """
    body = copy.deepcopy(body)
    for item in body["input"]:
        if isinstance(item.get("output"), str):
            item["output"] = [{"type": "input_text", "text": item["output"]}]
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
    assert _without_markers(marked) == _without_markers(plain)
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


def test_a_breakpoint_the_caller_wrote_counts_as_a_marker(captured_bodies):
    """Five would leave otherwise. The newest three stay, and an assistant's text never carries one."""
    own = {"mode": "explicit", "ttl": "12h"}
    messages = [{"role": "user", "content": [{"type": "text", "text": str(n), **(
        {"prompt_cache_breakpoint": own} if n < 3 else {"cache_control": CC})}]} for n in range(5)]
    messages.insert(4, {"role": "assistant", "content": [
        {"type": "text", "text": "ok", "prompt_cache_breakpoint": own}]})
    before = copy.deepcopy(messages)
    _, body = _send(captured_bodies, "gpt-6-luna", messages)
    assert [(block["text"], block["prompt_cache_breakpoint"]) for block in _marked(body)] == [
        ("2", own), ("3", EXPLICIT), ("4", EXPLICIT)]
    assert messages == before


def test_a_marker_on_audio_or_empty_text_moves_back_to_a_block_that_takes_one(captured_bodies):
    audio = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "listen"}, {**audio, "cache_control": CC}]},
        {"role": "user", "cache_control": CC, "content": [
            {"type": "text", "text": "read"}, {"type": "text", "text": ""}]},
        {"role": "user", "content": [{**audio, "cache_control": CC}]},  # nothing to move to: no slot used
        {"role": "user", "content": [{"type": "text", "text": "", "cache_control": CC}]},
    ]
    _, body = _send(captured_bodies, "gpt-6.3-astra", messages)
    assert [block["text"] for block in _marked(body)] == ["listen", "read"]
    assert "cache_control" not in str(body["input"])
    assert sum(block.get("type") == "input_audio" for block in _blocks(body)) == 2


@pytest.mark.parametrize("alias", ["gpt-5.4-mini", "gpt-5.5"])
@pytest.mark.parametrize("tools", [True, False], ids=["responses", "chat"])
def test_an_unsupported_model_gets_no_breakpoint_from_a_marked_block(captured_bodies, alias, tools):
    """LiteLLM 1.114 can write breakpoints itself. It must not for these models."""
    messages = [{"role": "user", "content": [{"type": "text", "text": "How many?", "cache_control": CC}]},
                _call("c1"),
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "text", "text": "42", "cache_control": CC}]},
                {"role": "user", "content": "note"}]
    ask_ai(alias, messages, config=_DUMMY_KEYS,
           **({"tools": _LOOKUP_TOOL, "reasoning_effort": "low"} if tools else {}))
    path, body = captured_bodies[-1]
    assert path.endswith("/responses" if tools else "/chat/completions")
    assert "cache" not in str(body.get("input") or body["messages"])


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


@pytest.mark.parametrize("alias,expected", [
    # 1,000 plain, 100,000 read, 20,000 written, 1,000 out, at OpenAI's prices.
    ("gpt-6-luna", (1_000 * 0.10 + 100_000 * 0.01 + 20_000 * 0.125 + 1_000 * 0.50) / 1e6),
    ("gpt-6.1-sol", (1_000 * 2 + 100_000 * 0.10 + 20_000 * 2.5 + 1_000 * 10) / 1e6),
])
def test_cost_from_openais_own_usage_block(captured_bodies, monkeypatch, alias, expected):
    """OpenAI's field names have to survive LiteLLM's conversion on every supported version."""
    def send(client, request, **kwargs):
        return httpx.Response(200, request=request, json={
            "id": "resp_test", "object": "response", "created_at": 1, "status": "completed", "model": alias,
            "output": [{"id": "msg_test", "type": "message", "status": "completed", "role": "assistant",
                        "content": [{"type": "output_text", "text": "OK", "annotations": []}]}],
            "usage": {"input_tokens": 121_000, "output_tokens": 1_000, "total_tokens": 122_000,
                      "input_tokens_details": {"cached_tokens": 100_000, "cache_write_tokens": 20_000}}})

    monkeypatch.setattr(httpx.Client, "send", send)
    response = ask_ai(alias, "hi", config=_DUMMY_KEYS, rich_response=True)
    assert (response.cache_read_tokens, response.cache_write_tokens) == (100_000, 20_000)
    assert response.cost == pytest.approx(expected)
