"""The router's Responses path must keep working as LiteLLM's internals change.

Regression: router 3.59.0 overrode LiteLLM's private
``_convert_content_to_responses_format`` as ``(self, content, role)``. LiteLLM
1.106.0 began calling it with ``drop_params=...`` and a later release added
``target_trims_breakpoints=...``, so every OpenAI Responses call raised
TypeError before any request left. The suite then ran only on LiteLLM 1.100.1,
which passes neither, and stayed green. Every test here runs offline.

Run the suite on every LiteLLM that ships: ``python scripts/test_litellm_versions.py``.
"""

import inspect
from types import SimpleNamespace

import litellm
import pytest
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler as LiteLLMHandler,
)

from skell_e_router import openai_responses
from skell_e_router.openai_responses import _ResponsesHandler, complete_openai_responses
from skell_e_router.utils import RouterError


OVERRIDES = sorted(
    name for name, value in vars(_ResponsesHandler).items()
    if inspect.isfunction(value) and hasattr(LiteLLMHandler, name)
)

MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": "again"}]},
    {"role": "assistant", "content": "hi"},
    {"role": "user", "content": "bye"},
]


def test_the_handler_still_overrides_litellm():
    """The tests below check nothing if the override is renamed or removed."""
    assert "_convert_content_to_responses_format" in OVERRIDES


@pytest.mark.parametrize("name", OVERRIDES)
def test_override_takes_arguments_litellm_adds_later(name):
    """LiteLLM adds parameters to its private methods between releases."""
    kinds = {p.kind for p in inspect.signature(getattr(_ResponsesHandler, name)).parameters.values()}
    assert inspect.Parameter.VAR_POSITIONAL in kinds and inspect.Parameter.VAR_KEYWORD in kinds, (
        f"_ResponsesHandler.{name} overrides a LiteLLM method. Declare *args and **kwargs "
        "and pass both to super(), so a parameter LiteLLM adds does not raise TypeError.")


@pytest.mark.parametrize("content", ["hello", [{"type": "text", "text": "a"}, "b"]],
                         ids=["text", "list of parts"])
def test_a_keyword_litellm_adds_reaches_litellm(monkeypatch, content):
    """A stand-in for the next LiteLLM release: one more keyword, passed on every call."""
    calls = []

    def base(self, content, role, drop_params=False, *, added_later=False):
        calls.append((drop_params, added_later))
        return [{"type": "input_text", "text": str(content)}]

    monkeypatch.setattr(LiteLLMHandler, "_convert_content_to_responses_format", base)
    result = _ResponsesHandler()._convert_content_to_responses_format(
        content, "user", drop_params=True, added_later=True)

    assert len(result) == (len(content) if isinstance(content, list) else 1)
    assert calls and set(calls) == {(True, True)}


@pytest.mark.parametrize("drop_params", [True, False])
def test_router_handler_passes_on_what_installed_litellm_passes(monkeypatch, drop_params):
    """Whatever the installed LiteLLM passes to its own conversion, it gets back from ours."""
    original = LiteLLMHandler._convert_content_to_responses_format
    seen = []
    # The router sets this global to True, and LiteLLM takes "request or global".
    monkeypatch.setattr(litellm, "drop_params", drop_params)

    def spy(self, content, role, *args, **kwargs):
        seen.append((role, args, tuple(sorted(kwargs.items()))))
        return original(self, content, role, *args, **kwargs)

    monkeypatch.setattr(LiteLLMHandler, "_convert_content_to_responses_format", spy)

    def convert(handler):
        seen.clear()
        request = handler.transform_request(
            model="gpt-6-luna", messages=[dict(m) for m in MESSAGES], optional_params={},
            litellm_params={"custom_llm_provider": "openai", "drop_params": drop_params},
            headers={}, litellm_logging_obj=SimpleNamespace(),
        )
        return request["input"], request.get("instructions"), list(seen)

    litellm_input, litellm_instructions, litellm_calls = convert(LiteLLMHandler())
    router_input, router_instructions, router_calls = convert(_ResponsesHandler())

    assert (router_input, router_instructions) == (litellm_input, litellm_instructions)
    # The router converts a list one part at a time, so compare the distinct calls.
    assert set(router_calls) == set(litellm_calls)
    # LiteLLM 1.100.1 has no such keyword and passes nothing.
    if "drop_params" in inspect.signature(original).parameters:
        assert {dict(keywords)["drop_params"] for _, _, keywords in router_calls} == {drop_params}


@pytest.mark.parametrize("role", ["user", "tool"])
@pytest.mark.parametrize("content", [
    {"type": "audio", "data": "QUJD"},
    [{"type": [], "data": "QUJD"}],
    [{"type": "text", "text": "hi"}, 7],
], ids=["a dict", "a part whose type is a list", "a part that is a number"])
def test_malformed_content_is_refused_before_litellm_reads_it(monkeypatch, role, content):
    """LiteLLM 1.114 reads every part before converting any and raises TypeError on these."""
    reached = []
    monkeypatch.setattr(_ResponsesHandler, "transform_request",
                        lambda self, **kwargs: reached.append(kwargs))
    monkeypatch.setattr(openai_responses.litellm, "responses", lambda **kwargs: reached.append(kwargs))
    message = {"role": role, "content": content}
    if role == "tool":
        message["tool_call_id"] = "call_123"

    with pytest.raises(RouterError) as raised:
        complete_openai_responses("openai/responses/gpt-6-luna", [message], api_key="sk-x")

    assert raised.value.code == "INVALID_INPUT"
    assert reached == []
