"""Audio reaches the provider whatever LiteLLM's model list says about the model.

LiteLLM 1.106.0 and later removes audio from an OpenAI Responses request
unless its model list marks the model audio capable. The list inside the
package does not know `gpt-6.3-astra`, and it is the only list when
`LITELLM_LOCAL_MODEL_COST_MAP=True` (Solar Sailer sets it) or the download of
the current list fails. The router's registry decides which models take audio.

These tests set LiteLLM's entry for the model themselves, so they cover the
bug on either list. `scripts/test_litellm_versions.py` also runs the whole
suite on the packaged list.
"""

import copy
import json
import threading

import httpx
import litellm
import pytest

from skell_e_router import ask_ai, openai_responses
from skell_e_router.model_config import MODEL_CONFIG
from tests.test_audit_fixes import _DUMMY_KEYS, captured_bodies  # noqa: F401  (fixture)
from tests.test_responses_storage import captured_stream_bodies  # noqa: F401
from tests.test_openai_audio import (
    AUDIO_MODEL, B64, WAV_URI, _assert_one_audio_request, chat_audio,
)

NO_AUDIO_MODEL = "gpt-6.2-astra"
_KEYS = tuple(key for name in (AUDIO_MODEL, NO_AUDIO_MODEL) for key in (name, f"openai/{name}"))
_REGISTERED = getattr(litellm.utils, "_runtime_registered_model_cost", {})
KEYS = {**_DUMMY_KEYS, "gemini_api_key": "gemini-dummy-no-network", "meta_api_key": "meta-dummy-no-network"}

# What the downloaded list holds for a model, reduced to the fields these tests read.
LISTED_WITHOUT_AUDIO = {
    "litellm_provider": "openai", "mode": "responses", "max_input_tokens": 922_000,
    "input_cost_per_token": 3e-06, "output_cost_per_token": 7e-06,
    "cache_read_input_token_cost": 1e-07, "supports_vision": True, "supports_audio_input": False,
}


def _set_litellm_entries(entries: dict) -> None:
    """Replace LiteLLM's entries for the two test models, and what it would replay on a reload."""
    for key in _KEYS:
        litellm.model_cost.pop(key, None)
        _REGISTERED.pop(key, None)
    litellm.model_cost.update(copy.deepcopy(entries))
    # LiteLLM caches lookups by name. Its own register_model clears them the same way.
    litellm.utils._invalidate_model_cost_lowercase_map()


@pytest.fixture
def litellm_entries():
    """Set LiteLLM's entries for the test models; the suite's own list comes back afterwards."""
    saved = {key: copy.deepcopy(litellm.model_cost[key]) for key in _KEYS if key in litellm.model_cost}
    saved_registered = {key: _REGISTERED[key] for key in _KEYS if key in _REGISTERED}
    yield _set_litellm_entries
    _set_litellm_entries(saved)
    _REGISTERED.update(saved_registered)


@pytest.fixture
def unlisted(litellm_entries):
    """LiteLLM knows neither test model, as on the list inside the package."""
    litellm_entries({})


@pytest.fixture
def register_calls(monkeypatch):
    calls = []
    real = litellm.register_model

    def register_model(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(litellm, "register_model", register_model)
    return calls


def _litellm_lists_audio(name: str) -> bool:
    return litellm.supports_audio_input(model=name, custom_llm_provider="openai")


def _ask_with_audio(**kwargs):
    return ask_ai(AUDIO_MODEL, "transcribe", audio=[WAV_URI], config=KEYS, **kwargs)


# ---------------------------------------------------------------------------
# 1. The bug: LiteLLM's list does not say the model takes audio
# ---------------------------------------------------------------------------

def test_audio_reaches_openai_for_a_model_litellm_does_not_list(unlisted, captured_bodies):
    assert _ask_with_audio() == "OK"
    _assert_one_audio_request(captured_bodies, WAV_URI)


def test_streamed_audio_reaches_openai_for_a_model_litellm_does_not_list(unlisted, captured_stream_bodies):
    assert _ask_with_audio(stream=True) == "OK"
    _assert_one_audio_request(captured_stream_bodies, WAV_URI)


def test_audio_reaches_openai_when_litellm_lists_the_model_without_audio(litellm_entries, captured_bodies):
    litellm_entries({AUDIO_MODEL: LISTED_WITHOUT_AUDIO})
    assert _ask_with_audio() == "OK"
    _assert_one_audio_request(captured_bodies, WAV_URI)


def test_every_openai_audio_model_gets_through_unlisted(unlisted, captured_bodies):
    aliases = sorted(alias for alias, model in MODEL_CONFIG.items()
                     if model.is_openai and model.supports_audio_input and "/" not in alias)
    assert aliases == [AUDIO_MODEL]  # widen the entries this file resets before adding one
    for alias in aliases:
        assert ask_ai(alias, "transcribe", audio=[WAV_URI], config=KEYS) == "OK"
    assert len(captured_bodies) == len(aliases)


# ---------------------------------------------------------------------------
# 2. What the router changes in LiteLLM's list, and what it leaves alone
# ---------------------------------------------------------------------------

def test_an_entry_litellm_already_has_keeps_every_other_field(litellm_entries):
    litellm_entries({AUDIO_MODEL: LISTED_WITHOUT_AUDIO})

    assert openai_responses._list_audio_model_in_litellm(f"openai/{AUDIO_MODEL}") is True

    entry = litellm.model_cost[AUDIO_MODEL]
    assert entry["supports_audio_input"] is True
    kept = {field: value for field, value in LISTED_WITHOUT_AUDIO.items() if field != "supports_audio_input"}
    assert {field: entry[field] for field in kept} == kept
    assert f"openai/{AUDIO_MODEL}" not in litellm.model_cost


def test_an_unlisted_model_gets_an_entry_without_prices(unlisted):
    assert openai_responses._list_audio_model_in_litellm(f"openai/{AUDIO_MODEL}") is True

    assert _litellm_lists_audio(AUDIO_MODEL)
    entry = litellm.model_cost[AUDIO_MODEL]
    assert entry["litellm_provider"] == "openai"
    assert not any(entry.get(field) for field in entry if "cost" in field)


def test_litellm_list_is_untouched_when_audio_already_gets_through(litellm_entries, register_calls, captured_bodies):
    listed = {**LISTED_WITHOUT_AUDIO, "supports_audio_input": True}
    litellm_entries({AUDIO_MODEL: listed})
    before = copy.deepcopy(litellm.model_cost[AUDIO_MODEL])

    assert _ask_with_audio() == "OK"

    assert register_calls == []
    assert litellm.model_cost[AUDIO_MODEL] == before


def test_text_call_never_touches_litellm_list(unlisted, register_calls, captured_bodies):
    assert ask_ai(AUDIO_MODEL, "hi", config=KEYS) == "OK"
    assert register_calls == []
    assert AUDIO_MODEL not in litellm.model_cost


@pytest.mark.parametrize("model", [f"openai/{NO_AUDIO_MODEL}", NO_AUDIO_MODEL, "openai/no-such-model", "no-such-model"])
def test_a_model_the_registry_says_cannot_hear_is_never_listed(unlisted, register_calls, model):
    assert openai_responses._list_audio_model_in_litellm(model) is False
    assert register_calls == []
    assert not _litellm_lists_audio(model.rpartition("/")[2])


def test_model_without_audio_is_still_refused_with_nothing_sent(unlisted, register_calls, captured_bodies):
    with pytest.raises(Exception) as caught:
        ask_ai(NO_AUDIO_MODEL, "transcribe", audio=[WAV_URI], config=KEYS)
    assert caught.value.code == "UNSUPPORTED_MODALITY"
    assert captured_bodies == [] and register_calls == []


def test_request_is_refused_when_listing_does_not_bring_the_audio_back(unlisted, monkeypatch, captured_bodies):
    """The safe refusal stays the last word if a LiteLLM change drops audio another way."""
    drop = openai_responses._ResponsesHandler._convert_content_to_responses_format

    def without_audio(self, content, role, *args, **kwargs):
        return [part for part in drop(self, content, role, *args, **kwargs) if part.get("type") != "input_audio"]

    monkeypatch.setattr(openai_responses._ResponsesHandler, "_convert_content_to_responses_format", without_audio)
    with pytest.raises(Exception) as caught:
        _ask_with_audio()
    assert caught.value.code == "INVALID_INPUT"
    assert "would not reach OpenAI as audio" in caught.value.message
    assert captured_bodies == []


def test_text_request_is_the_same_before_and_after_listing(unlisted, captured_bodies):
    tools = [{"type": "function", "function": {
        "name": "lookup", "description": "Look something up.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]

    def text_call():
        assert ask_ai(AUDIO_MODEL, "hi", system_message="Be brief.", tools=tools,
                      reasoning_effort="high", max_tokens=50, config=KEYS) == "OK"
        return captured_bodies.pop()

    before = text_call()
    assert openai_responses._list_audio_model_in_litellm(f"openai/{AUDIO_MODEL}") is True
    assert text_call() == before


# ---------------------------------------------------------------------------
# 3. Cost: an entry the router adds has no prices
# ---------------------------------------------------------------------------

def test_openai_audio_models_are_priced_by_the_registry():
    """LiteLLM may not know such a model, so its price cannot come from LiteLLM's list."""
    for alias, model in MODEL_CONFIG.items():
        if model.is_openai and model.supports_audio_input:
            assert model.authoritative_pricing and model.pricing, alias


@pytest.mark.parametrize("entries", [{}, {AUDIO_MODEL: LISTED_WITHOUT_AUDIO}], ids=["unlisted", "listed without audio"])
def test_audio_call_reports_the_registry_price(litellm_entries, captured_bodies, entries):
    litellm_entries(entries)
    pricing = MODEL_CONFIG[AUDIO_MODEL].pricing

    response = _ask_with_audio(rich_response=True)

    # The fake reply bills one input and one output token.
    assert response.cost == pytest.approx((pricing["input"] + pricing["output"]) / 1_000_000)


# ---------------------------------------------------------------------------
# 4. Requests that arrive together
# ---------------------------------------------------------------------------

def _together(count, call):
    start = threading.Barrier(count)
    results, errors = [], []

    def run():
        try:
            start.wait(timeout=30)
            results.append(call())
        except Exception as error:  # reported by the assert below
            errors.append(error)

    threads = [threading.Thread(target=run) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert errors == []
    return results


def test_model_is_listed_once_when_requests_arrive_together(unlisted, monkeypatch):
    calls = []
    real = litellm.register_model

    def slow_register(*args, **kwargs):
        calls.append(args)
        threading.Event().wait(0.2)  # hold the door open for the other threads
        return real(*args, **kwargs)

    monkeypatch.setattr(litellm, "register_model", slow_register)

    results = _together(8, lambda: openai_responses._list_audio_model_in_litellm(f"openai/{AUDIO_MODEL}"))

    assert results == [True] * 8
    assert len(calls) == 1


def test_audio_requests_that_arrive_together_all_get_through(unlisted, captured_bodies):
    results = _together(6, _ask_with_audio)

    assert results == ["OK"] * 6
    assert len(captured_bodies) == 6
    for path, body in captured_bodies:
        _assert_one_audio_request([(path, body)], WAV_URI)


# ---------------------------------------------------------------------------
# 5. The other routes that carry audio through LiteLLM
# ---------------------------------------------------------------------------

@pytest.fixture
def bodies(captured_bodies, monkeypatch):
    """`captured_bodies`, plus an answer in Gemini's shape for Gemini requests."""
    other_apis = httpx.Client.send

    def send(client, request, **kwargs):
        if "generateContent" not in request.url.path:
            return other_apis(client, request, **kwargs)
        captured_bodies.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, request=request, json={
            "candidates": [{"index": 0, "finishReason": "STOP",
                            "content": {"role": "model", "parts": [{"text": "OK"}]}}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        })

    monkeypatch.setattr(httpx.Client, "send", send)
    return captured_bodies


@pytest.mark.parametrize("alias", ["gemini-3.5-flash-lite", "gemini-3.1-pro-preview"])
def test_gemini_through_litellm_sends_audio_as_audio(bodies, alias):
    assert ask_ai(alias, "transcribe", audio=[WAV_URI], direct_sdk=False, config=KEYS) == "OK"

    [(path, body)] = bodies
    parts = [part for content in body["contents"] for part in content["parts"]]
    inline = [part.get("inline_data") or part.get("inlineData") for part in parts]
    assert [(clip.get("mime_type") or clip.get("mimeType"), clip["data"]) for clip in inline if clip] == [("audio/wav", B64)]
    assert not any(B64 in part.get("text", "") for part in parts)


def test_meta_through_litellm_sends_audio_as_audio(bodies):
    assert ask_ai("muse-ember-1.1", "transcribe", audio=[WAV_URI], config=KEYS) == "OK"

    [(path, body)] = bodies
    assert path.endswith("/chat/completions")
    [message] = [message for message in body["messages"] if message["role"] == "user"]
    assert chat_audio() in message["content"]
    assert not any(B64 in part.get("text", "") for part in message["content"])


# ---------------------------------------------------------------------------
# 6. LiteLLM's list changes under a running process
# ---------------------------------------------------------------------------

def test_audio_still_gets_through_after_litellm_replaces_its_list(litellm_entries, captured_bodies):
    """LiteLLM 1.114 starts on its packaged list and installs the downloaded one later.

    A host application can also reload the list. Either can drop what the
    router added, so every audio request checks again.
    """
    for entries in ({}, {AUDIO_MODEL: LISTED_WITHOUT_AUDIO}, {}):
        litellm_entries(entries)
        assert _ask_with_audio() == "OK"
    assert len(captured_bodies) == 3
    for request in captured_bodies:
        _assert_one_audio_request([request], WAV_URI)
