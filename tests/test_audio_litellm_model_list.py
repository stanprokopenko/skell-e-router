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
from types import SimpleNamespace

import httpx
import litellm
import pytest

from skell_e_router import ask_ai, openai_responses
from skell_e_router.model_config import MODEL_CONFIG
from skell_e_router.utils import audio_parts
from tests.test_audit_fixes import _DUMMY_KEYS, captured_bodies  # noqa: F401  (fixture)
from tests.test_responses_storage import captured_stream_bodies  # noqa: F401
from tests.test_openai_audio import (
    AUDIO_MODEL, B64, WAV_URI, _assert_one_audio_request, chat_audio,
)

NO_AUDIO_MODEL = "gpt-6.2-astra"
KEYS = {**_DUMMY_KEYS, "gemini_api_key": "gemini-dummy-no-network", "meta_api_key": "meta-dummy-no-network"}

# What the downloaded list holds for a model, reduced to the fields these tests read.
LISTED_WITHOUT_AUDIO = {
    "litellm_provider": "openai", "mode": "responses", "max_input_tokens": 922_000,
    "input_cost_per_token": 3e-06, "output_cost_per_token": 7e-06,
    "cache_read_input_token_cost": 1e-07, "supports_vision": True, "supports_audio_input": False,
}
# Another provider's deployment that happens to carry the same model name.
AZURE = {
    "litellm_provider": "azure", "mode": "responses", "max_input_tokens": 100_000,
    "input_cost_per_token": 5e-06, "output_cost_per_token": 9e-06, "supports_audio_input": False,
}


def _rows() -> dict:
    """Copies of LiteLLM's rows for the two test models, under any provider or prefix."""
    names = {AUDIO_MODEL, NO_AUDIO_MODEL}
    return {key: copy.deepcopy(row) for key, row in list(litellm.model_cost.items())
            if isinstance(key, str) and key.lower().rpartition("/")[2] in names}


def _set_litellm_entries(entries: dict) -> None:
    """Replace every row LiteLLM has for the two test models."""
    for key in _rows():
        litellm.model_cost.pop(key, None)
    litellm.model_cost.update(copy.deepcopy(entries))
    # LiteLLM caches lookups by name. Its own register_model clears them the same way.
    litellm.utils._invalidate_model_cost_lowercase_map()


def _table() -> dict:
    """A copy of every row in LiteLLM's model list."""
    return {key: copy.deepcopy(row) for key, row in list(litellm.model_cost.items())}


def _what_a_write_could_change() -> dict:
    """Every row of LiteLLM's list: whole if its key names the test model, else its owner and audio flag.

    LiteLLM 1.114 fills in prices of unrelated rows by itself while it answers
    lookups, so whole-row equality across the list would fail without any write.
    """
    return {key: row if AUDIO_MODEL in key.lower() else (row.get("litellm_provider"), row.get("supports_audio_input"))
            for key, row in _table().items()}


def _restore_table(saved: dict) -> None:
    for key in [key for key in list(litellm.model_cost) if key not in saved]:
        litellm.model_cost.pop(key, None)
    for key, row in saved.items():
        if litellm.model_cost.get(key) != row:
            litellm.model_cost[key] = copy.deepcopy(row)
    litellm.utils._invalidate_model_cost_lowercase_map()


@pytest.fixture
def litellm_entries():
    """Set LiteLLM's rows for the test models; the suite's own list comes back afterwards."""
    saved = _table()
    yield _set_litellm_entries
    _restore_table(saved)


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


@pytest.fixture
def audio_always_lost(monkeypatch):
    """A LiteLLM that drops the clip whatever its list says."""
    convert = openai_responses._ResponsesHandler._convert_content_to_responses_format

    def without_audio(self, content, role, *args, **kwargs):
        return [part for part in convert(self, content, role, *args, **kwargs) if part.get("type") != "input_audio"]

    monkeypatch.setattr(openai_responses._ResponsesHandler, "_convert_content_to_responses_format", without_audio)


def _list_model(model=f"openai/{AUDIO_MODEL}"):
    with openai_responses._audio_listing_lock:
        return openai_responses._list_audio_model_in_litellm(model)


def _clips_after_conversion(provider: str) -> int:
    """Audio parts left after LiteLLM converts a request for this provider's model of the same name."""
    request = openai_responses._ResponsesHandler().transform_request(
        model=AUDIO_MODEL, messages=[{"role": "user", "content": [chat_audio()]}],
        optional_params={}, litellm_params={"custom_llm_provider": provider},
        headers={}, litellm_logging_obj=SimpleNamespace(),
    )
    return len(audio_parts(request["input"]))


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

def test_a_row_litellm_already_has_keeps_its_prices_and_limits(litellm_entries):
    litellm_entries({AUDIO_MODEL: LISTED_WITHOUT_AUDIO})

    assert _list_model() is not None

    entry = litellm.model_cost[AUDIO_MODEL]
    assert entry["supports_audio_input"] is True
    kept = {field: value for field, value in LISTED_WITHOUT_AUDIO.items() if field != "supports_audio_input"}
    assert {field: entry[field] for field in kept} == kept
    assert set(_rows()) == {AUDIO_MODEL}


def test_an_unlisted_model_gets_a_row_without_prices(unlisted):
    assert _list_model() is not None

    assert _litellm_lists_audio(AUDIO_MODEL)
    [(key, entry)] = _rows().items()
    assert key == AUDIO_MODEL and entry["litellm_provider"] == "openai"
    assert not any(entry.get(field) for field in entry if "cost" in field)


def test_litellm_list_is_untouched_when_audio_already_gets_through(litellm_entries, register_calls, captured_bodies):
    listed = {**LISTED_WITHOUT_AUDIO, "supports_audio_input": True}
    litellm_entries({AUDIO_MODEL: listed})
    before = _rows()

    assert _ask_with_audio() == "OK"

    assert register_calls == []
    assert _rows() == before


def test_text_call_never_touches_litellm_list(unlisted, register_calls, captured_bodies):
    assert ask_ai(AUDIO_MODEL, "hi", config=KEYS) == "OK"
    assert register_calls == []
    assert _rows() == {}


@pytest.mark.parametrize("model", [f"openai/{NO_AUDIO_MODEL}", NO_AUDIO_MODEL, "openai/no-such-model", "no-such-model"])
def test_a_model_the_registry_says_cannot_hear_is_never_listed(unlisted, register_calls, model):
    assert _list_model(model) is None
    assert register_calls == []
    assert not _litellm_lists_audio(model.rpartition("/")[2])


def test_model_without_audio_is_still_refused_with_nothing_sent(unlisted, register_calls, captured_bodies):
    with pytest.raises(Exception) as caught:
        ask_ai(NO_AUDIO_MODEL, "transcribe", audio=[WAV_URI], config=KEYS)
    assert caught.value.code == "UNSUPPORTED_MODALITY"
    assert captured_bodies == [] and register_calls == []


def test_the_row_is_not_replayed_over_a_list_litellm_loads_later(unlisted):
    """A replayed row without prices could sit in front of the priced row a later list brings."""
    assert _list_model() is not None
    assert _litellm_lists_audio(AUDIO_MODEL)

    _set_litellm_entries({})
    reapply = getattr(litellm.utils, "reapply_runtime_model_cost_registrations", None)
    if reapply is not None:
        reapply()
        litellm.utils._invalidate_model_cost_lowercase_map()

    assert _rows() == {}
    assert AUDIO_MODEL not in getattr(litellm.utils, "_runtime_registered_model_cost", {})


def test_text_request_is_the_same_before_and_after_listing(unlisted, captured_bodies):
    tools = [{"type": "function", "function": {
        "name": "lookup", "description": "Look something up.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]

    def text_call():
        assert ask_ai(AUDIO_MODEL, "hi", system_message="Be brief.", tools=tools,
                      reasoning_effort="high", max_tokens=50, config=KEYS) == "OK"
        return captured_bodies.pop()

    before = text_call()
    assert _list_model() is not None
    assert text_call() == before


# ---------------------------------------------------------------------------
# 2b. LiteLLM's list is shared: another provider's row of the same name
# ---------------------------------------------------------------------------

OTHER_PROVIDERS_ROWS = {
    "azure owns the bare name, audio off": {AUDIO_MODEL: AZURE},
    "azure owns the bare name, audio unset": {
        AUDIO_MODEL: {field: value for field, value in AZURE.items() if field != "supports_audio_input"}},
    "azure owns the bare name, openai has a prefixed row": {
        AUDIO_MODEL: AZURE, f"openai/{AUDIO_MODEL}": LISTED_WITHOUT_AUDIO},
    "other providers list it under their own prefix": {
        f"azure/{AUDIO_MODEL}": AZURE,
        f"azure_ai/{AUDIO_MODEL}": {**AZURE, "litellm_provider": "azure_ai"},
        f"openrouter/openai/{AUDIO_MODEL}": {**AZURE, "litellm_provider": "openrouter"}},
}


def _not_openai(rows: dict) -> dict:
    return {key: row for key, row in rows.items()
            if (row.get("litellm_provider") if isinstance(row, dict) else row[0]) != "openai"}


@pytest.mark.parametrize("entries", OTHER_PROVIDERS_ROWS.values(), ids=OTHER_PROVIDERS_ROWS)
def test_openai_audio_never_changes_another_providers_row(litellm_entries, captured_bodies, entries):
    """Regression: the bare row was written whoever owned it, so an OpenAI
    request switched audio on for an Azure deployment of the same name."""
    litellm_entries(entries)
    theirs = _not_openai(_what_a_write_could_change())
    azure_says = litellm.supports_audio_input(model=AUDIO_MODEL, custom_llm_provider="azure")
    azure_clips = _clips_after_conversion("azure")

    assert _ask_with_audio() == "OK"

    _assert_one_audio_request(captured_bodies, WAV_URI)
    assert _not_openai(_what_a_write_could_change()) == theirs
    assert litellm.supports_audio_input(model=AUDIO_MODEL, custom_llm_provider="azure") == azure_says
    assert _clips_after_conversion("azure") == azure_clips


def test_a_row_without_a_provider_is_left_alone_even_if_the_request_is_refused(litellm_entries, captured_bodies):
    """LiteLLM reads a row with no provider for every provider, OpenAI included,
    and sends a write for `openai/<name>` to that same row. The row is not
    OpenAI's to change, so the request is refused where LiteLLM drops the clip."""
    nobodys = {AUDIO_MODEL: {"mode": "responses", "supports_audio_input": False, "input_cost_per_token": 5e-06}}
    litellm_entries(nobodys)
    dropped = _clips_after_conversion("openai") == 0

    if dropped:
        with pytest.raises(Exception) as caught:
            _ask_with_audio()
        assert caught.value.code == "INVALID_INPUT" and captured_bodies == []
    else:  # LiteLLM 1.100.1 never drops the clip
        assert _ask_with_audio() == "OK"
    assert _rows() == nobodys


def test_an_azure_deployment_a_host_registered_keeps_refusing_audio(unlisted, captured_bodies):
    """The reviewed failure, step by step: a host registers an Azure deployment
    with the model's name, an OpenAI audio request follows, Azure must not change."""
    litellm.register_model({AUDIO_MODEL: AZURE}, persist_across_reloads=False)
    azure_row = copy.deepcopy(litellm.model_cost[AUDIO_MODEL])
    azure_clips = _clips_after_conversion("azure")
    assert azure_row["litellm_provider"] == "azure" and azure_row["supports_audio_input"] is False

    assert _ask_with_audio() == "OK"

    _assert_one_audio_request(captured_bodies, WAV_URI)
    assert litellm.model_cost[AUDIO_MODEL] == azure_row
    assert _clips_after_conversion("azure") == azure_clips
    assert not litellm.supports_audio_input(model=AUDIO_MODEL, custom_llm_provider="azure")
    assert _litellm_lists_audio(AUDIO_MODEL) or _clips_after_conversion("openai") == 1


NAME_VARIANTS = {
    "another case": "GPT-6.3-Astra", "dated snapshot": f"{AUDIO_MODEL}-2026-12-11",
    "fine-tune": f"ft:{AUDIO_MODEL}:acme", "longer prefix": f"azure/eu/{AUDIO_MODEL}",
}


@pytest.mark.parametrize("key", NAME_VARIANTS.values(), ids=NAME_VARIANTS)
def test_no_other_row_in_the_list_changes_for_a_variant_of_the_name(unlisted, captured_bodies, key):
    """LiteLLM matches names loosely: by case, by date suffix, by base model. Wherever it
    sends the router's write, only OpenAI's own row for the exact name may change."""
    litellm.model_cost[key] = copy.deepcopy(AZURE)
    litellm.utils._invalidate_model_cost_lowercase_map()
    before = _what_a_write_could_change()

    assert _ask_with_audio() == "OK"

    _assert_one_audio_request(captured_bodies, WAV_URI)
    after = _what_a_write_could_change()
    changed = {row for row in after.keys() | before.keys() if after.get(row) != before.get(row)}
    assert changed <= {AUDIO_MODEL, f"openai/{AUDIO_MODEL}"}
    assert all(after[row]["litellm_provider"] == "openai" for row in changed)


OPENAI_ROWS = {
    "bare and prefixed rows, audio off": {
        AUDIO_MODEL: LISTED_WITHOUT_AUDIO, f"openai/{AUDIO_MODEL}": LISTED_WITHOUT_AUDIO},
    "prefixed row only, audio off": {f"openai/{AUDIO_MODEL}": LISTED_WITHOUT_AUDIO},
    "bare row, audio unset": {
        AUDIO_MODEL: {field: value for field, value in LISTED_WITHOUT_AUDIO.items() if field != "supports_audio_input"}},
}


@pytest.mark.parametrize("entries", OPENAI_ROWS.values(), ids=OPENAI_ROWS)
def test_audio_gets_through_whichever_row_litellm_reads_for_openai(litellm_entries, captured_bodies, entries):
    """Regression: with a bare and a prefixed OpenAI row, the bare one was written and LiteLLM read the other."""
    litellm_entries(entries)

    assert _ask_with_audio() == "OK"

    _assert_one_audio_request(captured_bodies, WAV_URI)
    for key, row in _rows().items():
        kept = {field: value for field, value in entries.get(key, {}).items() if field != "supports_audio_input"}
        assert row["litellm_provider"] == "openai"
        assert {field: row[field] for field in kept} == kept


FAILED_REQUEST_ROWS = {"unlisted": {}, "listed without audio": {AUDIO_MODEL: LISTED_WITHOUT_AUDIO},
                       "azure owns the bare name": {AUDIO_MODEL: AZURE}}


@pytest.mark.parametrize("entries", FAILED_REQUEST_ROWS.values(), ids=FAILED_REQUEST_ROWS)
def test_a_refused_request_leaves_litellm_list_as_it_was(litellm_entries, audio_always_lost, captured_bodies, entries):
    """The refusal stays the last word if a LiteLLM change drops audio another way."""
    litellm_entries(entries)
    before = _what_a_write_could_change()

    with pytest.raises(Exception) as caught:
        _ask_with_audio()

    assert caught.value.code == "INVALID_INPUT"
    assert "would not reach OpenAI as audio" in caught.value.message
    assert captured_bodies == []
    assert _what_a_write_could_change() == before
    assert not _litellm_lists_audio(AUDIO_MODEL)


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

    results = _together(8, _list_model)

    assert all(undo is not None for undo in results) and len(results) == 8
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


def _change_list_around_first_conversion(monkeypatch, before=None, after=None):
    """Replace LiteLLM's row for the model while the request's first conversion runs."""
    convert = openai_responses._ResponsesHandler.transform_request
    conversions = []

    def transform_request(self, *args, **kwargs):
        conversions.append(1)
        if len(conversions) == 1 and before is not None:
            _set_litellm_entries(before)
        try:
            return convert(self, *args, **kwargs)
        finally:
            if len(conversions) == 1 and after is not None:
                _set_litellm_entries(after)

    monkeypatch.setattr(openai_responses._ResponsesHandler, "transform_request", transform_request)
    return conversions


def test_audio_gets_through_when_the_list_loses_the_model_mid_request(litellm_entries, monkeypatch, captured_bodies):
    """Regression: the list was read once before converting. A reload that
    published a row without audio after that read got the request refused."""
    litellm_entries({AUDIO_MODEL: {**LISTED_WITHOUT_AUDIO, "supports_audio_input": True}})
    _change_list_around_first_conversion(monkeypatch, before={AUDIO_MODEL: LISTED_WITHOUT_AUDIO})

    assert _ask_with_audio() == "OK"
    _assert_one_audio_request(captured_bodies, WAV_URI)


def test_audio_gets_through_when_the_list_gains_the_model_mid_request(
        litellm_entries, monkeypatch, register_calls, captured_bodies):
    """LiteLLM 1.114's download can land between the conversion that lost the clip and the check."""
    litellm_entries({AUDIO_MODEL: LISTED_WITHOUT_AUDIO})
    conversions = _change_list_around_first_conversion(
        monkeypatch, after={AUDIO_MODEL: {**LISTED_WITHOUT_AUDIO, "supports_audio_input": True}})

    assert _ask_with_audio() == "OK"
    _assert_one_audio_request(captured_bodies, WAV_URI)
    assert register_calls == []
    assert len(conversions) <= 2
