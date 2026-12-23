"""Audio reaches the provider whatever LiteLLM's model list says about the model.

LiteLLM 1.106.0 and later removes audio from an OpenAI Responses request
unless its model list marks the model audio capable. The list inside the
package does not know `gpt-6.3-astra`, and it is the only list when
`LITELLM_LOCAL_MODEL_COST_MAP=True` (Solar Sailer sets it) or the download of
the current list fails. The router's registry decides which models take audio.

LiteLLM's list is shared by every provider and thread in the process, so the
router only reads it. LiteLLM also keeps the audio when the `base_model` of
the one call is audio capable, and the router passes an OpenAI audio model the
list already has. Nothing is registered and nothing is undone.

These tests set LiteLLM's entry for the model themselves, so they cover the
bug on either list. `scripts/test_litellm_versions.py` also runs the whole
suite on the packaged list.
"""

import contextlib
import copy
import functools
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


# A deployment a host application registers while a request runs.
DEPLOYMENT = {"litellm_provider": "azure", "mode": "responses",
              "input_cost_per_token": 5e-06, "output_cost_per_token": 9e-06}

# A name holding one of these belongs to a test: the test model, or a deployment a test registers.
TEST_NAMES = (AUDIO_MODEL, "review-invoice")


def _name_collections() -> dict:
    """LiteLLM's module-level lists and sets, by where they live. `litellm.register_model`
    adds the model's name to several of them besides writing its row."""
    found = {}
    for attribute, value in list(vars(litellm).items()):
        if attribute == "model_cost":
            continue
        if isinstance(value, (list, set)):
            found[attribute] = value
        elif isinstance(value, dict):
            found.update({f"{attribute}[{key!r}]": names for key, names in list(value.items())
                          if isinstance(names, (list, set))})
    return found


def _test_names_in(names) -> list:
    return sorted(name for name in list(names)
                  if isinstance(name, str) and any(mark in name.lower() for mark in TEST_NAMES))


@contextlib.contextmanager
def _litellm_list_put_back():
    """Whatever a test does to LiteLLM's rows, and the names it registers, are gone afterwards."""
    rows = _table()
    names = {where: set(_test_names_in(collection)) for where, collection in _name_collections().items()}
    try:
        yield
    finally:
        _restore_table(rows)
        for where, collection in _name_collections().items():
            for name in set(_test_names_in(collection)) - names.get(where, set()):
                while name in collection:
                    collection.remove(name)


@pytest.fixture
def litellm_entries():
    """Set LiteLLM's rows for the test models; the suite's own list and names come back afterwards."""
    with _litellm_list_put_back():
        yield _set_litellm_entries


def test_a_deployment_a_test_registers_is_gone_from_litellm_afterwards():
    """Regression: the fixture put the rows back and left the registered names in LiteLLM's
    lists of each provider's models, so a test could change what a later one found."""
    before = _names_litellm_keeps()

    with _litellm_list_put_back():
        litellm.register_model({"azure/review-invoice-v1": dict(DEPLOYMENT), AUDIO_MODEL: copy.deepcopy(AZURE)},
                               persist_across_reloads=False)
        # Which lists a registration adds the name to differs by LiteLLM version and provider.
        openai_names = litellm.open_ai_chat_completion_models
        (openai_names.add if isinstance(openai_names, set) else openai_names.append)("review-invoice-v2")
        assert _names_litellm_keeps() != before

    assert _names_litellm_keeps() == before
    assert "azure/review-invoice-v1" not in litellm.model_cost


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


def _clips_after_conversion(provider: str) -> int:
    """Audio parts left after LiteLLM converts a request for this provider's model of the same name."""
    request = openai_responses._ResponsesHandler().transform_request(
        model=AUDIO_MODEL, messages=[{"role": "user", "content": [chat_audio()]}],
        optional_params={}, litellm_params={"custom_llm_provider": provider},
        headers={}, litellm_logging_obj=SimpleNamespace(),
    )
    return len(audio_parts(request["input"]))


@pytest.fixture
def drops_audio(unlisted):
    """Whether this LiteLLM removes audio for a model its list does not mark. 1.100.1 never does."""
    return _clips_after_conversion("openai") == 0


def _around_conversion(monkeypatch, number, before=None, after=None):
    """Call `before` or `after` around a request's conversion of that number. Returns the litellm_params of each."""
    convert = openai_responses._ResponsesHandler.transform_request
    conversions = []

    def transform_request(self, *args, **kwargs):
        conversions.append(dict(kwargs["litellm_params"]))
        mine = len(conversions) == number
        if mine and before is not None:
            before()
        try:
            return convert(self, *args, **kwargs)
        finally:
            if mine and after is not None:
                after()

    monkeypatch.setattr(openai_responses._ResponsesHandler, "transform_request", transform_request)
    return conversions


def _names_litellm_keeps() -> dict:
    """Where LiteLLM's lists and sets of model names, outside its model list, hold a test's name."""
    found = {"replayed over a reloaded list": _test_names_in(getattr(litellm.utils, "_runtime_registered_model_cost", ()))}
    found.update({where: _test_names_in(names) for where, names in _name_collections().items()})
    found.update({f"keys of {attribute}": _test_names_in(value) for attribute, value in list(vars(litellm).items())
                  if isinstance(value, dict) and attribute != "model_cost"})
    return {where: names for where, names in found.items() if names}


def _shared_state() -> tuple:
    """Everything in LiteLLM that a registration of the test model could change."""
    return _what_a_write_could_change(), _names_litellm_keeps()


def _openai_audio_rows() -> list:
    return [key for key, row in _table().items()
            if row.get("litellm_provider") == "openai" and row.get("supports_audio_input") is True]


def _remove_openai_audio_rows() -> None:
    """Leave LiteLLM's list without an OpenAI model it marks audio capable. `litellm_entries` puts them back."""
    for key in _openai_audio_rows():
        litellm.model_cost.pop(key, None)
    litellm.utils._invalidate_model_cost_lowercase_map()


def _request(model=f"openai/{AUDIO_MODEL}", messages=None, options=None) -> dict:
    """The request the router would send, built the way `complete_openai_responses` builds it."""
    request = openai_responses._responses_request(
        openai_responses._ResponsesHandler(), model,
        messages or [{"role": "user", "content": [{"type": "text", "text": "transcribe"}, chat_audio()]}],
        options or {})
    request.pop("litellm_logging_obj", None)
    return request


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
# 2. The capability travels with the one call
# ---------------------------------------------------------------------------

def test_the_capability_is_passed_for_the_one_conversion_and_not_sent(
        drops_audio, register_calls, captured_bodies, monkeypatch):
    """Sent on, `base_model` would be the model LiteLLM prices and logs the call under."""
    conversions = _around_conversion(monkeypatch, 0)
    sent = []
    real = litellm.responses
    monkeypatch.setattr(litellm, "responses", lambda **kwargs: sent.append(kwargs) or real(**kwargs))

    assert _ask_with_audio() == "OK"

    body = _assert_one_audio_request(captured_bodies, WAV_URI)
    [kwargs] = sent
    assert "base_model" not in kwargs and "base_model" not in body
    assert kwargs["model"].rpartition("/")[2] == AUDIO_MODEL and body["model"] == AUDIO_MODEL
    assert register_calls == []
    assert conversions[0] == {"custom_llm_provider": "openai"}
    if drops_audio:
        [borrowed] = conversions[1:]
        assert borrowed == {"custom_llm_provider": "openai", "base_model": borrowed["base_model"]}
        assert borrowed["base_model"] in _openai_audio_rows()
    else:
        assert len(conversions) == 1


def test_the_borrowed_model_is_openais_own_audio_row(litellm_entries):
    """Another provider's audio model says nothing about what OpenAI takes."""
    assert openai_responses._litellm_audio_model() in _openai_audio_rows()

    _remove_openai_audio_rows()

    assert any(row.get("supports_audio_input") is True for row in _table().values())
    assert openai_responses._litellm_audio_model() is None


def test_request_is_refused_when_litellm_has_no_openai_audio_model(drops_audio, register_calls, captured_bodies):
    _remove_openai_audio_rows()
    before = _shared_state()

    if drops_audio:
        with pytest.raises(Exception) as caught:
            _ask_with_audio()
        assert caught.value.code == "INVALID_INPUT"
        assert "would not reach OpenAI as audio" in caught.value.message
        assert captured_bodies == []
    else:
        assert _ask_with_audio() == "OK"
    assert _shared_state() == before and register_calls == []


@pytest.mark.parametrize("model", [f"openai/{NO_AUDIO_MODEL}", NO_AUDIO_MODEL, "openai/no-such-model", "no-such-model"])
def test_a_model_the_registry_says_cannot_hear_never_gets_the_capability(unlisted, audio_always_lost, monkeypatch, model):
    conversions = _around_conversion(monkeypatch, 0)

    with pytest.raises(Exception) as caught:
        _request(model)

    assert caught.value.code == "INVALID_INPUT"
    assert conversions == [{"custom_llm_provider": "openai"}]


def test_model_without_audio_is_still_refused_with_nothing_sent(unlisted, register_calls, captured_bodies, monkeypatch):
    conversions = _around_conversion(monkeypatch, 0)

    with pytest.raises(Exception) as caught:
        ask_ai(NO_AUDIO_MODEL, "transcribe", audio=[WAV_URI], config=KEYS)

    assert caught.value.code == "UNSUPPORTED_MODALITY"
    assert captured_bodies == [] and register_calls == [] and conversions == []


def test_text_call_is_converted_once_without_the_capability(unlisted, register_calls, captured_bodies, monkeypatch):
    conversions = _around_conversion(monkeypatch, 0)
    before = _shared_state()

    assert ask_ai(AUDIO_MODEL, "hi", config=KEYS) == "OK"

    assert conversions == [{"custom_llm_provider": "openai"}]
    assert _shared_state() == before and register_calls == []


def test_audio_is_converted_once_when_litellm_marks_the_model_itself(litellm_entries, register_calls, captured_bodies, monkeypatch):
    litellm_entries({AUDIO_MODEL: {**LISTED_WITHOUT_AUDIO, "supports_audio_input": True}})
    conversions = _around_conversion(monkeypatch, 0)
    before = _shared_state()

    assert _ask_with_audio() == "OK"

    assert conversions == [{"custom_llm_provider": "openai"}]
    assert _shared_state() == before and register_calls == []


def test_the_request_equals_the_one_litellm_builds_when_its_list_marks_the_model(litellm_entries):
    """`base_model` must carry the audio and steer nothing else: prompt cache marks, tools, reasoning."""
    cached = {"cache_control": {"type": "ephemeral"}}
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "Be brief.", **cached}]},
        {"role": "user", "content": [{"type": "text", "text": "transcribe", **cached}, chat_audio(),
                                     {"type": "text", "text": "then translate"}]},
        {"role": "assistant", "content": "Which language?"},
        {"role": "user", "content": "French."},
    ]
    options = {"reasoning_effort": "high", "max_tokens": 50, "tools": [{"type": "function", "function": {
        "name": "lookup", "description": "Look something up.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]}

    litellm_entries({AUDIO_MODEL: {**LISTED_WITHOUT_AUDIO, "supports_audio_input": True}})
    marked = _request(messages=messages, options=options)
    litellm_entries({AUDIO_MODEL: LISTED_WITHOUT_AUDIO})
    borrowed = _request(messages=messages, options=options)

    assert len(audio_parts(marked["input"])) == 1
    assert borrowed == marked


# ---------------------------------------------------------------------------
# 3. LiteLLM's list is shared: an audio request changes nothing in it
# ---------------------------------------------------------------------------

def _without(row: dict, field: str = "supports_audio_input") -> dict:
    return {key: value for key, value in row.items() if key != field}


LISTS = {
    "unlisted": {},
    "openai bare row, audio off": {AUDIO_MODEL: LISTED_WITHOUT_AUDIO},
    "openai bare row, audio unset": {AUDIO_MODEL: _without(LISTED_WITHOUT_AUDIO)},
    "openai bare and prefixed rows, audio off": {
        AUDIO_MODEL: LISTED_WITHOUT_AUDIO, f"openai/{AUDIO_MODEL}": LISTED_WITHOUT_AUDIO},
    "openai prefixed row only, audio off": {f"openai/{AUDIO_MODEL}": LISTED_WITHOUT_AUDIO},
    "a row without a provider, audio off": {
        AUDIO_MODEL: {"mode": "responses", "supports_audio_input": False, "input_cost_per_token": 5e-06}},
    "azure owns the bare name, audio off": {AUDIO_MODEL: AZURE},
    "azure owns the bare name, audio unset": {AUDIO_MODEL: _without(AZURE)},
    "azure owns the bare name, openai has a prefixed row": {
        AUDIO_MODEL: AZURE, f"openai/{AUDIO_MODEL}": LISTED_WITHOUT_AUDIO},
    # Round 2 finding 1: LiteLLM answers an unset capability from the bare row, so a
    # bare row written for OpenAI switched audio on for this Azure deployment.
    "azure lists it under its own prefix, audio unset": {f"azure/{AUDIO_MODEL}": _without(AZURE)},
    "other providers list it under their own prefix": {
        f"azure/{AUDIO_MODEL}": AZURE,
        f"azure_ai/{AUDIO_MODEL}": {**AZURE, "litellm_provider": "azure_ai"},
        f"openrouter/openai/{AUDIO_MODEL}": {**AZURE, "litellm_provider": "openrouter"}},
    "another case": {"GPT-6.3-Astra": AZURE},
    "dated snapshot": {f"{AUDIO_MODEL}-2026-12-11": AZURE},
    "fine-tune": {f"ft:{AUDIO_MODEL}:acme": AZURE},
    "longer prefix": {f"azure/eu/{AUDIO_MODEL}": AZURE},
}


def _azure_answers() -> tuple:
    return (litellm.supports_audio_input(model=AUDIO_MODEL, custom_llm_provider="azure"),
            _clips_after_conversion("azure"))


@pytest.mark.parametrize("entries", LISTS.values(), ids=LISTS)
def test_an_audio_request_changes_nothing_in_litellm(litellm_entries, register_calls, captured_bodies, entries):
    """Whatever rows share the model's name, the request gets through and every row,
    every list of names and Azure's real conversion are as before."""
    litellm_entries(entries)
    azure = _azure_answers()
    _clips_after_conversion("openai")  # LiteLLM fills in fields of a row the first time it reads it
    before = _shared_state()

    assert _ask_with_audio() == "OK"

    _assert_one_audio_request(captured_bodies, WAV_URI)
    assert register_calls == []
    assert _shared_state() == before
    assert _azure_answers() == azure


HOST_DEPLOYMENTS = {
    "the bare name, audio off": {AUDIO_MODEL: AZURE},
    "its own prefix, audio unset (round 2 finding 1)": {f"azure/{AUDIO_MODEL}": _without(AZURE)},
}


@pytest.mark.parametrize("deployment", HOST_DEPLOYMENTS.values(), ids=HOST_DEPLOYMENTS)
def test_an_azure_deployment_a_host_registered_keeps_refusing_audio(unlisted, drops_audio, captured_bodies, deployment):
    """The reviewed failures, step by step: a host registers an Azure deployment
    with the model's name, an OpenAI audio request follows, Azure must not change."""
    litellm.register_model(copy.deepcopy(deployment), persist_across_reloads=False)
    azure = _azure_answers()
    assert azure == (False, 0 if drops_audio else 1)
    before = _shared_state()

    assert _ask_with_audio() == "OK"

    _assert_one_audio_request(captured_bodies, WAV_URI)
    assert _azure_answers() == azure
    assert _shared_state() == before


REFUSED = {"unlisted": {}, "listed without audio": {AUDIO_MODEL: LISTED_WITHOUT_AUDIO},
           "azure owns the bare name": {AUDIO_MODEL: AZURE}}


@pytest.mark.parametrize("entries", REFUSED.values(), ids=REFUSED)
def test_a_refused_request_leaves_litellm_as_it_was(
        litellm_entries, audio_always_lost, register_calls, captured_bodies, entries):
    """The refusal stays the last word if a LiteLLM change drops audio another way.

    Round 2 finding 4: a registration that was undone still left the model's name
    in LiteLLM's lists of each provider's models."""
    litellm_entries(entries)
    before = _shared_state()

    with pytest.raises(Exception) as caught:
        _ask_with_audio()

    assert caught.value.code == "INVALID_INPUT"
    assert "would not reach OpenAI as audio" in caught.value.message
    assert captured_bodies == []
    assert _shared_state() == before and register_calls == []
    assert not _litellm_lists_audio(AUDIO_MODEL)


@pytest.mark.parametrize("entries", [{}, {AUDIO_MODEL: LISTED_WITHOUT_AUDIO}], ids=["unlisted", "listed without audio"])
def test_a_conversion_that_raises_leaves_litellm_as_it_was(
        litellm_entries, drops_audio, register_calls, monkeypatch, entries):
    """Round 2 finding 3: an exception after the registration skipped its undo."""
    litellm_entries(entries)
    before = _shared_state()

    def fail():
        raise RuntimeError("conversion failed")

    conversions = _around_conversion(monkeypatch, 2 if drops_audio else 1, before=fail)

    with pytest.raises(RuntimeError, match="conversion failed"):
        _request()

    assert len(conversions) == (2 if drops_audio else 1)
    assert _shared_state() == before and register_calls == []


# ---------------------------------------------------------------------------
# 4. Other threads write LiteLLM's list while a request is built
# ---------------------------------------------------------------------------

def _another_thread_registers_at_every_step(monkeypatch) -> dict:
    """Each time the request converts, asks LiteLLM about audio or registers a
    model, another thread registers one more priced Azure deployment."""
    host_registers = litellm.register_model
    registered = {}

    def register_one():
        key = f"azure/review-invoice-v{len(registered) + 1}"
        registered[key] = dict(DEPLOYMENT)
        thread = threading.Thread(target=host_registers, args=({key: dict(DEPLOYMENT)},),
                                  kwargs={"persist_across_reloads": False})
        thread.start()
        thread.join(timeout=60)

    def then_register(step):
        @functools.wraps(step)
        def stepped(*args, **kwargs):
            try:
                return step(*args, **kwargs)
            finally:
                register_one()
        return stepped

    monkeypatch.setattr(openai_responses._ResponsesHandler, "transform_request",
                        then_register(openai_responses._ResponsesHandler.transform_request))
    for step in ("supports_audio_input", "register_model"):
        monkeypatch.setattr(litellm, step, then_register(getattr(litellm, step)))
    return registered


def test_a_deployment_another_thread_registers_mid_request_keeps_its_row(unlisted, captured_bodies, monkeypatch):
    """Round 2 finding 2: the undo took every row that appeared during the request for its own and deleted it."""
    registered = _another_thread_registers_at_every_step(monkeypatch)

    assert _ask_with_audio() == "OK"

    _assert_one_audio_request(captured_bodies, WAV_URI)
    assert registered
    for key, row in registered.items():
        kept = litellm.model_cost.get(key) or {}
        assert {field: kept.get(field) for field in row} == row, key


def test_a_list_published_between_the_two_conversions_keeps_its_rows(drops_audio, register_calls, captured_bodies, monkeypatch):
    """Round 2 finding 2: the undo deleted a priced row that a list loaded after the registration brought."""
    published = {AUDIO_MODEL: LISTED_WITHOUT_AUDIO}
    conversions = _around_conversion(monkeypatch, 2, before=lambda: _set_litellm_entries(published))

    assert _ask_with_audio() == "OK"

    _assert_one_audio_request(captured_bodies, WAV_URI)
    assert len(conversions) == (2 if drops_audio else 1)
    assert _rows() == (published if drops_audio else {})
    assert register_calls == []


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


def test_audio_requests_that_arrive_together_all_get_through(unlisted, register_calls, captured_bodies):
    before = _shared_state()

    results = _together(6, _ask_with_audio)

    assert results == ["OK"] * 6
    assert len(captured_bodies) == 6
    for path, body in captured_bodies:
        _assert_one_audio_request([(path, body)], WAV_URI)
    assert _shared_state() == before and register_calls == []


# ---------------------------------------------------------------------------
# 4b. Cost: LiteLLM's list has no price for a model it does not know
# ---------------------------------------------------------------------------

def test_openai_audio_models_are_priced_by_the_registry():
    """LiteLLM may not know such a model, so its price cannot come from LiteLLM's list."""
    for alias, model in MODEL_CONFIG.items():
        if model.is_openai and model.supports_audio_input:
            assert model.authoritative_pricing and model.pricing, alias


@pytest.mark.parametrize("entries", [{}, {AUDIO_MODEL: LISTED_WITHOUT_AUDIO}], ids=["unlisted", "listed without audio"])
def test_audio_call_reports_the_registry_price(litellm_entries, captured_bodies, entries):
    """Not the price of the model whose capability the conversion borrowed."""
    litellm_entries(entries)
    pricing = MODEL_CONFIG[AUDIO_MODEL].pricing

    response = _ask_with_audio(rich_response=True)

    # The fake reply bills one input and one output token.
    assert response.cost == pytest.approx((pricing["input"] + pricing["output"]) / 1_000_000)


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

def test_audio_still_gets_through_after_litellm_replaces_its_list(litellm_entries, register_calls, captured_bodies):
    """LiteLLM 1.114 starts on its packaged list and installs the downloaded one later.

    A host application can also reload the list. The router keeps nothing in
    it, so every audio request reads the list it finds.
    """
    for entries in ({}, {AUDIO_MODEL: LISTED_WITHOUT_AUDIO}, {}):
        litellm_entries(entries)
        assert _ask_with_audio() == "OK"
    assert len(captured_bodies) == 3
    for request in captured_bodies:
        _assert_one_audio_request([request], WAV_URI)
    assert register_calls == []


def test_audio_gets_through_when_the_list_loses_the_model_mid_request(litellm_entries, monkeypatch, captured_bodies):
    """Regression: the list was read once before converting. A reload that
    published a row without audio after that read got the request refused."""
    litellm_entries({AUDIO_MODEL: {**LISTED_WITHOUT_AUDIO, "supports_audio_input": True}})
    _around_conversion(monkeypatch, 1, before=lambda: _set_litellm_entries({AUDIO_MODEL: LISTED_WITHOUT_AUDIO}))

    assert _ask_with_audio() == "OK"
    _assert_one_audio_request(captured_bodies, WAV_URI)


def test_audio_gets_through_when_the_list_gains_the_model_mid_request(
        litellm_entries, monkeypatch, register_calls, captured_bodies):
    """LiteLLM 1.114's download can land between the conversion that lost the clip and the next one."""
    litellm_entries({AUDIO_MODEL: LISTED_WITHOUT_AUDIO})
    listed = {AUDIO_MODEL: {**LISTED_WITHOUT_AUDIO, "supports_audio_input": True}}
    conversions = _around_conversion(monkeypatch, 1, after=lambda: _set_litellm_entries(listed))

    assert _ask_with_audio() == "OK"
    _assert_one_audio_request(captured_bodies, WAV_URI)
    assert register_calls == [] and _rows() == listed
    assert len(conversions) <= 2
