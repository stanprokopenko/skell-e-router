"""Audio input to OpenAI must leave as an audio part, never as text.

Regression: LiteLLM's chat-to-Responses conversion turned an unknown
``input_audio`` part into ``input_text`` holding ``str(part)``, so a 576 KB WAV
was billed as ~517,000 text tokens. Every test here runs offline.
"""

import base64
import os
from unittest.mock import MagicMock

import pytest
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)

from skell_e_router import ask_ai
from skell_e_router import openai_responses
from skell_e_router.model_config import MODEL_CONFIG
from skell_e_router.openai_responses import (
    _ResponsesHandler,
    check_audio_size,
    complete_openai_responses,
    responses_audio_part,
)
from skell_e_router.utils import RouterError, _check_openai_audio
from tests.helpers import CHAT_COMPLETIONS_MODEL
from tests.test_audit_fixes import _DUMMY_KEYS, captured_bodies  # noqa: F401  (fixture)
from tests.test_responses_storage import captured_stream_bodies  # noqa: F401


AUDIO_MODEL = "gpt-6.3-astra"
B64 = base64.b64encode(b"RIFF fake wave bytes for tests").decode()
WAV_URI = f"data:audio/wav;base64,{B64}"

OPENAI_NO_AUDIO = sorted(alias for alias, m in MODEL_CONFIG.items()
                         if m.provider == "openai" and not m.supports_audio_input)


def chat_audio(data=B64, fmt="wav"):
    return {"type": "input_audio", "input_audio": {"data": data, "format": fmt}}


def transform(content):
    """Run the router's handler the same way complete_openai_responses does."""
    request = openai_responses._responses_request(
        _ResponsesHandler(), "openai/gpt-6.3-astra", [{"role": "user", "content": content}], {})
    return request["input"]


def user_content(body):
    [message] = [item for item in body["input"] if item.get("role") == "user"]
    return message["content"]


def text_parts(body):
    return [part["text"] for item in body["input"] if isinstance(item.get("content"), list)
            for part in item["content"] if part.get("type") == "input_text"]


def assert_raises_code(code, fn, *args, **kwargs):
    with pytest.raises(RouterError) as info:
        fn(*args, **kwargs)
    assert info.value.code == code, info.value
    return info.value


# ---------------------------------------------------------------------------
# 1. responses_audio_part
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt,mime", [
    ("wav", "audio/wav"), ("mp3", "audio/mpeg"), ("mp4", "audio/mp4"),
    ("webm", "audio/webm"), ("ogg", "audio/ogg"),
])
def test_audio_part_maps_format_to_data_url(fmt, mime):
    assert responses_audio_part(chat_audio(fmt=fmt)) == {
        "type": "input_audio", "audio_url": f"data:{mime};base64,{B64}"}


@pytest.mark.parametrize("fmt", ["flac", "aiff", None])
def test_audio_part_refuses_unsupported_format(fmt):
    assert_raises_code("INVALID_INPUT", responses_audio_part, chat_audio(fmt=fmt))


@pytest.mark.parametrize("part", [
    {"type": "input_audio"},
    {"type": "input_audio", "input_audio": "not a dict"},
    {"type": "input_audio", "input_audio": {"format": "wav"}},
    chat_audio(data=""),
    chat_audio(data=12345),
    chat_audio(data=None),
])
def test_audio_part_refuses_missing_data(part):
    assert_raises_code("INVALID_INPUT", responses_audio_part, part)


@pytest.mark.parametrize("part", [
    {"type": "input_audio", "audio_url": WAV_URI},
    {"type": "input_audio", "file_id": "file-abc"},
])
def test_audio_part_already_in_responses_shape_is_unchanged(part):
    assert responses_audio_part(part) is part


# ---------------------------------------------------------------------------
# 2. _ResponsesHandler conversion
# ---------------------------------------------------------------------------

def test_handler_sends_audio_as_audio_part():
    [message] = transform([{"type": "text", "text": "transcribe"}, chat_audio()])
    assert message["content"] == [
        {"type": "input_text", "text": "transcribe"},
        {"type": "input_audio", "audio_url": WAV_URI},
    ]
    assert not any(B64 in p.get("text", "") for p in message["content"])


def test_handler_still_converts_text_image_and_file():
    [message] = transform([
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "file", "file": {"file_id": "file-1"}},
    ])
    text, image, file = message["content"]
    assert text == {"type": "input_text", "text": "hi"}
    assert image["type"] == "input_image" and image["image_url"] == "data:image/png;base64,AAAA"
    assert file == {"type": "input_file", "file_id": "file-1"}


def test_handler_refuses_unknown_part_without_text():
    err = assert_raises_code("INVALID_INPUT", transform,
                             [{"type": "video_url", "video_url": {"url": "https://x/v.mp4"}}])
    assert err.details["part_type"] == "video_url"


def test_handler_sends_unknown_part_with_text_as_that_text():
    [message] = transform([{"type": "custom_note", "text": "plain words"}])
    texts = [p["text"] for p in message["content"] if p.get("type") == "input_text"]
    assert texts == ["plain words"]


# ---------------------------------------------------------------------------
# 3. End to end through ask_ai
# ---------------------------------------------------------------------------

def _assert_one_audio_request(captured, expected_url):
    assert len(captured) == 1
    path, body = captured[0]
    assert path.endswith("/responses")
    assert {"type": "input_audio", "audio_url": expected_url} in user_content(body)
    b64 = expected_url.partition(",")[2]
    assert not any(b64 in text for text in text_parts(body))
    return body


def test_ask_ai_sends_data_uri_audio_as_audio(captured_bodies):
    assert ask_ai(AUDIO_MODEL, "transcribe", audio=[WAV_URI], config=_DUMMY_KEYS) == "OK"
    _assert_one_audio_request(captured_bodies, WAV_URI)


def test_streaming_audio_and_file_keep_order(captured_stream_bodies):
    file = {"type": "input_audio", "file_id": "file-abc"}
    messages = [{"role": "user", "content": [chat_audio(), file]}]
    assert ask_ai(AUDIO_MODEL, messages, stream=True, config=_DUMMY_KEYS) == "OK"
    body = _assert_one_audio_request(captured_stream_bodies, WAV_URI)
    assert user_content(body)[1] == file
    assert body["store"] is False


def test_ask_ai_sends_wav_file_as_audio_not_text(captured_bodies, tmp_path):
    raw = b"RIFF" + os.urandom(300_000)
    clip = tmp_path / "clip.wav"
    clip.write_bytes(raw)

    assert ask_ai(AUDIO_MODEL, "transcribe", audio=[str(clip)], config=_DUMMY_KEYS) == "OK"

    body = _assert_one_audio_request(
        captured_bodies, "data:audio/wav;base64," + base64.b64encode(raw).decode())
    # The bug sent ~800,000 characters of text here.
    assert sum(len(t) for t in text_parts(body)) < 1_000


def test_ask_ai_list_input_with_embedded_audio_part(captured_bodies):
    messages = [{"role": "user", "content": [{"type": "text", "text": "transcribe"}, chat_audio()]}]
    assert ask_ai(AUDIO_MODEL, messages, config=_DUMMY_KEYS) == "OK"
    _assert_one_audio_request(captured_bodies, WAV_URI)


def test_ask_ai_refuses_flac_for_openai_before_sending(captured_bodies):
    flac_uri = f"data:audio/flac;base64,{B64}"
    assert_raises_code("INVALID_INPUT", ask_ai, AUDIO_MODEL, "hi", audio=[flac_uri], config=_DUMMY_KEYS)
    assert captured_bodies == []


@pytest.mark.parametrize("extension,mime", [("mp4", "mp4"), ("m4a", "mp4"), ("WEBM", "webm")])
def test_local_audio_containers_use_audio_mime(captured_bodies, tmp_path, extension, mime):
    clip = tmp_path / f"sound.{extension}"
    clip.write_bytes(b"ABC")
    ask_ai(AUDIO_MODEL, "hi", audio=[str(clip)], config=_DUMMY_KEYS)
    _assert_one_audio_request(captured_bodies, f"data:audio/{mime};base64,QUJD")


@pytest.mark.parametrize("part", [
    {"audio_url": "data:audio/flac;base64,QUJD"},
    {"audio_url": "data:audio/wav,QUJD"},
    {"audio_url": "data:audio/wav;base64,"},
    {"audio_url": "data:audio/wav;base64,!!!!"},
    {"audio_url": "https://example.org/clip.wav"},
    {"audio_url": WAV_URI, "file_id": "file-1"},
    {"file_id": " "}, {"file_id": None},
    {"input_audio": {"format": [], "data": B64}},
    {"input_audio": {"format": "wav", "data": "!!!!"}},
])
def test_invalid_message_audio_stops_before_http(captured_bodies, part):
    messages = [{"role": "user", "content": [{"type": "input_audio", **part}]}]
    assert_raises_code("INVALID_INPUT", ask_ai, AUDIO_MODEL, messages, config=_DUMMY_KEYS, stream=True)
    assert captured_bodies == []


@pytest.mark.parametrize("role", ["user", "tool"])
@pytest.mark.parametrize("content", [
    {"type": "audio", "data": B64},
    [{"type": [], "data": B64}],
])
def test_malformed_content_is_never_stringified(captured_bodies, role, content):
    messages = [{"role": role, "content": content}]
    if role == "tool":
        messages[0]["tool_call_id"] = "call_123"
    assert_raises_code("INVALID_INPUT", ask_ai, AUDIO_MODEL, messages, config=_DUMMY_KEYS)
    assert captured_bodies == []


@pytest.mark.parametrize("key", ["messages", "input"])
@pytest.mark.parametrize("model", [CHAT_COMPLETIONS_MODEL, AUDIO_MODEL])
def test_body_cannot_bypass_audio_checks(captured_bodies, chat_completions_model, key, model):
    overrides = {key: [{"role": "user", "content": [chat_audio()]}]}
    assert_raises_code("INVALID_INPUT", ask_ai, model, "hi", extra_body=overrides, config=_DUMMY_KEYS)
    assert captured_bodies == []


def test_anthropic_litellm_refuses_audio_instead_of_dropping_it(captured_bodies):
    assert_raises_code("UNSUPPORTED_MODALITY", ask_ai, "claude-opus-5-5", "hi",
                       config={"anthropic_api_key": "dummy"}, audio=[WAV_URI], direct_sdk=False)
    assert captured_bodies == []


# ---------------------------------------------------------------------------
# 4. Fail fast on OpenAI models that cannot hear
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alias", OPENAI_NO_AUDIO)
def test_openai_model_without_audio_refuses_before_sending(captured_bodies, alias):
    err = assert_raises_code("UNSUPPORTED_MODALITY", ask_ai, alias, "hi",
                             audio=[WAV_URI], config=_DUMMY_KEYS)
    assert AUDIO_MODEL in err.message
    assert captured_bodies == []


def test_openai_model_without_audio_refuses_list_input(captured_bodies):
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}, chat_audio()]}]
    assert_raises_code("UNSUPPORTED_MODALITY", ask_ai, OPENAI_NO_AUDIO[0], messages, config=_DUMMY_KEYS)
    assert captured_bodies == []


def test_check_skips_non_openai_models():
    gemini = next(m for m in MODEL_CONFIG.values() if m.provider == "gemini")
    messages = [{"role": "user", "content": [chat_audio(fmt="flac")]}]
    assert _check_openai_audio(gemini, "gemini", messages) is None


def test_check_passes_openai_model_without_audio_in_messages():
    model = MODEL_CONFIG[OPENAI_NO_AUDIO[0]]
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert _check_openai_audio(model, OPENAI_NO_AUDIO[0], messages) is None


# ---------------------------------------------------------------------------
# 5. Size guard
# ---------------------------------------------------------------------------

def test_real_size_limits():
    assert openai_responses.MAX_INLINE_AUDIO_URL_BYTES == 50 * 1024 * 1024
    assert openai_responses.MAX_REQUEST_AUDIO_BYTES == 64 * 1024 * 1024


@pytest.fixture
def small_limits(monkeypatch):
    # A 100-char base64 clip makes a 122-char URL holding 75 decoded bytes.
    monkeypatch.setattr(openai_responses, "MAX_INLINE_AUDIO_URL_BYTES", 200)
    monkeypatch.setattr(openai_responses, "MAX_REQUEST_AUDIO_BYTES", 200)


def b64_uri(chars):
    return "data:audio/wav;base64," + "A" * chars


def test_clip_over_per_clip_limit_is_refused(small_limits, captured_bodies):
    assert_raises_code("INVALID_INPUT", ask_ai, AUDIO_MODEL, "hi", audio=[b64_uri(300)], config=_DUMMY_KEYS)
    assert captured_bodies == []


def test_clips_over_request_total_are_refused(small_limits, captured_bodies):
    clips = [b64_uri(100)] * 3  # each 122 chars < 200; 225 decoded bytes > 200
    assert_raises_code("INVALID_INPUT", ask_ai, AUDIO_MODEL, "hi", audio=clips, config=_DUMMY_KEYS)
    assert captured_bodies == []


def test_file_id_audio_does_not_count_toward_size(small_limits):
    parts = [{"type": "input_audio", "file_id": f"file-{i}"} for i in range(50)]
    check_audio_size(parts + [chat_audio(data="A" * 100)])


def test_request_limit_counts_decoded_bytes_without_padding(monkeypatch, captured_bodies):
    monkeypatch.setattr(openai_responses, "MAX_REQUEST_AUDIO_BYTES", 4)
    uri = "data:audio/wav;base64,QUJDRA=="
    ask_ai(AUDIO_MODEL, "hi", audio=[uri], config=_DUMMY_KEYS)
    _assert_one_audio_request(captured_bodies, uri)


def test_clip_under_both_limits_is_sent(small_limits, captured_bodies):
    uri = b64_uri(100)
    assert ask_ai(AUDIO_MODEL, "hi", audio=[uri], config=_DUMMY_KEYS) == "OK"
    _assert_one_audio_request(captured_bodies, uri)


# ---------------------------------------------------------------------------
# 6. Pre-send check when LiteLLM bypasses the override
# ---------------------------------------------------------------------------

@pytest.fixture
def bypassed_handler(monkeypatch):
    calls = []
    original = LiteLLMResponsesTransformationHandler._convert_content_to_responses_format

    def bypass(self, content, role, *args, **kwargs):
        calls.append(role)
        return original(self, content, role, *args, **kwargs)

    monkeypatch.setattr(_ResponsesHandler, "_convert_content_to_responses_format", bypass)
    return calls


def test_pre_send_check_refuses_audio_turned_into_text(bypassed_handler, monkeypatch):
    sender = MagicMock()
    monkeypatch.setattr(openai_responses.litellm, "responses", sender)
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}, chat_audio()]}]

    assert_raises_code("INVALID_INPUT", complete_openai_responses,
                       model="openai/responses/gpt-6.3-astra", messages=messages, api_key="sk-x")
    assert bypassed_handler  # the bypassed conversion actually ran
    sender.assert_not_called()


def test_pre_send_error_reaches_caller_unwrapped_and_unretried(bypassed_handler, captured_bodies):
    err = assert_raises_code("INVALID_INPUT", ask_ai, AUDIO_MODEL, "hi", audio=[WAV_URI], config=_DUMMY_KEYS)
    assert "Nothing was sent" in err.message
    assert captured_bodies == []
    # The conversion and the one rebuild with the audio capability passed for the call. The call is not retried.
    assert bypassed_handler.count("user") == 2


def test_pre_send_check_catches_wrong_clip_with_same_count(monkeypatch, captured_bodies):
    def substitute(self, content, role, *args, **kwargs):
        return [{"type": "input_audio", "audio_url": "data:audio/wav;base64,QUJD"}]

    monkeypatch.setattr(_ResponsesHandler, "_convert_content_to_responses_format", substitute)
    assert_raises_code("INVALID_INPUT", ask_ai, AUDIO_MODEL, "hi", audio=[WAV_URI], config=_DUMMY_KEYS)
    assert captured_bodies == []


# ---------------------------------------------------------------------------
# 7. Registry pin
# ---------------------------------------------------------------------------

def test_only_gpt_6_3_astra_takes_audio_among_openai_models():
    # MODEL_CONFIG also keys every model by its full name ("openai/gpt-6.3-astra").
    capable = {alias for alias, m in MODEL_CONFIG.items()
               if m.provider == "openai" and m.supports_audio_input}
    assert capable - {"openai/gpt-6.3-astra"} == {"gpt-6.3-astra"}
    assert {MODEL_CONFIG[alias].name for alias in capable} == {"openai/gpt-6.3-astra"}
