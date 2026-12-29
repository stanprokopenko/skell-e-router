"""``fps`` on a ``file`` part: how many pictures a second Gemini looks at."""
import base64

import pytest
from google.genai import types

from skell_e_router import utils
from skell_e_router.gemini_direct import _convert_messages_to_contents
from skell_e_router.utils import RouterError

URI = "https://generativelanguage.googleapis.com/v1beta/files/abc123"
FILM = "data:video/mp4;base64," + base64.b64encode(b"film").decode()
INLINE = types.Part.from_bytes(data=b"film", mime_type="video/mp4")
UPLOADED = types.Part.from_uri(file_uri=URI, mime_type="video/mp4")


def _part(file: dict):
    _, contents = _convert_messages_to_contents([{"role": "user", "content": [{"type": "file", "file": file}]}])
    return contents[0].parts[0]


@pytest.mark.parametrize("file,plain", [
    ({"file_data": FILM, "format": "video/mp4"}, INLINE),
    ({"file_id": URI, "format": "video/mp4"}, UPLOADED),
], ids=["inline", "uploaded"])
def test_fps_reaches_gemini_and_nothing_else_changes(file, plain):
    assert _part(file) == plain                    # not asked: the request of before
    assert _part({**file, "fps": None}) == plain
    asked = _part({**file, "fps": 5})
    assert asked.video_metadata == types.VideoMetadata(fps=5)
    asked.video_metadata = None
    assert asked == plain


def test_other_media_get_no_video_metadata():
    _, contents = _convert_messages_to_contents([{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,cG5n"}},
        {"type": "image_url", "image_url": {"url": FILM}},
        {"type": "input_audio", "input_audio": {"data": "c291bmQ=", "format": "wav"}},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,cGRm"}},
    ]}])
    assert contents[0].parts == [
        types.Part.from_text(text="look"),
        types.Part.from_bytes(data=b"png", mime_type="image/png"),
        INLINE,
        types.Part.from_bytes(data=b"sound", mime_type="audio/wav"),
        types.Part.from_bytes(data=b"pdf", mime_type="application/pdf"),
    ]


@pytest.mark.parametrize("fps", [0, -1, 24.5, "5", True])
def test_a_rate_gemini_does_not_take_is_refused_before_sending(fps):
    with pytest.raises(RouterError) as refused:
        _part({"file_data": FILM, "fps": fps})
    assert refused.value.code == "INVALID_INPUT"


def test_fps_on_something_else_than_a_video_is_refused():
    with pytest.raises(RouterError) as refused:
        _part({"file_data": "data:application/pdf;base64,cGRm", "fps": 5})
    assert refused.value.code == "INVALID_INPUT"


KEYS = {"gemini_api_key": "k", "openai_api_key": "k", "anthropic_api_key": "k", "xai_api_key": "k"}
LOOK = [{"role": "user", "content": [
    {"type": "text", "text": "look"}, {"type": "file", "file": {"file_data": FILM, "fps": 5}}]}]


def _nothing_goes_out(monkeypatch):
    def sent(*_args, **_kwargs):
        raise AssertionError("a request went out")
    for name in ("_perform_completion", "_ask_ai_direct_gemini", "_ask_ai_direct_anthropic"):
        monkeypatch.setattr(utils, name, sent)


@pytest.mark.parametrize("alias,options", [
    ("gemini-4-neon", {"direct_sdk": False}), ("gpt-6.3-astra", {}), ("claude-opus-5-6", {}), ("grok-4.7", {}),
], ids=["Gemini over LiteLLM", "OpenAI", "Anthropic", "xAI"])
@pytest.mark.parametrize("where", ["messages", "inside a tool result", "extra_body messages", "extra_body input"])
def test_a_route_that_ignores_fps_refuses_it_before_sending(monkeypatch, alias, options, where):
    _nothing_goes_out(monkeypatch)
    messages, options = [{"role": "user", "content": "look"}], dict(options)
    if where == "messages":
        messages = LOOK
    elif where == "inside a tool result":
        messages = [{"role": "user", "content": [{"type": "tool_result", "content": LOOK[0]["content"]}]}]
    else:
        options["extra_body"] = {where.split()[1]: LOOK}
    with pytest.raises(RouterError) as refused:
        utils.ask_ai(alias, messages, config=KEYS, **options)
    assert refused.value.code == "UNSUPPORTED_MODALITY" and "fps" in refused.value.message


def test_direct_gemini_refuses_fps_where_it_would_not_read_it(monkeypatch):
    _nothing_goes_out(monkeypatch)
    with pytest.raises(RouterError) as refused:
        utils.ask_ai("gemini-4-neon", "look", config=KEYS, extra_body={"messages": LOOK})
    assert refused.value.code == "UNSUPPORTED_MODALITY" and "extra_body" in refused.value.message
    with pytest.raises(AssertionError, match="a request went out"):
        utils.ask_ai("gemini-4-neon", LOOK, config=KEYS, extra_body={"labels": {"job": "x"}})


def test_a_video_without_fps_still_goes_over_litellm(monkeypatch):
    seen = {}
    monkeypatch.setattr(utils, "_perform_completion",
                        lambda **sent: seen.update(sent) or (_ for _ in ()).throw(RouterError("STOP", "sent")))
    content = [{"type": "file", "file": {"file_data": FILM, "format": "video/mp4"}}]
    with pytest.raises(RouterError, match="sent"):
        utils.ask_ai("gemini-4-neon", [{"role": "user", "content": content}],
                     config={"gemini_api_key": "k"}, direct_sdk=False)
    assert seen["messages"][-1]["content"] == content
