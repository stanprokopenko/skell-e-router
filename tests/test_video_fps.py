"""``fps`` on a ``file`` part: how many pictures a second Gemini looks at."""
import base64

import pytest
from google.genai import types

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
