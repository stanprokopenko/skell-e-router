"""Tests for utils.py — message construction, retry logic, model params, ask_ai."""

import os
import tempfile
import pytest
from unittest.mock import patch, MagicMock

from skell_e_router.model_config import AIModel, MODEL_CONFIG
from skell_e_router.response import AIResponse, GeminiFileRef
from skell_e_router.utils import (
    _construct_messages,
    _encode_image,
    _encode_audio,
    _encode_video,
    _resolve_api_key,
    _redact_keys,
    _extract_status_and_headers,
    _parse_retry_after_seconds,
    _is_quota_related,
    _is_retryable_exception,
    _retry_after_wait,
    _handle_model_specific_params,
    _build_ai_response,
    _compute_response_cost,
    resolve_model_alias,
    check_environment_variables,
    _check_provider_key,
    upload_file,
    ask_ai,
    RouterError,
    PROVIDER_ENV_KEY,
)

from tests.helpers import (
    make_model,
    make_litellm_response,
    FAKE_OPENAI_KEY,
    FAKE_GEMINI_KEY,
    FULL_CONFIG,
)


# ---------------------------------------------------------------------------
# _construct_messages
# ---------------------------------------------------------------------------

class TestConstructMessages:

    def test_string_input_no_system(self):
        msgs = _construct_messages("hello")
        assert msgs == [{"role": "user", "content": "hello"}]

    def test_string_input_with_system(self):
        msgs = _construct_messages("hello", system_message="You are helpful.")
        assert len(msgs) == 2
        assert msgs[0] == {"role": "system", "content": "You are helpful."}
        assert msgs[1] == {"role": "user", "content": "hello"}

    def test_list_input(self):
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
        ]
        msgs = _construct_messages(history)
        assert msgs == history

    def test_list_input_with_system(self):
        history = [{"role": "user", "content": "hi"}]
        msgs = _construct_messages(history, system_message="sys")
        assert msgs[0] == {"role": "system", "content": "sys"}
        assert msgs[1] == {"role": "user", "content": "hi"}

    def test_invalid_list_raises(self):
        with pytest.raises(RouterError) as exc_info:
            _construct_messages([{"bad": "format"}])
        assert exc_info.value.code == "INVALID_INPUT"

    def test_invalid_type_raises(self):
        with pytest.raises(RouterError) as exc_info:
            _construct_messages(12345)
        assert exc_info.value.code == "INVALID_INPUT"

    def test_empty_list_accepted(self):
        """An empty list is valid (no messages to validate)."""
        msgs = _construct_messages([])
        assert msgs == []

    def test_mixed_invalid_list(self):
        """If any item in the list is malformed, it should raise."""
        with pytest.raises(RouterError):
            _construct_messages([
                {"role": "user", "content": "ok"},
                {"only_role": "user"},
            ])

    def test_string_input_with_images(self):
        msgs = _construct_messages("describe this", images=["https://example.com/img.jpg"])
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        content = msgs[0]["content"]
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "describe this"}
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"] == "https://example.com/img.jpg"

    def test_string_input_with_multiple_images(self):
        imgs = ["https://example.com/a.jpg", "data:image/png;base64,abc123"]
        msgs = _construct_messages("compare these", images=imgs)
        content = msgs[0]["content"]
        assert len(content) == 3  # 1 text + 2 images
        assert content[1]["image_url"]["url"] == "https://example.com/a.jpg"
        assert content[2]["image_url"]["url"] == "data:image/png;base64,abc123"

    def test_string_input_with_images_and_system(self):
        msgs = _construct_messages("describe", system_message="Be detailed", images=["https://img.jpg"])
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert isinstance(msgs[1]["content"], list)

    def test_images_with_list_input_raises(self):
        with pytest.raises(RouterError) as exc_info:
            _construct_messages(
                [{"role": "user", "content": "hi"}],
                images=["https://example.com/img.jpg"]
            )
        assert exc_info.value.code == "INVALID_INPUT"

    def test_images_none_no_effect(self):
        """Passing images=None should behave identically to not passing it."""
        msgs = _construct_messages("hello", images=None)
        assert msgs == [{"role": "user", "content": "hello"}]

    def test_images_empty_list_no_effect(self):
        """An empty images list should not create multimodal content."""
        msgs = _construct_messages("hello", images=[])
        assert msgs == [{"role": "user", "content": "hello"}]

    # --- audio parameter ---

    def test_string_input_with_audio(self):
        data_uri = "data:audio/mpeg;base64,SUQzAA=="
        msgs = _construct_messages("transcribe this", audio=[data_uri])
        assert len(msgs) == 1
        content = msgs[0]["content"]
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "transcribe this"}
        assert content[1]["type"] == "input_audio"
        assert content[1]["input_audio"]["format"] == "mp3"
        assert content[1]["input_audio"]["data"] == "SUQzAA=="

    def test_string_input_with_multiple_audio(self):
        auds = [
            "data:audio/mpeg;base64,AAAA",
            "data:audio/wav;base64,BBBB",
        ]
        msgs = _construct_messages("compare these", audio=auds)
        content = msgs[0]["content"]
        assert len(content) == 3  # 1 text + 2 audio
        assert content[1]["input_audio"]["format"] == "mp3"
        assert content[2]["input_audio"]["format"] == "wav"

    def test_audio_and_images_combined(self):
        msgs = _construct_messages(
            "describe both",
            images=["https://example.com/a.jpg"],
            audio=["data:audio/mpeg;base64,AAAA"],
        )
        content = msgs[0]["content"]
        assert len(content) == 3  # text + image + audio
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "image_url"
        assert content[2]["type"] == "input_audio"

    def test_audio_with_files_combined(self):
        ref = GeminiFileRef(uri="uri", mime_type="video/mp4")
        msgs = _construct_messages(
            "summarize",
            audio=["data:audio/wav;base64,AAAA"],
            files=[ref],
        )
        content = msgs[0]["content"]
        assert len(content) == 3  # text + audio + file
        assert content[1]["type"] == "input_audio"
        assert content[2]["type"] == "file"

    def test_audio_with_system_message(self):
        msgs = _construct_messages(
            "transcribe",
            system_message="Be precise",
            audio=["data:audio/mpeg;base64,AAAA"],
        )
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert isinstance(msgs[1]["content"], list)
        assert msgs[1]["content"][1]["type"] == "input_audio"

    def test_audio_with_list_input_raises(self):
        with pytest.raises(RouterError) as exc_info:
            _construct_messages(
                [{"role": "user", "content": "hi"}],
                audio=["data:audio/mpeg;base64,AAAA"],
            )
        assert exc_info.value.code == "INVALID_INPUT"
        assert "audio" in exc_info.value.message

    def test_audio_none_no_effect(self):
        msgs = _construct_messages("hello", audio=None)
        assert msgs == [{"role": "user", "content": "hello"}]

    def test_audio_empty_list_no_effect(self):
        msgs = _construct_messages("hello", audio=[])
        assert msgs == [{"role": "user", "content": "hello"}]

    # --- files parameter ---

    def test_files_only(self):
        ref = GeminiFileRef(uri="https://files.example/abc", mime_type="video/mp4")
        msgs = _construct_messages("describe this video", files=[ref])
        assert len(msgs) == 1
        content = msgs[0]["content"]
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "describe this video"}
        assert content[1] == {"type": "file", "file": {"file_id": "https://files.example/abc", "format": "video/mp4"}}

    def test_files_and_images(self):
        ref = GeminiFileRef(uri="https://files.example/abc", mime_type="video/mp4")
        msgs = _construct_messages("compare", images=["https://img.jpg"], files=[ref])
        content = msgs[0]["content"]
        assert len(content) == 3  # text + image + file
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "image_url"
        assert content[2]["type"] == "file"

    def test_files_with_system_message(self):
        ref = GeminiFileRef(uri="uri", mime_type="audio/mpeg")
        msgs = _construct_messages("transcribe", system_message="Be precise", files=[ref])
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        content = msgs[1]["content"]
        assert isinstance(content, list)
        assert content[1]["type"] == "file"

    def test_files_with_list_input_raises(self):
        ref = GeminiFileRef(uri="uri", mime_type="video/mp4")
        with pytest.raises(RouterError) as exc_info:
            _construct_messages(
                [{"role": "user", "content": "hi"}],
                files=[ref],
            )
        assert exc_info.value.code == "INVALID_INPUT"

    def test_files_none_no_effect(self):
        msgs = _construct_messages("hello", files=None)
        assert msgs == [{"role": "user", "content": "hello"}]

    def test_files_empty_list_no_effect(self):
        msgs = _construct_messages("hello", files=[])
        assert msgs == [{"role": "user", "content": "hello"}]

    def test_files_item_not_a_ref_raises(self):
        with pytest.raises(RouterError) as exc_info:
            _construct_messages("describe", files=["https://files.example/abc"])
        assert exc_info.value.code == "INVALID_INPUT"

    # --- video parameter ---

    def test_video_parts_order_text_images_audio_video_files(self):
        ref = GeminiFileRef(uri="https://files.example/doc", mime_type="application/pdf")
        msgs = _construct_messages(
            "all of it",
            images=["https://example.com/a.jpg"],
            audio=["data:audio/mpeg;base64,AAAA"],
            video=["data:video/mp4;base64,AAAA"],
            files=[ref],
        )
        content = msgs[0]["content"]
        assert [p["type"] for p in content] == ["text", "image_url", "input_audio", "file", "file"]
        assert content[3]["file"]["file_data"] == "data:video/mp4;base64,AAAA"
        assert content[4]["file"]["file_id"] == "https://files.example/doc"

    def test_video_only(self):
        msgs = _construct_messages("describe", video=["data:video/webm;base64,AAAA"])
        assert msgs == [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "file", "file": {"file_data": "data:video/webm;base64,AAAA", "format": "video/webm"}},
        ]}]

    def test_video_with_list_input_raises(self):
        with pytest.raises(RouterError) as exc_info:
            _construct_messages(
                [{"role": "user", "content": "hi"}],
                video=["data:video/mp4;base64,AAAA"],
            )
        assert exc_info.value.code == "INVALID_INPUT"
        assert "video" in exc_info.value.message


# ---------------------------------------------------------------------------
# _encode_image
# ---------------------------------------------------------------------------

class TestEncodeImage:

    def test_url_http(self):
        result = _encode_image("https://example.com/photo.jpg")
        assert result == {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}}

    def test_url_http_plain(self):
        result = _encode_image("http://example.com/photo.jpg")
        assert result == {"type": "image_url", "image_url": {"url": "http://example.com/photo.jpg"}}

    def test_data_uri(self):
        data_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg"
        result = _encode_image(data_uri)
        assert result == {"type": "image_url", "image_url": {"url": data_uri}}

    def test_file_path(self):
        # Create a temporary image file
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(b"\x89PNG\r\n\x1a\n")  # PNG magic bytes
            tmp_path = f.name
        try:
            result = _encode_image(tmp_path)
            assert result["type"] == "image_url"
            assert result["image_url"]["url"].startswith("data:image/png;base64,")
        finally:
            os.unlink(tmp_path)

    def test_file_path_jpeg(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(b"\xff\xd8\xff\xe0")  # JPEG magic bytes
            tmp_path = f.name
        try:
            result = _encode_image(tmp_path)
            assert result["image_url"]["url"].startswith("data:image/jpeg;base64,")
        finally:
            os.unlink(tmp_path)

    def test_file_not_found_raises(self):
        with pytest.raises(RouterError) as exc_info:
            _encode_image("/nonexistent/path/image.png")
        assert exc_info.value.code == "INVALID_INPUT"
        assert "not found" in exc_info.value.message


# ---------------------------------------------------------------------------
# _encode_audio
# ---------------------------------------------------------------------------

class TestEncodeAudio:

    def test_data_uri_mp3(self):
        result = _encode_audio("data:audio/mpeg;base64,SUQzAA==")
        assert result == {
            "type": "input_audio",
            "input_audio": {"data": "SUQzAA==", "format": "mp3"},
        }

    def test_data_uri_wav(self):
        result = _encode_audio("data:audio/wav;base64,UklGRg==")
        assert result["input_audio"]["format"] == "wav"
        assert result["input_audio"]["data"] == "UklGRg=="

    def test_data_uri_flac(self):
        result = _encode_audio("data:audio/flac;base64,ZkxhQw==")
        assert result["input_audio"]["format"] == "flac"

    def test_data_uri_ogg(self):
        result = _encode_audio("data:audio/ogg;base64,T2dnUw==")
        assert result["input_audio"]["format"] == "ogg"

    def test_data_uri_mp4(self):
        result = _encode_audio("data:audio/mp4;base64,AAAA")
        assert result["input_audio"]["format"] == "mp4"

    def test_data_uri_webm(self):
        result = _encode_audio("data:audio/webm;base64,GkXfo0==")
        assert result["input_audio"]["format"] == "webm"

    def test_tolerant_audio_mp3_mime(self):
        # Some servers serve mp3 as audio/mp3 instead of audio/mpeg
        result = _encode_audio("data:audio/mp3;base64,SUQzAA==")
        assert result["input_audio"]["format"] == "mp3"

    def test_tolerant_audio_x_wav_mime(self):
        result = _encode_audio("data:audio/x-wav;base64,UklGRg==")
        assert result["input_audio"]["format"] == "wav"

    def test_url_http_rejected(self):
        with pytest.raises(RouterError) as exc_info:
            _encode_audio("http://example.com/clip.mp3")
        assert exc_info.value.code == "INVALID_INPUT"
        assert "Files API" in exc_info.value.message

    def test_url_https_rejected(self):
        with pytest.raises(RouterError) as exc_info:
            _encode_audio("https://example.com/clip.mp3")
        assert exc_info.value.code == "INVALID_INPUT"

    def test_unsupported_data_uri_mime(self):
        with pytest.raises(RouterError) as exc_info:
            _encode_audio("data:audio/aac;base64,AAAA")
        assert exc_info.value.code == "INVALID_INPUT"
        assert "Unsupported audio MIME" in exc_info.value.message

    def test_malformed_data_uri(self):
        # No comma — split fails
        with pytest.raises(RouterError) as exc_info:
            _encode_audio("data:audio/mpeg;base64NO_COMMA")
        assert exc_info.value.code == "INVALID_INPUT"

    def test_file_not_found_raises(self):
        with pytest.raises(RouterError) as exc_info:
            _encode_audio("/nonexistent/path/clip.mp3")
        assert exc_info.value.code == "INVALID_INPUT"
        assert "not found" in exc_info.value.message

    def test_file_path_mp3(self):
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(b"ID3\x04\x00\x00\x00\x00\x00\x00")  # ID3 tag bytes
            tmp_path = f.name
        try:
            result = _encode_audio(tmp_path)
            assert result["type"] == "input_audio"
            assert result["input_audio"]["format"] == "mp3"
            # Base64 of the bytes we wrote
            import base64
            expected = base64.b64encode(b"ID3\x04\x00\x00\x00\x00\x00\x00").decode("utf-8")
            assert result["input_audio"]["data"] == expected
        finally:
            os.unlink(tmp_path)

    def test_file_path_wav(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"RIFF\x00\x00\x00\x00WAVE")
            tmp_path = f.name
        try:
            result = _encode_audio(tmp_path)
            assert result["input_audio"]["format"] == "wav"
        finally:
            os.unlink(tmp_path)

    def test_file_path_unknown_extension_raises(self):
        # mimetypes.guess_type returns None for unknown extensions —
        # _encode_audio must raise INVALID_INPUT, NOT silently fall back.
        with tempfile.NamedTemporaryFile(suffix=".weirdext", delete=False) as f:
            f.write(b"\x00\x00")
            tmp_path = f.name
        try:
            with pytest.raises(RouterError) as exc_info:
                _encode_audio(tmp_path)
            assert exc_info.value.code == "INVALID_INPUT"
            # Either "Cannot determine" (guess_type returned None) or
            # "Unsupported audio MIME" (guess_type returned a non-audio MIME).
            assert (
                "Cannot determine" in exc_info.value.message
                or "Unsupported audio MIME" in exc_info.value.message
            )
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# _encode_video
# ---------------------------------------------------------------------------

class TestEncodeVideo:

    @pytest.mark.parametrize("name, mime", [
        ("a.mp4", "video/mp4"), ("a.MOV", "video/quicktime"), ("a.webm", "video/webm"),
        ("a.avi", "video/avi"), ("a.mpg", "video/mpeg"), ("a.3gp", "video/3gpp"),
    ])
    def test_path_mime_comes_from_the_router_table(self, tmp_path, name, mime):
        path = tmp_path / name
        path.write_bytes(b"x")
        assert _encode_video(str(path))["file"]["format"] == mime

    def test_data_uri_size_ignores_base64_padding(self, monkeypatch):
        monkeypatch.setattr("skell_e_router.utils.MAX_INLINE_VIDEO_BYTES", 4)
        payload = "YWJjZA=="  # base64 of the 4 bytes b"abcd"
        assert _encode_video(f"data:video/mp4;base64,{payload}")["file"]["format"] == "video/mp4"

    def test_error_message_does_not_echo_a_huge_source(self):
        with pytest.raises(RouterError) as exc_info:
            _encode_video("A" * 100_000)
        assert len(exc_info.value.message) < 400

    def _invalid(self, source):
        with pytest.raises(RouterError) as exc_info:
            _encode_video(source)
        assert exc_info.value.code == "INVALID_INPUT"
        return exc_info.value

    def test_gemini_file_ref(self):
        ref = GeminiFileRef(uri="https://files.example/abc", mime_type="video/mp4")
        assert _encode_video(ref) == {
            "type": "file", "file": {"file_id": "https://files.example/abc", "format": "video/mp4"},
        }

    def test_local_mp4_path(self, tmp_path):
        import base64
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        result = _encode_video(str(path))
        expected = "data:video/mp4;base64," + base64.b64encode(b"\x00\x00\x00\x18ftypmp42").decode()
        assert result == {"type": "file", "file": {"file_data": expected, "format": "video/mp4"}}

    def test_data_uri_passed_through(self):
        uri = "data:video/quicktime;base64,AAAA"
        assert _encode_video(uri) == {
            "type": "file", "file": {"file_data": uri, "format": "video/quicktime"},
        }

    @pytest.mark.parametrize("url", ["http://example.com/v.mp4", "https://example.com/v.mp4"])
    def test_url_rejected(self, url):
        self._invalid(url)

    def test_missing_file_rejected(self, tmp_path):
        err = self._invalid(str(tmp_path / "missing.mp4"))
        assert "not found" in err.message

    def test_unknown_extension_rejected(self, tmp_path):
        path = tmp_path / "clip.weirdext"
        path.write_bytes(b"\x00")
        self._invalid(str(path))

    def test_non_video_path_rejected(self, tmp_path):
        path = tmp_path / "pic.png"
        path.write_bytes(b"\x89PNG")
        self._invalid(str(path))

    def test_non_video_data_uri_rejected(self):
        self._invalid("data:image/png;base64,AAAA")

    @pytest.mark.parametrize("uri", [
        "data:video/mp4;base64AAAA",   # no comma
        "data:video/mp4,AAAA",         # no ;base64
        "data:video/mp4;base64,",      # empty payload
    ])
    def test_malformed_data_uri_rejected(self, uri):
        self._invalid(uri)

    @pytest.mark.parametrize("item", [123, None, b"bytes", {"uri": "x"}])
    def test_non_str_non_ref_rejected(self, item):
        self._invalid(item)

    def test_path_over_inline_limit_rejected(self, tmp_path, monkeypatch):
        monkeypatch.setattr("skell_e_router.utils.MAX_INLINE_VIDEO_BYTES", 10)
        path = tmp_path / "big.mp4"
        path.write_bytes(b"\x00" * 11)
        err = self._invalid(str(path))
        assert err.details == {"size_bytes": 11, "max_inline_bytes": 10}

    def test_path_at_inline_limit_accepted(self, tmp_path, monkeypatch):
        monkeypatch.setattr("skell_e_router.utils.MAX_INLINE_VIDEO_BYTES", 10)
        path = tmp_path / "ok.mp4"
        path.write_bytes(b"\x00" * 10)
        assert _encode_video(str(path))["file"]["format"] == "video/mp4"

    def test_data_uri_over_inline_limit_rejected(self, monkeypatch):
        import base64
        monkeypatch.setattr("skell_e_router.utils.MAX_INLINE_VIDEO_BYTES", 10)
        uri = "data:video/mp4;base64," + base64.b64encode(b"\x00" * 12).decode()
        err = self._invalid(uri)
        assert err.details["size_bytes"] > 10
        assert err.details["max_inline_bytes"] == 10


# ---------------------------------------------------------------------------
# _extract_status_and_headers
# ---------------------------------------------------------------------------

class TestExtractStatusAndHeaders:

    def test_status_from_status_code_attr(self):
        exc = Exception("err")
        exc.status_code = 429
        exc.headers = {"Retry-After": "5"}
        status, headers = _extract_status_and_headers(exc)
        assert status == 429
        assert headers["Retry-After"] == "5"

    def test_status_from_response_attr(self):
        exc = Exception("err")
        resp = MagicMock()
        resp.status_code = 503
        resp.headers = {"Retry-After": "10"}
        exc.response = resp
        status, headers = _extract_status_and_headers(exc)
        assert status == 503

    def test_no_status_info(self):
        exc = Exception("plain error")
        status, headers = _extract_status_and_headers(exc)
        assert status is None
        assert headers == {}


# ---------------------------------------------------------------------------
# _parse_retry_after_seconds
# ---------------------------------------------------------------------------

class TestParseRetryAfterSeconds:

    def test_valid_retry_after(self):
        assert _parse_retry_after_seconds({"Retry-After": "30"}) == 30.0

    def test_case_insensitive_header(self):
        assert _parse_retry_after_seconds({"retry-after": "5"}) == 5.0

    def test_float_value(self):
        assert _parse_retry_after_seconds({"Retry-After": "2.5"}) == 2.5

    def test_missing_header(self):
        assert _parse_retry_after_seconds({}) is None

    def test_non_numeric_value(self):
        assert _parse_retry_after_seconds({"Retry-After": "Thu, 01 Dec 2025"}) is None

    def test_negative_value(self):
        assert _parse_retry_after_seconds({"Retry-After": "-1"}) is None

    def test_none_input(self):
        assert _parse_retry_after_seconds(None) is None

    def test_zero_value(self):
        assert _parse_retry_after_seconds({"Retry-After": "0"}) == 0.0


# ---------------------------------------------------------------------------
# _is_quota_related
# ---------------------------------------------------------------------------

class TestIsQuotaRelated:

    def test_quota_code_attribute(self):
        exc = Exception("err")
        exc.code = "insufficient_quota"
        assert _is_quota_related(exc) is True

    def test_quota_in_error_dict(self):
        exc = Exception("err")
        exc.code = None
        exc.error = {"code": "quota_exceeded"}
        assert _is_quota_related(exc) is True

    def test_not_quota(self):
        exc = Exception("err")
        exc.code = "invalid_request"
        assert _is_quota_related(exc) is False

    def test_no_code_no_error(self):
        exc = Exception("plain error")
        assert _is_quota_related(exc) is False

    def test_quota_partial_match(self):
        exc = Exception("err")
        exc.code = "resource_quota_limit"
        assert _is_quota_related(exc) is True


# ---------------------------------------------------------------------------
# _is_retryable_exception
# ---------------------------------------------------------------------------

class TestIsRetryableException:

    def test_timeout_exception(self):
        exc = type("TimeoutError", (Exception,), {})()
        assert _is_retryable_exception(exc) is True

    def test_connection_exception(self):
        exc = type("ConnectionError", (Exception,), {})()
        assert _is_retryable_exception(exc) is True

    def test_500_retryable(self):
        exc = Exception("server error")
        exc.status_code = 500
        exc.headers = {}
        assert _is_retryable_exception(exc) is True

    def test_502_retryable(self):
        exc = Exception("bad gateway")
        exc.status_code = 502
        exc.headers = {}
        assert _is_retryable_exception(exc) is True

    def test_503_retryable(self):
        exc = Exception("unavailable")
        exc.status_code = 503
        exc.headers = {}
        assert _is_retryable_exception(exc) is True

    def test_503_with_huge_retry_after_not_retryable(self):
        exc = Exception("unavailable")
        exc.status_code = 503
        exc.headers = {"Retry-After": "300"}
        assert _is_retryable_exception(exc) is False

    def test_429_retryable(self):
        exc = Exception("rate limited")
        exc.status_code = 429
        exc.headers = {"Retry-After": "5"}
        assert _is_retryable_exception(exc) is True

    def test_429_quota_not_retryable(self):
        exc = Exception("rate limited")
        exc.status_code = 429
        exc.headers = {}
        exc.code = "insufficient_quota"
        assert _is_retryable_exception(exc) is False

    def test_429_with_huge_retry_after_not_retryable(self):
        exc = Exception("rate limited")
        exc.status_code = 429
        exc.headers = {"Retry-After": "200"}
        assert _is_retryable_exception(exc) is False

    def test_400_not_retryable(self):
        exc = Exception("bad request")
        exc.status_code = 400
        exc.headers = {}
        assert _is_retryable_exception(exc) is False

    def test_401_not_retryable(self):
        exc = Exception("unauthorized")
        exc.status_code = 401
        exc.headers = {}
        assert _is_retryable_exception(exc) is False

    def test_plain_exception_not_retryable(self):
        exc = Exception("something went wrong")
        assert _is_retryable_exception(exc) is False


# ---------------------------------------------------------------------------
# _retry_after_wait
# ---------------------------------------------------------------------------

class TestRetryAfterWait:

    def _make_retry_state(self, exc, status_code=None, headers=None):
        state = MagicMock()
        state.attempt_number = 1
        if exc:
            if status_code:
                exc.status_code = status_code
            if headers:
                exc.headers = headers
            outcome = MagicMock()
            outcome.exception.return_value = exc
            state.outcome = outcome
        else:
            state.outcome = None
        return state

    def test_honors_retry_after_on_429(self):
        exc = Exception("rate limited")
        state = self._make_retry_state(exc, 429, {"Retry-After": "10"})
        wait = _retry_after_wait(state)
        assert wait == 10.0

    def test_caps_at_120(self):
        exc = Exception("rate limited")
        state = self._make_retry_state(exc, 429, {"Retry-After": "200"})
        wait = _retry_after_wait(state)
        assert wait == 120.0

    def test_honors_retry_after_on_503(self):
        exc = Exception("unavailable")
        state = self._make_retry_state(exc, 503, {"Retry-After": "15"})
        wait = _retry_after_wait(state)
        assert wait == 15.0

    def test_fallback_for_other_status(self):
        exc = Exception("err")
        state = self._make_retry_state(exc, 500, {})
        wait = _retry_after_wait(state)
        # Fallback returns a float (from random exponential)
        assert isinstance(wait, (int, float))
        assert wait >= 0

    def test_no_exception_uses_fallback(self):
        state = self._make_retry_state(None)
        wait = _retry_after_wait(state)
        assert isinstance(wait, (int, float))
        assert wait >= 0


# ---------------------------------------------------------------------------
# resolve_model_alias
# ---------------------------------------------------------------------------

class TestResolveModelAlias:

    def test_valid_alias(self):
        model = resolve_model_alias("gpt-5.6-sol")
        assert model.name == "openai/gpt-5.6-sol"

    def test_full_name(self):
        model = resolve_model_alias("openai/gpt-5.6-sol")
        assert model.name == "openai/gpt-5.6-sol"

    def test_invalid_alias_raises(self):
        with pytest.raises(RouterError) as exc_info:
            resolve_model_alias("nonexistent-model-xyz")
        assert exc_info.value.code == "INVALID_MODEL"

    def test_empty_string_raises(self):
        with pytest.raises(RouterError):
            resolve_model_alias("")

# ---------------------------------------------------------------------------
# _handle_model_specific_params
# ---------------------------------------------------------------------------

class TestHandleModelSpecificParams:

    # --- budget_tokens to thinking dict (Anthropic path) ---

    def test_budget_tokens_to_thinking_dict(self):
        model = make_model(
            provider="anthropic",
            supported_params={"budget_tokens", "thinking", "temperature", "stream"},
        )
        kwargs = {"budget_tokens": 2048, "temperature": 0.7}
        result = _handle_model_specific_params(model, kwargs)
        assert result["thinking"] == {"type": "enabled", "budget_tokens": 2048}
        # Anthropic: when thinking enabled, temperature must be 1
        assert result["temperature"] == 1

    def test_budget_tokens_zero_disables_thinking(self):
        model = make_model(
            provider="anthropic",
            supported_params={"budget_tokens", "thinking", "stream"},
        )
        kwargs = {"budget_tokens": 0}
        result = _handle_model_specific_params(model, kwargs)
        assert result["thinking"]["type"] == "disabled"

    # --- budget_tokens to reasoning_effort (OpenAI path) ---

    def test_budget_tokens_to_reasoning_effort_low(self):
        model = make_model(
            provider="openai",
            supported_params={"reasoning_effort", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high"},
        )
        kwargs = {"budget_tokens": 512}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "low"

    def test_budget_tokens_to_reasoning_effort_medium(self):
        model = make_model(
            provider="openai",
            supported_params={"reasoning_effort", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high"},
        )
        kwargs = {"budget_tokens": 2048}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "medium"

    def test_budget_tokens_to_reasoning_effort_high(self):
        model = make_model(
            provider="openai",
            supported_params={"reasoning_effort", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high"},
        )
        kwargs = {"budget_tokens": 4096}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "high"

    def test_budget_tokens_zero_to_minimal(self):
        model = make_model(
            provider="openai",
            supported_params={"reasoning_effort", "stream"},
            accepted_reasoning_efforts={"minimal", "low", "medium", "high"},
        )
        kwargs = {"budget_tokens": 0}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "minimal"

    def test_budget_tokens_zero_to_low_without_minimal(self):
        model = make_model(
            provider="openai",
            supported_params={"reasoning_effort", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high"},
        )
        kwargs = {"budget_tokens": 0}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "low"

    def test_budget_tokens_invalid_type_raises(self):
        model = make_model(supported_params={"budget_tokens", "stream"})
        with pytest.raises(RouterError) as exc_info:
            _handle_model_specific_params(model, {"budget_tokens": "not_a_number"})
        assert exc_info.value.code == "INVALID_PARAM"

    # --- reasoning_effort to thinking dict (reverse mapping for Anthropic) ---

    def test_reasoning_effort_to_thinking_for_anthropic(self):
        model = make_model(
            provider="anthropic",
            supported_params={"budget_tokens", "thinking", "temperature", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high"},
        )
        kwargs = {"reasoning_effort": "medium"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["thinking"] == {"type": "enabled", "budget_tokens": 2048}
        assert "reasoning_effort" not in result

    def test_reasoning_effort_invalid_value_raises(self):
        model = make_model(
            provider="anthropic",
            supported_params={"budget_tokens", "thinking", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high"},
        )
        with pytest.raises(RouterError) as exc_info:
            _handle_model_specific_params(model, {"reasoning_effort": "ultra"})
        assert exc_info.value.code == "INVALID_PARAM"

    # --- Gemini safety settings ---

    def test_gemini_safety_settings_added(self):
        model = make_model(
            provider="gemini",
            supported_params={"safety_settings", "temperature", "stream"},
        )
        kwargs = {"temperature": 0.5}
        result = _handle_model_specific_params(model, kwargs)
        assert "safety_settings" in result
        assert len(result["safety_settings"]) == 4

    # --- Anthropic thinking temperature rule ---

    def test_anthropic_thinking_forces_temperature_1(self):
        model = make_model(
            provider="anthropic",
            supported_params={"thinking", "temperature", "stream"},
        )
        kwargs = {"thinking": {"type": "enabled", "budget_tokens": 1024}, "temperature": 0.5}
        result = _handle_model_specific_params(model, kwargs)
        assert result["temperature"] == 1

    def test_anthropic_adaptive_thinking_forces_temperature_1(self):
        model = make_model(
            provider="anthropic",
            supported_params={"thinking", "temperature", "reasoning_effort", "stream"},
        )
        kwargs = {"thinking": {"type": "adaptive"}, "reasoning_effort": "high", "temperature": 0.5}
        result = _handle_model_specific_params(model, kwargs)
        assert result["temperature"] == 1

    def test_anthropic_thinking_top_p_clamped(self):
        model = make_model(
            provider="anthropic",
            supported_params={"thinking", "temperature", "top_p", "stream"},
        )
        kwargs = {"thinking": {"type": "enabled", "budget_tokens": 1024}, "top_p": 0.5}
        result = _handle_model_specific_params(model, kwargs)
        assert result["top_p"] == 1

    def test_anthropic_thinking_top_p_high_kept(self):
        model = make_model(
            provider="anthropic",
            supported_params={"thinking", "temperature", "top_p", "stream"},
        )
        kwargs = {"thinking": {"type": "enabled", "budget_tokens": 1024}, "top_p": 0.99}
        result = _handle_model_specific_params(model, kwargs)
        assert result["top_p"] == 0.99

    # --- Modalities auto-injection for image generation models ---

    def test_auto_injects_modalities_for_image_model(self):
        model = make_model(
            provider="gemini",
            supported_params={"modalities", "safety_settings", "temperature", "stream"},
        )
        kwargs = {"temperature": 0.7}
        result = _handle_model_specific_params(model, kwargs)
        assert result["modalities"] == ["text", "image"]

    def test_user_modalities_not_overridden(self):
        model = make_model(
            provider="gemini",
            supported_params={"modalities", "safety_settings", "temperature", "stream"},
        )
        kwargs = {"temperature": 0.7, "modalities": ["text"]}
        result = _handle_model_specific_params(model, kwargs)
        assert result["modalities"] == ["text"]

    def test_modalities_not_injected_when_not_in_supported_params(self):
        model = make_model(
            provider="gemini",
            supported_params={"safety_settings", "temperature", "stream"},
        )
        kwargs = {"temperature": 0.7}
        result = _handle_model_specific_params(model, kwargs)
        assert "modalities" not in result

    # --- accepted_tool_choices coercion (Meta Model API: "auto" only) ---

    def test_tool_choice_required_coerced_to_auto(self):
        model = make_model(
            provider="meta",
            supported_params={"tools", "tool_choice", "stream"},
            accepted_tool_choices={"auto"},
        )
        kwargs = {"tools": [{"type": "function"}], "tool_choice": "required"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["tool_choice"] == "auto"

    def test_tool_choice_named_dict_coerced_to_auto(self):
        model = make_model(
            provider="meta",
            supported_params={"tools", "tool_choice", "stream"},
            accepted_tool_choices={"auto"},
        )
        kwargs = {
            "tools": [{"type": "function"}],
            "tool_choice": {"type": "function", "function": {"name": "search"}},
        }
        result = _handle_model_specific_params(model, kwargs)
        assert result["tool_choice"] == "auto"

    def test_tool_choice_auto_untouched(self):
        model = make_model(
            provider="meta",
            supported_params={"tools", "tool_choice", "stream"},
            accepted_tool_choices={"auto"},
        )
        kwargs = {"tools": [{"type": "function"}], "tool_choice": "auto"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["tool_choice"] == "auto"

    def test_tool_choice_passthrough_without_accepted_set(self):
        """No accepted_tool_choices declared -> all values pass through unchanged."""
        model = make_model(
            provider="openai",
            supported_params={"tools", "tool_choice", "stream"},
        )
        kwargs = {"tools": [{"type": "function"}], "tool_choice": "required"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["tool_choice"] == "required"

    # --- Opus 4.6 adaptive thinking (reasoning_effort passthrough) ---

    def test_opus46_reasoning_effort_passes_through(self):
        """Opus 4.6-style model: reasoning_effort stays in kwargs, not converted to budget_tokens."""
        model = make_model(
            provider="anthropic",
            supported_params={"reasoning_effort", "budget_tokens", "thinking", "temperature", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high", "max"},
        )
        kwargs = {"reasoning_effort": "high"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "high"
        assert result["thinking"] == {"type": "adaptive"}

    def test_opus46_reasoning_effort_max(self):
        """Opus 4.6 supports the 'max' effort level."""
        model = make_model(
            provider="anthropic",
            supported_params={"reasoning_effort", "budget_tokens", "thinking", "temperature", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high", "max"},
        )
        kwargs = {"reasoning_effort": "max"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "max"
        assert result["thinking"] == {"type": "adaptive"}

    def test_opus46_adaptive_thinking_auto_injected(self):
        """When reasoning_effort is used without explicit thinking dict, adaptive thinking is injected."""
        model = make_model(
            provider="anthropic",
            supported_params={"reasoning_effort", "budget_tokens", "thinking", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high", "max"},
        )
        kwargs = {"reasoning_effort": "low"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["thinking"] == {"type": "adaptive"}

    def test_opus46_explicit_thinking_not_overridden(self):
        """User-provided thinking dict is preserved, not replaced with adaptive."""
        model = make_model(
            provider="anthropic",
            supported_params={"reasoning_effort", "budget_tokens", "thinking", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high", "max"},
        )
        kwargs = {"reasoning_effort": "low", "thinking": {"type": "enabled", "budget_tokens": 2048}}
        result = _handle_model_specific_params(model, kwargs)
        assert result["thinking"] == {"type": "enabled", "budget_tokens": 2048}
        assert result["reasoning_effort"] == "low"

    def test_opus46_invalid_effort_raises(self):
        """Invalid reasoning_effort value raises even on passthrough path."""
        model = make_model(
            provider="anthropic",
            supported_params={"reasoning_effort", "budget_tokens", "thinking", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high", "max"},
        )
        with pytest.raises(RouterError) as exc_info:
            _handle_model_specific_params(model, {"reasoning_effort": "ultra"})
        assert exc_info.value.code == "INVALID_PARAM"

    def test_opus46_no_thinking_without_reasoning_effort(self):
        """Without reasoning_effort, adaptive thinking is NOT auto-injected."""
        model = make_model(
            provider="anthropic",
            supported_params={"reasoning_effort", "budget_tokens", "thinking", "temperature", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high", "max"},
        )
        kwargs = {"temperature": 0.7}
        result = _handle_model_specific_params(model, kwargs)
        assert "thinking" not in result

    # --- allowed_openai_params injection ---

    def test_groq_allowed_openai_params_injected(self):
        """Groq: allowed_openai_params is injected so LiteLLM forwards reasoning_effort."""
        model = make_model(
            provider="groq",
            supported_params={"reasoning_effort", "temperature", "stream"},
            accepted_reasoning_efforts={"none", "default", "low", "medium", "high"},
        )
        kwargs = {"reasoning_effort": "none"}
        result = _handle_model_specific_params(model, kwargs)
        assert "reasoning_effort" in result["allowed_openai_params"]

    def test_deepinfra_allowed_openai_params_injected(self):
        """DeepInfra: LiteLLM's adapter omits reasoning_effort, so the router must whitelist it
        or drop_params silently strips it (DeepSeek-V4.1-Flash then runs with thinking off)."""
        model = make_model(
            provider="deepinfra",
            supported_params={"reasoning_effort", "temperature", "stream"},
            accepted_reasoning_efforts={"none", "minimal", "low", "medium", "high", "xhigh", "max"},
        )
        kwargs = {"reasoning_effort": "low"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "low"
        assert "reasoning_effort" in result["allowed_openai_params"]

    def test_xai_allowed_openai_params_injected(self):
        """xAI: allowed_openai_params is injected so LiteLLM forwards reasoning_effort
        even for Grok models missing from LiteLLM's registry (e.g. grok-4.6)."""
        model = make_model(
            provider="xai",
            supported_params={"reasoning_effort", "temperature", "stream"},
            accepted_reasoning_efforts={"low", "medium", "high", "xhigh"},
        )
        kwargs = {"reasoning_effort": "low"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "low"
        assert "reasoning_effort" in result["allowed_openai_params"]

    def test_gpt_6_astra_reasoning_effort_is_forwarded(self):
        model = MODEL_CONFIG["gpt-6-astra"]
        result = _handle_model_specific_params(
            model,
            {"reasoning_effort": "max", "temperature": 0.0, "top_p": 0.9},
        )
        assert result["reasoning_effort"] == "max"
        assert "reasoning_effort" in result["allowed_openai_params"]
        assert "temperature" not in result
        assert "top_p" not in result

    def test_model_extra_body_merged_into_request(self):
        """Model-level extra_body defaults (e.g. OpenRouter provider pinning) are
        merged into the request and survive final param filtering."""
        model = make_model(
            provider="openrouter",
            supported_params={"temperature", "stream"},
            extra_body={"provider": {"order": ["z-ai"], "allow_fallbacks": True}},
        )
        result = _handle_model_specific_params(model, {"temperature": 0.5})
        assert result["extra_body"] == {"provider": {"order": ["z-ai"], "allow_fallbacks": True}}
        assert result["temperature"] == 0.5

    def test_caller_extra_body_wins_over_model_default(self):
        model = make_model(
            provider="openrouter",
            supported_params={"stream"},
            extra_body={"provider": {"order": ["z-ai"]}, "other": 1},
        )
        result = _handle_model_specific_params(model, {"extra_body": {"provider": {"order": ["novita"]}}})
        assert result["extra_body"]["provider"] == {"order": ["novita"]}
        assert result["extra_body"]["other"] == 1

    def test_no_extra_body_when_model_has_none(self):
        model = make_model(provider="openrouter", supported_params={"stream"})
        result = _handle_model_specific_params(model, {})
        assert "extra_body" not in result

    def test_openrouter_allowed_openai_params_injected(self):
        """OpenRouter: allowed_openai_params is injected so LiteLLM forwards
        reasoning_effort for aggregator model ids missing from its registry."""
        model = make_model(
            provider="openrouter",
            supported_params={"reasoning_effort", "temperature", "stream"},
            accepted_reasoning_efforts={"low", "high", "max"},
        )
        kwargs = {"reasoning_effort": "low"}
        result = _handle_model_specific_params(model, kwargs)
        assert result["reasoning_effort"] == "low"
        assert "reasoning_effort" in result["allowed_openai_params"]

    # --- Parameter filtering ---

    def test_unsupported_params_filtered(self):
        model = make_model(supported_params={"temperature", "stream"})
        kwargs = {"temperature": 0.5, "top_p": 0.9, "max_tokens": 100}
        result = _handle_model_specific_params(model, kwargs)
        assert "temperature" in result
        assert "stream" not in result  # wasn't in kwargs
        assert "top_p" not in result
        assert "max_tokens" not in result


# ---------------------------------------------------------------------------
# _build_ai_response
# ---------------------------------------------------------------------------

class TestBuildAIResponse:

    def test_builds_complete_response(self):
        mock_resp = make_litellm_response(
            content="test output",
            model="openai/gpt-5.6-sol",
            prompt_tokens=50,
            completion_tokens=100,
            total_tokens=150,
        )
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.return_value = 0.01
            result = _build_ai_response(mock_resp, request_duration_s=1.5, total_duration_s=2.0)

        assert result.content == "test output"
        assert result.model == "openai/gpt-5.6-sol"
        assert result.finish_reason == "stop"
        assert result.prompt_tokens == 50
        assert result.completion_tokens == 100
        assert result.total_tokens == 150
        assert result.cost == 0.01
        assert result.duration_seconds == 1.5
        assert result.total_duration_seconds == 2.0

    def test_handles_cost_exception(self):
        mock_resp = make_litellm_response()
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.side_effect = Exception("unknown model")
            result = _build_ai_response(mock_resp)

        assert result.cost is None

    def test_fallback_pricing_used_when_litellm_cannot_price(self):
        # Meta Model API models are unmapped in LiteLLM's cost table; the
        # router-level AIModel.pricing must kick in instead of cost=None.
        mock_resp = make_litellm_response(
            model="muse-spark-1.1", prompt_tokens=1_000_000,
            completion_tokens=1_000_000, total_tokens=2_000_000,
        )
        ai_model = MODEL_CONFIG["muse-spark-1.1"]
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.side_effect = Exception("This model isn't mapped yet")
            result = _build_ai_response(mock_resp, ai_model=ai_model)

        # 1M * 1.25/1M input + 1M * 4.25/1M output
        assert result.cost == pytest.approx(5.50)

    def test_extracts_grounding_metadata(self):
        mock_resp = make_litellm_response(grounding_metadata={"web": True})
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.return_value = 0.0
            result = _build_ai_response(mock_resp)

        assert result.grounding_metadata == {"web": True}

    def test_extracts_safety_ratings(self):
        ratings = [{"category": "HARM_CATEGORY_HATE", "probability": "LOW"}]
        mock_resp = make_litellm_response(safety_ratings=ratings)
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.return_value = 0.0
            result = _build_ai_response(mock_resp)

        assert result.safety_ratings == ratings

    def test_extracts_images(self):
        img_data = [{"image_url": {"url": "data:image/png;base64,abc"}, "index": 0, "type": "image_url"}]
        mock_resp = make_litellm_response(images=img_data)
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.return_value = 0.0
            result = _build_ai_response(mock_resp)
        assert result.images == img_data

    def test_images_none_when_not_present(self):
        mock_resp = make_litellm_response()
        mock_resp.choices[0].message.images = None
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.return_value = 0.0
            result = _build_ai_response(mock_resp)
        assert result.images is None

    def test_empty_choices(self):
        mock_resp = MagicMock()
        mock_resp.choices = []
        mock_resp.usage = None
        mock_resp.model = "unknown"
        mock_resp.vertex_ai_grounding_metadata = None
        mock_resp.vertex_ai_safety_results = None
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.return_value = 0.0
            result = _build_ai_response(mock_resp)

        assert result.content == ""


# ---------------------------------------------------------------------------
# _compute_response_cost
# ---------------------------------------------------------------------------

class TestComputeResponseCost:
    """LiteLLM cost first; router-level AIModel.pricing as the fallback."""

    def _pricing_model(self):
        model = make_model(provider="meta", name="openai/fake-meta-model")
        model.pricing = {"input": 1.25, "cached_input": 0.15, "output": 4.25}
        return model

    def test_litellm_cost_wins_when_available(self):
        mock_resp = make_litellm_response()
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.return_value = 0.42
            cost = _compute_response_cost(mock_resp, self._pricing_model())
        assert cost == 0.42

    def test_authoritative_router_pricing_wins_over_stale_litellm_cost(self):
        mock_resp = make_litellm_response(
            prompt_tokens=200_000, completion_tokens=1_000_000, total_tokens=1_200_000,
        )
        model = MODEL_CONFIG["gpt-6-astra"]
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.return_value = 30.0
            cost = _compute_response_cost(mock_resp, model)
        assert cost == pytest.approx(52.0)
        mock_litellm.completion_cost.assert_not_called()

    def test_fallback_computes_from_router_pricing(self):
        mock_resp = make_litellm_response(
            prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000,
        )
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.side_effect = Exception("not mapped")
            cost = _compute_response_cost(mock_resp, self._pricing_model())
        assert cost == pytest.approx(1.25 + 4.25)

    @pytest.mark.parametrize("alias,input_rate,cached_rate,output_rate", [
        ("gpt-6.2-sol", 2.0, 0.10, 10.0), ("gpt-6.1-sol", 2.0, 0.10, 10.0), ("gpt-6.1-terra", 1.0, 0.05, 5.0),
        ("gpt-6.3-astra", 8.0, 0.40, 40.0), ("gpt-6.2-astra", 8.0, 0.40, 40.0),
        ("gpt-6-astra", 10.0, 1.00, 50.0), ("gpt-6-sol", 2.0, 0.20, 10.0), ("gpt-6-luna", 0.1, 0.01, 0.5),
    ])
    @pytest.mark.parametrize("prompt_tokens,input_multiplier,output_multiplier", [
        (272_000, 1.0, 1.0), (272_001, 2.0, 1.5),
    ])
    def test_gpt_6_1_long_context_pricing(self, alias, input_rate, cached_rate, output_rate,
                                          prompt_tokens, input_multiplier, output_multiplier):
        response = make_litellm_response(prompt_tokens=prompt_tokens, completion_tokens=1000)
        response.usage.prompt_tokens_details.cached_tokens = 100_000
        response.usage.prompt_tokens_details.cache_creation_tokens = 150_000
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            cost = _compute_response_cost(response, MODEL_CONFIG[alias])
        # OpenAI bills every token once: read from the cache, saved to it at 1.25x, or plain.
        expected = (((prompt_tokens - 250_000) * input_rate + 100_000 * cached_rate
                     + 150_000 * input_rate * 1.25) * input_multiplier
                    + 1000 * output_rate * output_multiplier) / 1_000_000
        assert cost == pytest.approx(expected)
        mock_litellm.completion_cost.assert_not_called()

    def test_fallback_applies_cached_input_discount(self):
        mock_resp = make_litellm_response(
            prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000,
        )
        # OpenAI-compatible usage reports cached tokens as a subset of prompt_tokens
        mock_resp.usage.prompt_tokens_details.cached_tokens = 600_000
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.side_effect = Exception("not mapped")
            cost = _compute_response_cost(mock_resp, self._pricing_model())
        expected = (400_000 * 1.25 + 600_000 * 0.15 + 1_000_000 * 4.25) / 1_000_000
        assert cost == pytest.approx(expected)

    def test_none_when_no_router_pricing(self):
        mock_resp = make_litellm_response()
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.side_effect = Exception("not mapped")
            cost = _compute_response_cost(mock_resp, make_model())
        assert cost is None

    def test_none_when_no_model(self):
        mock_resp = make_litellm_response()
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.side_effect = Exception("not mapped")
            cost = _compute_response_cost(mock_resp, None)
        assert cost is None

    def test_none_when_usage_missing(self):
        mock_resp = make_litellm_response()
        mock_resp.usage = None
        with patch("skell_e_router.utils.litellm") as mock_litellm:
            mock_litellm.completion_cost.side_effect = Exception("not mapped")
            cost = _compute_response_cost(mock_resp, self._pricing_model())
        assert cost is None


# ---------------------------------------------------------------------------
# ask_ai
# ---------------------------------------------------------------------------

class TestAskAi:

    @pytest.mark.parametrize("alias", ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna"])
    @patch("skell_e_router.utils.litellm")
    @patch("skell_e_router.openai_responses.complete_openai_responses")
    def test_gpt_6_uses_responses_api_bridge(self, mock_responses, mock_litellm, alias):
        mock_responses.return_value = make_litellm_response("tool result")
        mock_litellm.drop_params = True
        tools = [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a value",
                "parameters": {"type": "object", "properties": {}},
            },
        }]

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            ask_ai(
                alias,
                "Use the lookup tool",
                reasoning_effort="low",
                tools=tools,
                tool_choice="required",
            )

        call_kwargs = mock_responses.call_args.kwargs
        assert call_kwargs["model"] == f"openai/responses/{alias}"
        assert call_kwargs["reasoning_effort"] == "low"
        assert call_kwargs["tools"] == tools
        assert call_kwargs["tool_choice"] == "required"

    @patch("skell_e_router.utils.litellm")
    def test_returns_string_by_default(self, mock_litellm):
        mock_litellm.completion.return_value = make_litellm_response("output text")
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "Hi")

        assert result == "output text"
        assert isinstance(result, str)

    @patch("skell_e_router.utils.litellm")
    def test_returns_ai_response_when_rich(self, mock_litellm):
        mock_litellm.completion.return_value = make_litellm_response("rich output")
        mock_litellm.completion_cost.return_value = 0.002
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "Hi", rich_response=True)

        assert result.content == "rich output"
        assert result.model == "openai/gpt-5.6-sol"

    @patch("skell_e_router.utils.litellm")
    def test_passes_system_message(self, mock_litellm):
        mock_litellm.completion.return_value = make_litellm_response()
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            ask_ai("gpt-5.6-sol", "Hi", system_message="Be concise")

        call_kwargs = mock_litellm.completion.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "Be concise"

    @patch("skell_e_router.utils.litellm")
    def test_passes_api_key_from_config(self, mock_litellm):
        mock_litellm.completion.return_value = make_litellm_response()
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {}, clear=True):
            ask_ai("gpt-5.6-sol", "Hi", config={"openai_api_key": FAKE_OPENAI_KEY})

        call_kwargs = mock_litellm.completion.call_args
        assert call_kwargs.kwargs.get("api_key") == FAKE_OPENAI_KEY

    def test_invalid_model_raises(self):
        with pytest.raises(RouterError) as exc_info:
            ask_ai("totally-fake-model", "Hi")
        assert exc_info.value.code == "INVALID_MODEL"

    def test_missing_provider_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(RouterError) as exc_info:
                ask_ai("gpt-5.6-sol", "Hi")
            assert exc_info.value.code == "MISSING_ENV"

    @patch("skell_e_router.utils.litellm")
    def test_invalid_verbosity_falls_back(self, mock_litellm):
        """Invalid verbosity should fall back to 'response' without crashing."""
        mock_litellm.completion.return_value = make_litellm_response()
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "Hi", verbosity="invalid_level")

        assert isinstance(result, str)

    @patch("skell_e_router.utils.litellm")
    def test_provider_error_wraps_exception(self, mock_litellm):
        mock_litellm.completion.side_effect = Exception("API failed")
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            with pytest.raises(RouterError) as exc_info:
                ask_ai("gpt-5.6-sol", "Hi")
            assert exc_info.value.code == "PROVIDER_ERROR"
            assert exc_info.value.details["category"] == "provider_error"

    @patch("skell_e_router.utils.litellm")
    def test_error_redacts_api_key(self, mock_litellm):
        mock_litellm.completion.side_effect = Exception(f"Bad key: {FAKE_OPENAI_KEY}")
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(RouterError) as exc_info:
                ask_ai("gpt-5.6-sol", "Hi", config={"openai_api_key": FAKE_OPENAI_KEY})
            assert FAKE_OPENAI_KEY not in exc_info.value.message
            assert exc_info.value.message == "Provider request failed."

    @patch("skell_e_router.utils.litellm")
    def test_list_input_works(self, mock_litellm):
        mock_litellm.completion.return_value = make_litellm_response("reply")
        mock_litellm.drop_params = True

        history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "response"},
            {"role": "user", "content": "follow-up"},
        ]
        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", history)
        assert result == "reply"

    @patch("skell_e_router.utils.litellm")
    def test_images_passed_to_messages(self, mock_litellm):
        mock_litellm.completion.return_value = make_litellm_response("I see a cat")
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "What is in this image?", images=["https://example.com/cat.jpg"])

        call_kwargs = mock_litellm.completion.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
        user_msg = messages[-1]
        assert isinstance(user_msg["content"], list)
        assert user_msg["content"][0]["type"] == "text"
        assert user_msg["content"][1]["type"] == "image_url"

    @patch("skell_e_router.utils.litellm")
    def test_rich_response_includes_images(self, mock_litellm):
        img_data = [{"image_url": {"url": "data:image/png;base64,abc"}, "index": 0, "type": "image_url"}]
        mock_litellm.completion.return_value = make_litellm_response(
            content="Here is your image",
            images=img_data,
        )
        mock_litellm.completion_cost.return_value = 0.001
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "Generate an image", rich_response=True)

        assert result.images == img_data

    @patch("skell_e_router.utils.litellm")
    def test_plain_response_returns_text_only(self, mock_litellm):
        img_data = [{"image_url": {"url": "data:image/png;base64,abc"}, "index": 0, "type": "image_url"}]
        mock_litellm.completion.return_value = make_litellm_response(
            content="Here is your image",
            images=img_data,
        )
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "Generate an image")

        assert isinstance(result, str)
        assert result == "Here is your image"

    @patch("skell_e_router.utils.litellm")
    def test_stream_true_returns_string(self, mock_litellm):
        """When stream=True, ask_ai should collect chunks and return content string."""
        # litellm.completion returns an iterator when stream=True
        mock_litellm.completion.return_value = iter(["chunk1", "chunk2"])
        mock_litellm.stream_chunk_builder.return_value = make_litellm_response("streamed output")
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "Hi", stream=True)

        assert result == "streamed output"
        assert isinstance(result, str)
        mock_litellm.stream_chunk_builder.assert_called_once()

    @patch("skell_e_router.utils.litellm")
    def test_stream_true_rich_response(self, mock_litellm):
        """When stream=True and rich_response=True, should return AIResponse."""
        mock_litellm.completion.return_value = iter(["chunk1", "chunk2"])
        mock_litellm.stream_chunk_builder.return_value = make_litellm_response(
            "streamed rich", model="anthropic/claude-sonnet-4-6",
            prompt_tokens=100, completion_tokens=200, total_tokens=300,
        )
        mock_litellm.completion_cost.return_value = 0.005
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "Hi", stream=True, rich_response=True)

        assert isinstance(result, AIResponse)
        assert result.content == "streamed rich"
        assert result.prompt_tokens == 100
        assert result.completion_tokens == 200

    @patch("skell_e_router.utils.litellm")
    def test_stream_false_does_not_call_chunk_builder(self, mock_litellm):
        """When stream is not set, stream_chunk_builder should not be called."""
        mock_litellm.completion.return_value = make_litellm_response("normal output")
        mock_litellm.drop_params = True

        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gpt-5.6-sol", "Hi")

        assert result == "normal output"
        mock_litellm.stream_chunk_builder.assert_not_called()


# ---------------------------------------------------------------------------
# RouterError
# ---------------------------------------------------------------------------

class TestRouterError:

    def test_has_code_and_message(self):
        err = RouterError(code="TEST_CODE", message="Something broke")
        assert err.code == "TEST_CODE"
        assert err.message == "Something broke"
        assert err.details == {}

    def test_str_includes_code(self):
        err = RouterError(code="ERR", message="msg")
        assert "ERR" in str(err)
        assert "msg" in str(err)

    def test_details_stored(self):
        err = RouterError(code="ERR", message="msg", details={"key": "val"})
        assert err.details == {"key": "val"}

    def test_is_exception(self):
        assert issubclass(RouterError, Exception)


# ---------------------------------------------------------------------------
# upload_file
# ---------------------------------------------------------------------------

class TestUploadFile:

    @pytest.fixture(autouse=True)
    def gemini_files(self):
        """Stand-in for the genai client upload_file polls; files are ACTIVE unless a test says otherwise."""
        with patch("skell_e_router.utils._get_gemini_client") as get_client,                 patch("skell_e_router.utils.time.sleep") as sleep:
            files = get_client.return_value.files
            files.get.return_value = MagicMock(state=MagicMock())
            files.get.return_value.state.name = "ACTIVE"
            files.sleep = sleep
            yield files

    @staticmethod
    def _states(*names):
        out = []
        for name in names:
            f = MagicMock()
            f.state.name = name
            out.append(f)
        return out

    @patch("skell_e_router.utils.litellm")
    def test_waits_until_file_is_active(self, mock_litellm, gemini_files):
        mock_litellm.create_file.return_value = MagicMock(
            id="https://generativelanguage.googleapis.com/v1beta/files/abc123")
        gemini_files.get.side_effect = self._states("PROCESSING", "PROCESSING", "ACTIVE")

        ref = upload_file(b"video-bytes", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY})

        assert ref.uri.endswith("/files/abc123")
        assert gemini_files.get.call_count == 3
        assert gemini_files.get.call_args.kwargs == {"name": "files/abc123"}
        assert gemini_files.sleep.call_count == 2

    @patch("skell_e_router.utils.litellm")
    def test_failed_processing_raises_upload_error(self, mock_litellm, gemini_files):
        mock_litellm.create_file.return_value = MagicMock(
            id="https://generativelanguage.googleapis.com/v1beta/files/abc123")
        gemini_files.get.side_effect = self._states("PROCESSING", "FAILED")

        with pytest.raises(RouterError) as exc_info:
            upload_file(b"video-bytes", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY})
        assert exc_info.value.code == "UPLOAD_ERROR"
        assert exc_info.value.details["state"] == "FAILED"

    @patch("skell_e_router.utils.litellm")
    def test_processing_past_timeout_raises_upload_error(self, mock_litellm, gemini_files):
        mock_litellm.create_file.return_value = MagicMock(
            id="https://generativelanguage.googleapis.com/v1beta/files/abc123")
        gemini_files.get.side_effect = self._states("PROCESSING")

        with pytest.raises(RouterError) as exc_info:
            upload_file(b"video-bytes", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY},
                        ready_timeout=0)
        assert exc_info.value.code == "UPLOAD_ERROR"
        assert exc_info.value.details == {
            "file": "files/abc123",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc123",
            "state": "PROCESSING",
        }

    @patch("skell_e_router.utils.litellm")
    def test_one_failed_status_check_does_not_lose_the_upload(self, mock_litellm, gemini_files):
        mock_litellm.create_file.return_value = MagicMock(
            id="https://generativelanguage.googleapis.com/v1beta/files/abc123")
        gemini_files.get.side_effect = [RuntimeError("503")] + self._states("PROCESSING", "ACTIVE")

        ref = upload_file(b"video-bytes", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY})

        assert ref.uri.endswith("/files/abc123")
        assert gemini_files.get.call_count == 3

    @patch("skell_e_router.utils.litellm")
    def test_bare_files_name_is_polled(self, mock_litellm, gemini_files):
        mock_litellm.create_file.return_value = MagicMock(id="files/abc123")

        upload_file(b"video-bytes", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY})

        assert gemini_files.get.call_args.kwargs == {"name": "files/abc123"}

    @patch("skell_e_router.utils.litellm")
    def test_status_check_failure_raises_upload_error_without_key(self, mock_litellm, gemini_files):
        mock_litellm.create_file.return_value = MagicMock(
            id="https://generativelanguage.googleapis.com/v1beta/files/abc123")
        gemini_files.get.side_effect = RuntimeError(f"denied for key {FAKE_GEMINI_KEY}")

        with pytest.raises(RouterError) as exc_info:
            upload_file(b"video-bytes", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY})
        assert exc_info.value.code == "UPLOAD_ERROR"
        assert FAKE_GEMINI_KEY not in str(exc_info.value)
        assert exc_info.value.details["uri"].endswith("/files/abc123")
        assert gemini_files.get.call_count == 3

    @patch("skell_e_router.utils.litellm")
    def test_wait_until_ready_false_skips_status_check(self, mock_litellm, gemini_files):
        mock_litellm.create_file.return_value = MagicMock(
            id="https://generativelanguage.googleapis.com/v1beta/files/abc123")

        upload_file(b"video-bytes", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY},
                    wait_until_ready=False)

        gemini_files.get.assert_not_called()

    @patch("skell_e_router.utils.litellm")
    def test_returns_gemini_file_ref(self, mock_litellm):
        mock_result = MagicMock()
        mock_result.id = "https://generativelanguage.googleapis.com/v1beta/files/abc123"
        mock_litellm.create_file.return_value = mock_result

        ref = upload_file(
            file=b"video-bytes",
            mime_type="video/mp4",
            display_name="clip.mp4",
            config={"gemini_api_key": FAKE_GEMINI_KEY},
        )

        assert isinstance(ref, GeminiFileRef)
        assert ref.uri == "https://generativelanguage.googleapis.com/v1beta/files/abc123"
        assert ref.mime_type == "video/mp4"
        assert ref.display_name == "clip.mp4"

    @patch("skell_e_router.utils.litellm")
    def test_passes_api_key_from_config(self, mock_litellm):
        mock_result = MagicMock()
        mock_result.id = "uri"
        mock_litellm.create_file.return_value = mock_result

        upload_file(b"data", "audio/mpeg", config={"gemini_api_key": FAKE_GEMINI_KEY})

        call_kwargs = mock_litellm.create_file.call_args
        assert call_kwargs.kwargs["api_key"] == FAKE_GEMINI_KEY

    @patch("skell_e_router.utils.litellm")
    def test_uses_env_key(self, mock_litellm):
        mock_result = MagicMock()
        mock_result.id = "uri"
        mock_litellm.create_file.return_value = mock_result

        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_GEMINI_KEY}):
            upload_file(b"data", "video/mp4")

        call_kwargs = mock_litellm.create_file.call_args
        assert call_kwargs.kwargs["api_key"] == FAKE_GEMINI_KEY

    def test_raises_without_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(RouterError) as exc_info:
                upload_file(b"data", "video/mp4")
            assert exc_info.value.code == "MISSING_ENV"

    @patch("skell_e_router.utils.litellm")
    def test_wraps_exceptions(self, mock_litellm):
        mock_litellm.create_file.side_effect = Exception("upload failed")

        with pytest.raises(RouterError) as exc_info:
            upload_file(b"data", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY})
        assert exc_info.value.code == "UPLOAD_ERROR"
        assert exc_info.value.details["category"] == "provider_error"

    @patch("skell_e_router.utils.litellm")
    def test_redacts_keys_in_errors(self, mock_litellm):
        mock_litellm.create_file.side_effect = Exception(f"Bad key: {FAKE_GEMINI_KEY}")

        with pytest.raises(RouterError) as exc_info:
            upload_file(b"data", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY})
        assert FAKE_GEMINI_KEY not in exc_info.value.message
        assert exc_info.value.message == "Provider request failed."

    @patch("skell_e_router.utils.litellm")
    def test_display_name_none(self, mock_litellm):
        mock_result = MagicMock()
        mock_result.id = "uri"
        mock_litellm.create_file.return_value = mock_result

        ref = upload_file(b"data", "video/mp4", config={"gemini_api_key": FAKE_GEMINI_KEY})
        assert ref.display_name is None

    @patch("skell_e_router.utils.litellm")
    def test_reads_binary_io(self, mock_litellm):
        import io
        mock_result = MagicMock()
        mock_result.id = "uri"
        mock_litellm.create_file.return_value = mock_result

        buf = io.BytesIO(b"file-content")
        upload_file(buf, "audio/wav", config={"gemini_api_key": FAKE_GEMINI_KEY})

        call_kwargs = mock_litellm.create_file.call_args
        file_tuple = call_kwargs.kwargs["file"]
        assert file_tuple[1] == b"file-content"


# ---------------------------------------------------------------------------
# ask_ai with files
# ---------------------------------------------------------------------------

class TestAskAiWithFiles:

    @patch("skell_e_router.utils.litellm")
    def test_files_passed_to_messages(self, mock_litellm):
        mock_litellm.completion.return_value = make_litellm_response("I see a video")
        mock_litellm.drop_params = True

        ref = GeminiFileRef(uri="https://files.example/abc", mime_type="video/mp4")
        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            result = ask_ai("gemini-3.8-flash", "What is in this video?", files=[ref], direct_sdk=False)

        call_kwargs = mock_litellm.completion.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
        user_msg = messages[-1]
        assert isinstance(user_msg["content"], list)
        assert user_msg["content"][0]["type"] == "text"
        assert user_msg["content"][1]["type"] == "file"
        assert user_msg["content"][1]["file"]["file_id"] == "https://files.example/abc"
        assert user_msg["content"][1]["file"]["format"] == "video/mp4"

    @patch("skell_e_router.utils.litellm")
    def test_files_and_images_combined(self, mock_litellm):
        mock_litellm.completion.return_value = make_litellm_response("combined")
        mock_litellm.drop_params = True

        ref = GeminiFileRef(uri="https://files.example/vid", mime_type="video/mp4")
        with patch.dict(os.environ, {v: "x" for v in PROVIDER_ENV_KEY.values()}):
            ask_ai(
                "gemini-3.8-flash",
                "Compare",
                direct_sdk=False,
                images=["https://img.example/photo.jpg"],
                files=[ref],
            )

        call_kwargs = mock_litellm.completion.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
        content = messages[-1]["content"]
        types = [part["type"] for part in content]
        assert types == ["text", "image_url", "file"]


class TestAskAiVideoAndFilesEndToEnd:
    """Regression: a Gemini Files API ref / video must reach the model.

    The direct Gemini converter used to drop `file` parts, so the model got the
    text prompt alone. These tests run ask_ai end to end with only the genai
    client (or litellm) mocked.
    """

    FILE_URI = "https://generativelanguage.googleapis.com/v1beta/files/abc123"

    def _direct_gemini_contents(self, **ask_kwargs):
        from tests.helpers import make_gemini_response
        import skell_e_router.gemini_direct as gd
        pytest.importorskip("google.genai.types")

        mock_genai = MagicMock()
        generate = mock_genai.Client.return_value.models.generate_content
        generate.return_value = make_gemini_response()
        gd._client_cache.clear()
        try:
            with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
                 patch("skell_e_router.gemini_direct.genai", mock_genai):
                ask_ai("gemini-4-neon", "describe",
                       config={"gemini_api_key": FAKE_GEMINI_KEY}, **ask_kwargs)
        finally:
            gd._client_cache.clear()
        generate.assert_called_once()
        contents = generate.call_args.kwargs["contents"]
        assert len(contents) == 1
        assert contents[0].role == "user"
        return contents[0].parts

    def test_files_ref_reaches_direct_gemini_sdk(self):
        assert MODEL_CONFIG["gemini-4-neon"].use_direct_sdk
        ref = GeminiFileRef(uri=self.FILE_URI, mime_type="video/mp4")
        parts = self._direct_gemini_contents(files=[ref])
        assert len(parts) == 2
        assert parts[0].text == "describe"
        assert parts[1].file_data.file_uri == self.FILE_URI
        assert parts[1].file_data.mime_type == "video/mp4"

    def test_video_path_reaches_direct_gemini_sdk_inline(self, tmp_path):
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        parts = self._direct_gemini_contents(video=[str(path)])
        assert len(parts) == 2
        assert parts[0].text == "describe"
        assert parts[1].inline_data.mime_type == "video/mp4"
        assert parts[1].inline_data.data == b"\x00\x00\x00\x18ftypmp42"

    def test_video_ref_reaches_direct_gemini_sdk(self):
        ref = GeminiFileRef(uri=self.FILE_URI, mime_type="video/webm")
        parts = self._direct_gemini_contents(video=[ref])
        assert parts[1].file_data.file_uri == self.FILE_URI
        assert parts[1].file_data.mime_type == "video/webm"

    @patch("skell_e_router.utils.litellm")
    def test_video_path_reaches_litellm_as_file_data(self, mock_litellm, tmp_path):
        import base64
        mock_litellm.completion.return_value = make_litellm_response("I see a video")
        mock_litellm.drop_params = True
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"\x00\x00\x00\x18ftypmp42")

        ask_ai("gemini-4-neon", "describe", video=[str(path)], direct_sdk=False,
               config={"gemini_api_key": FAKE_GEMINI_KEY})

        mock_litellm.completion.assert_called_once()
        content = mock_litellm.completion.call_args.kwargs["messages"][-1]["content"]
        assert content[0] == {"type": "text", "text": "describe"}
        expected = "data:video/mp4;base64," + base64.b64encode(b"\x00\x00\x00\x18ftypmp42").decode()
        assert content[1] == {"type": "file", "file": {"file_data": expected, "format": "video/mp4"}}

    @pytest.mark.parametrize("alias", ["claude-sonnet-5-5", "gpt-5.5"])
    @pytest.mark.parametrize("kwarg", ["video", "files"])
    @patch("skell_e_router.utils.litellm")
    def test_video_or_files_with_non_gemini_model_rejected(self, mock_litellm, alias, kwarg):
        ref = GeminiFileRef(uri=self.FILE_URI, mime_type="video/mp4")
        with patch("skell_e_router.utils._construct_messages") as construct:
            with pytest.raises(RouterError) as exc_info:
                ask_ai(alias, "describe", config=FULL_CONFIG, **{kwarg: [ref]})
        assert exc_info.value.code == "UNSUPPORTED_MODALITY"
        construct.assert_not_called()
        mock_litellm.completion.assert_not_called()

    def test_video_keyword_declared_after_enable_caching(self):
        import inspect
        names = list(inspect.signature(ask_ai).parameters)
        assert names.index("video") == names.index("enable_caching") + 1


# ---------------------------------------------------------------------------
# _encode_to_data_uri
# ---------------------------------------------------------------------------

class TestEncodeToDataUri:

    def test_passes_through_data_uri(self):
        from skell_e_router.utils import _encode_to_data_uri
        assert _encode_to_data_uri("data:image/png;base64,abc") == "data:image/png;base64,abc"

    def test_passes_through_http_url(self):
        from skell_e_router.utils import _encode_to_data_uri
        assert _encode_to_data_uri("https://example.com/x.jpg") == "https://example.com/x.jpg"
        assert _encode_to_data_uri("http://example.com/x.jpg") == "http://example.com/x.jpg"

    def test_encodes_local_file(self, tmp_path):
        from skell_e_router.utils import _encode_to_data_uri
        p = tmp_path / "tiny.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n")
        result = _encode_to_data_uri(str(p))
        assert result.startswith("data:image/png;base64,")

    def test_unknown_mime_falls_back_to_octet_stream(self, tmp_path):
        from skell_e_router.utils import _encode_to_data_uri
        # Not .xyz: Linux systems register it as chemical/x-xyz.
        p = tmp_path / "weird.no-such-type"
        p.write_bytes(b"\x00\x01\x02")
        result = _encode_to_data_uri(str(p))
        assert result.startswith("data:application/octet-stream;base64,")

    def test_missing_file_raises(self):
        from skell_e_router.utils import _encode_to_data_uri
        from skell_e_router.utils import RouterError
        with pytest.raises(RouterError) as exc:
            _encode_to_data_uri("./does-not-exist-12345.png")
        assert exc.value.code == "INVALID_INPUT"
        assert "not found" in exc.value.message.lower()

    def test_encode_image_still_returns_chat_part_shape(self, tmp_path):
        """Ensure refactor preserves _encode_image's return shape."""
        from skell_e_router.utils import _encode_image
        p = tmp_path / "tiny.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n")
        out = _encode_image(str(p))
        assert out["type"] == "image_url"
        assert out["image_url"]["url"].startswith("data:image/png;base64,")


# ---------------------------------------------------------------------------
# xhigh on the OpenAI chat path travels in extra_body (LiteLLM < 1.83 rejects it)
# ---------------------------------------------------------------------------

class TestXhighViaExtraBody:

    def test_openai_chat_xhigh_moves_to_extra_body(self):
        result = _handle_model_specific_params(MODEL_CONFIG["gpt-5.6-sol"], {"reasoning_effort": "xhigh", "max_tokens": 500})
        assert "reasoning_effort" not in result
        assert result["extra_body"]["reasoning_effort"] == "xhigh"

    def test_openai_chat_xhigh_keeps_caller_extra_body(self):
        result = _handle_model_specific_params(MODEL_CONFIG["gpt-5.6-sol"], {"reasoning_effort": "xhigh", "extra_body": {"metadata": {"k": "v"}}})
        assert result["extra_body"] == {"metadata": {"k": "v"}, "reasoning_effort": "xhigh"}

    def test_openai_chat_high_stays_top_level(self):
        result = _handle_model_specific_params(MODEL_CONFIG["gpt-5.6-sol"], {"reasoning_effort": "high"})
        assert result["reasoning_effort"] == "high"
        assert "reasoning_effort" not in (result.get("extra_body") or {})

    @pytest.mark.parametrize("alias", ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6.1-terra"])
    def test_responses_bridge_xhigh_stays_top_level(self, alias):
        result = _handle_model_specific_params(MODEL_CONFIG[alias], {"reasoning_effort": "xhigh"})
        assert result["reasoning_effort"] == "xhigh"
        assert "reasoning_effort" not in (result.get("extra_body") or {})


# ---------------------------------------------------------------------------
# Meta and Moonshot: reasoning_effort travels in extra_body. LiteLLM does not know
# these models behind its generic openai/ provider and strips the top-level param.
# ---------------------------------------------------------------------------

class TestCustomApiBaseEffortViaExtraBody:

    @pytest.mark.parametrize("alias,effort", [
        ("muse-ember-1.1", "minimal"), ("muse-ember-1.1", "low"), ("muse-ember-1.1", "high"), ("muse-ember-1.1", "max"),
        ("muse-spark-1.2", "low"), ("muse-spark-1.2", "xhigh"),
        ("kimi-k3.1-pro", "low"), ("kimi-k3.1-pro", "high"), ("kimi-k3.1-pro", "max"),
        ("kimi-k3", "high"),
    ])
    def test_effort_moves_to_extra_body(self, alias, effort):
        result = _handle_model_specific_params(MODEL_CONFIG[alias], {"reasoning_effort": effort, "max_tokens": 500})
        assert "reasoning_effort" not in result
        assert result["extra_body"]["reasoning_effort"] == effort

    def test_keeps_caller_extra_body(self):
        result = _handle_model_specific_params(MODEL_CONFIG["muse-ember-1.1"], {"reasoning_effort": "low", "extra_body": {"metadata": {"k": "v"}}})
        assert result["extra_body"] == {"metadata": {"k": "v"}, "reasoning_effort": "low"}

    def test_no_effort_adds_no_extra_body(self):
        result = _handle_model_specific_params(MODEL_CONFIG["muse-ember-1.1"], {"max_tokens": 500})
        assert "reasoning_effort" not in (result.get("extra_body") or {})

    def test_rejected_effort_still_raises(self):
        with pytest.raises(RouterError) as exc:
            _handle_model_specific_params(MODEL_CONFIG["muse-ember-1.1"], {"reasoning_effort": "none"})
        assert exc.value.code == "INVALID_PARAM"


# ---------------------------------------------------------------------------
# ask_ai(timeout=...): the per-request time limit must reach every transport.
# Regression: the direct Gemini and Anthropic builders ignored it and the
# LiteLLM path filtered it out with the unsupported sampling params, so a
# caller's timeout never applied and a hung request ran to the SDK default.
# ---------------------------------------------------------------------------

class TestAskAiTimeout:

    ENV = {v: "x" for v in PROVIDER_ENV_KEY.values()}

    def _gemini(self, method="generate_content", **ask_kwargs):
        from tests.helpers import make_gemini_response
        import skell_e_router.gemini_direct as gd
        pytest.importorskip("google.genai.types")
        mock_genai = MagicMock()
        call = getattr(mock_genai.Client.return_value.models, method)
        call.return_value = iter([]) if method.endswith("stream") else make_gemini_response()
        gd._client_cache.clear()
        try:
            with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
                 patch("skell_e_router.gemini_direct.genai", mock_genai):
                result = ask_ai("gemini-3.5-flash-lite", "hi",
                                config={"gemini_api_key": FAKE_GEMINI_KEY}, **ask_kwargs)
                if method.endswith("stream"):
                    list(result)
        finally:
            gd._client_cache.clear()
        call.assert_called_once()
        return call.call_args.kwargs["config"]

    def test_gemini_direct_gets_timeout_in_milliseconds(self):
        assert MODEL_CONFIG["gemini-3.5-flash-lite"].use_direct_sdk
        assert self._gemini(timeout=2.5).http_options.timeout == 2500

    def test_gemini_direct_timeout_survives_system_message_rebuild(self):
        config = self._gemini(timeout=4, system_message="Be brief.")
        assert config.http_options.timeout == 4000
        assert config.system_instruction == "Be brief."

    def test_gemini_direct_stream_gets_timeout(self):
        config = self._gemini("generate_content_stream", timeout=3, stream=True)
        assert config.http_options.timeout == 3000

    def test_gemini_direct_timeout_rides_with_minimal_effort(self):
        http = self._gemini(timeout=3, reasoning_effort="minimal").http_options
        assert http.timeout == 3000
        assert http.extra_body == {"generationConfig": {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}}

    @pytest.mark.parametrize("ask_kwargs", [{}, {"timeout": None}])
    def test_gemini_direct_without_timeout_sets_no_http_options(self, ask_kwargs):
        assert self._gemini(**ask_kwargs).http_options is None

    @pytest.mark.parametrize("ask_kwargs,expected", [({"timeout": 2.5}, 2.5), ({}, None), ({"timeout": None}, None)])
    def test_anthropic_direct_gets_timeout_in_seconds(self, ask_kwargs, expected):
        from tests.helpers import make_anthropic_response, FAKE_ANTHROPIC_KEY
        import skell_e_router.anthropic_direct as ad
        assert MODEL_CONFIG["claude-haiku-4-5"].use_direct_sdk
        mock_anthropic = MagicMock()
        create = mock_anthropic.Anthropic.return_value.messages.create
        create.return_value = make_anthropic_response()
        ad._client_cache.clear()
        try:
            with patch("skell_e_router.anthropic_direct.ANTHROPIC_AVAILABLE", True), \
                 patch("skell_e_router.anthropic_direct.anthropic", mock_anthropic):
                ask_ai("claude-haiku-4-5", "hi", max_tokens=100,
                       config={"anthropic_api_key": FAKE_ANTHROPIC_KEY}, **ask_kwargs)
        finally:
            ad._client_cache.clear()
        create.assert_called_once()
        if expected is None:
            assert "timeout" not in create.call_args.kwargs
        else:
            assert create.call_args.kwargs["timeout"] == expected

    @pytest.mark.parametrize("ask_kwargs,expected", [({"timeout": 2.5}, 2.5), ({}, None), ({"timeout": None}, None)])
    @patch("skell_e_router.utils.litellm")
    def test_litellm_path_gets_timeout_in_seconds(self, mock_litellm, ask_kwargs, expected):
        mock_litellm.completion.return_value = make_litellm_response("ok")
        mock_litellm.drop_params = True
        with patch.dict(os.environ, self.ENV):
            ask_ai("gpt-5.6-sol", "hi", **ask_kwargs)
        sent = mock_litellm.completion.call_args.kwargs
        if expected is None:
            assert "timeout" not in sent
        else:
            assert sent["timeout"] == expected

    @patch("skell_e_router.utils.litellm")
    @patch("skell_e_router.openai_responses.complete_openai_responses")
    def test_responses_bridge_gets_timeout(self, mock_responses, mock_litellm):
        mock_responses.return_value = make_litellm_response("ok")
        mock_litellm.drop_params = True
        with patch.dict(os.environ, self.ENV):
            ask_ai("gpt-6-luna", "hi", timeout=7)
        assert mock_responses.call_args.kwargs["timeout"] == 7

    @pytest.mark.parametrize("alias", ["gemini-3.5-flash-lite", "claude-haiku-4-5", "gpt-5.6-sol"])
    @pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), "5", True])
    @patch("skell_e_router.utils.litellm")
    def test_invalid_timeout_fails_before_any_request(self, mock_litellm, bad, alias):
        import skell_e_router.gemini_direct as gd
        import skell_e_router.anthropic_direct as ad
        with patch.dict(os.environ, self.ENV), \
             patch.object(gd, "_get_gemini_client") as gemini_client, \
             patch.object(ad, "_get_anthropic_client") as anthropic_client:
            with pytest.raises(RouterError) as exc:
                ask_ai(alias, "hi", timeout=bad)
        assert exc.value.code == "INVALID_PARAM"
        assert "timeout" in exc.value.message
        gemini_client.assert_not_called()
        anthropic_client.assert_not_called()
        mock_litellm.completion.assert_not_called()
