"""Tests for skell_e_router.gemini_direct — direct Google genai SDK path."""

import json
import pytest
from unittest.mock import patch, MagicMock, PropertyMock

from tests.helpers import make_model, make_gemini_response, FAKE_GEMINI_KEY


# ---------------------------------------------------------------------------
# We always mock the google-genai types so tests run without the real SDK.
# ---------------------------------------------------------------------------

def _mock_types():
    """Return a MagicMock that mimics google.genai.types for config building."""
    t = MagicMock()

    # ThinkingConfig: store kwargs as attributes
    def _thinking_config(**kw):
        m = MagicMock()
        for k, v in kw.items():
            setattr(m, k, v)
        m._kw = kw
        return m
    t.ThinkingConfig.side_effect = _thinking_config

    # HttpOptions: store kwargs as attributes
    def _http_options(**kw):
        m = MagicMock()
        for k, v in kw.items():
            setattr(m, k, v)
        m._kw = kw
        return m
    t.HttpOptions.side_effect = _http_options

    # SafetySetting: simple passthrough
    t.SafetySetting.side_effect = lambda **kw: kw

    # GenerateContentConfig: store kwargs and expose as attributes
    def _gen_config(**kw):
        m = MagicMock()
        m._kw = kw
        for k, v in kw.items():
            setattr(m, k, v)
        # Ensure missing attrs return None (for _CONFIG_ATTRS iteration)
        for attr in ("max_output_tokens", "temperature", "top_p", "top_k",
                      "stop_sequences", "thinking_config", "safety_settings",
                      "candidate_count", "tool_config", "http_options"):
            if attr not in kw:
                setattr(m, attr, None)
        return m
    t.GenerateContentConfig.side_effect = _gen_config

    t.GoogleSearch.return_value = "google_search_sentinel"
    t.Tool.side_effect = lambda **kw: kw

    # FunctionDeclaration
    t.FunctionDeclaration.side_effect = lambda **kw: kw

    # FunctionCallingConfig
    t.FunctionCallingConfig.side_effect = lambda **kw: kw

    # ToolConfig
    t.ToolConfig.side_effect = lambda **kw: kw

    # Content / Part for _convert_messages_to_contents
    t.Content.side_effect = lambda **kw: kw
    t.Part.from_text.side_effect = lambda text: {"text": text}
    t.Part.from_bytes.side_effect = lambda data, mime_type: {"bytes": data, "mime_type": mime_type}
    t.Part.from_uri.side_effect = lambda file_uri, mime_type: {"uri": file_uri, "mime_type": mime_type}

    return t


# ===================================================================
# TestConvertMessagesToContents
# ===================================================================

class TestConvertMessagesToContents:
    """Tests for _convert_messages_to_contents."""

    def _call(self, messages):
        mock_types = _mock_types()
        with patch("skell_e_router.gemini_direct.types", mock_types):
            from skell_e_router.gemini_direct import _convert_messages_to_contents
            return _convert_messages_to_contents(messages)

    def test_system_message_extracted(self):
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ]
        sys_instr, contents = self._call(msgs)
        assert sys_instr == "You are helpful."
        assert len(contents) == 1

    def test_user_assistant_role_mapping(self):
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        _, contents = self._call(msgs)
        assert contents[0]["role"] == "user"
        assert contents[1]["role"] == "model"

    def test_multi_part_content(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "text", "text": "Look at this"},
                {"type": "text", "text": "And this"},
            ]},
        ]
        _, contents = self._call(msgs)
        assert len(contents) == 1
        assert len(contents[0]["parts"]) == 2

    def test_data_uri_image(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}
            ]},
        ]
        _, contents = self._call(msgs)
        parts = contents[0]["parts"]
        assert parts[0]["mime_type"] == "image/png"

    def test_url_image(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/img.jpg"}}
            ]},
        ]
        _, contents = self._call(msgs)
        parts = contents[0]["parts"]
        assert parts[0]["uri"] == "https://example.com/img.jpg"

    def test_input_audio_mp3(self):
        # base64 of b"hello"
        msgs = [
            {"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": "aGVsbG8=", "format": "mp3"}}
            ]},
        ]
        _, contents = self._call(msgs)
        parts = contents[0]["parts"]
        assert parts[0]["mime_type"] == "audio/mpeg"
        assert parts[0]["bytes"] == b"hello"

    def test_input_audio_wav(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": "aGVsbG8=", "format": "wav"}}
            ]},
        ]
        _, contents = self._call(msgs)
        parts = contents[0]["parts"]
        assert parts[0]["mime_type"] == "audio/wav"

    def test_input_audio_all_supported_formats(self):
        expected_mimes = {
            "mp3":  "audio/mpeg",
            "wav":  "audio/wav",
            "flac": "audio/flac",
            "ogg":  "audio/ogg",
            "mp4":  "audio/mp4",
            "webm": "audio/webm",
        }
        for fmt, expected_mime in expected_mimes.items():
            msgs = [
                {"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": fmt}}
                ]},
            ]
            _, contents = self._call(msgs)
            parts = contents[0]["parts"]
            assert parts[0]["mime_type"] == expected_mime, f"format {fmt} mapped wrong"

    def test_input_audio_combined_with_text_and_image(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "text", "text": "describe both"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
                {"type": "input_audio", "input_audio": {"data": "aGVsbG8=", "format": "wav"}},
            ]},
        ]
        _, contents = self._call(msgs)
        parts = contents[0]["parts"]
        assert len(parts) == 3
        assert parts[0]["text"] == "describe both"
        assert parts[1]["mime_type"] == "image/png"
        assert parts[2]["mime_type"] == "audio/wav"

    def test_empty_list(self):
        sys_instr, contents = self._call([])
        assert sys_instr is None
        assert contents == []

    # --- file parts, unknown parts (silent-drop regression) ---

    def _user_parts(self, content):
        _, contents = self._call([{"role": "user", "content": content}])
        return contents[0]["parts"]

    def _raises(self, content, code="INVALID_INPUT"):
        from skell_e_router.utils import RouterError
        with pytest.raises(RouterError) as exc_info:
            self._call([{"role": "user", "content": content}])
        assert exc_info.value.code == code
        return exc_info.value

    def test_text_plus_file_id_gives_two_parts(self):
        """Core regression: a file part next to text must never be dropped."""
        uri = "https://generativelanguage.googleapis.com/v1beta/files/abc123"
        parts = self._user_parts([
            {"type": "text", "text": "describe"},
            {"type": "file", "file": {"file_id": uri, "format": "video/mp4"}},
        ])
        assert len(parts) == 2
        assert parts[0] == {"text": "describe"}
        assert parts[1] == {"uri": uri, "mime_type": "video/mp4"}

    def test_file_data_uri_becomes_inline_bytes(self):
        parts = self._user_parts([
            {"type": "text", "text": "describe"},
            {"type": "file", "file": {"file_data": "data:video/mp4;base64,aGVsbG8="}},
        ])
        assert len(parts) == 2
        assert parts[1] == {"bytes": b"hello", "mime_type": "video/mp4"}

    def test_file_id_without_format_guesses_mime_from_extension(self):
        parts = self._user_parts([
            {"type": "file", "file": {"file_id": "https://example.com/clip.mp4?sig=1"}},
        ])
        assert parts[0] == {"uri": "https://example.com/clip.mp4?sig=1", "mime_type": "video/mp4"}

    def test_file_id_without_format_or_extension_raises(self):
        err = self._raises([
            {"type": "file", "file": {"file_id": "https://generativelanguage.googleapis.com/v1beta/files/abc123"}},
        ])
        assert err.details.get("part_type") == "file"

    def test_file_part_without_file_object_raises(self):
        self._raises([{"type": "file"}])

    def test_file_part_with_neither_id_nor_data_raises(self):
        self._raises([{"type": "file", "file": {"format": "video/mp4"}}])

    def test_file_data_not_a_data_uri_raises(self):
        self._raises([{"type": "file", "file": {"file_data": "aGVsbG8="}}])

    @pytest.mark.parametrize("part", [
        {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}},
        {"type": "document"},
    ])
    def test_unknown_part_type_raises_with_part_type(self, part):
        err = self._raises([{"type": "text", "text": "describe"}, part])
        assert err.details["part_type"] == part["type"]

    def test_part_without_type_raises(self):
        err = self._raises([{"text": "no type"}])
        assert err.details["part_type"] is None

    def test_non_dict_entry_raises(self):
        self._raises(["just a string"])

    @pytest.mark.parametrize("part", [
        {"type": "image_url", "image_url": {}},
        {"type": "image_url", "image_url": {"url": None}},
        {"type": "image_url"},
        {"type": "input_audio", "input_audio": {"data": "not base64!", "format": "mp3"}},
        {"type": "input_audio", "input_audio": {"data": "aGVsbG8="}},
        {"type": "input_audio"},
        {"type": "text", "text": 5},
        {"type": "file", "file": {"file_id": "https://files.example/abc", "format": 7}},
    ])
    def test_malformed_part_raises_invalid_input(self, part):
        """A broken part is a RouterError, not a KeyError or TypeError."""
        err = self._raises([{"type": "text", "text": "describe"}, part])
        assert err.details["part_type"] == part["type"]

    def test_image_url_given_as_plain_string(self):
        parts = self._user_parts([{"type": "image_url", "image_url": "https://example.com/a.png"}])
        assert parts[0]["uri"] == "https://example.com/a.png"
        assert parts[0]["mime_type"] == "image/png"

    @pytest.mark.parametrize("content", [{"type": "text", "text": "hi"}, ("hi",), 5])
    def test_content_that_is_not_str_or_list_raises(self, content):
        from skell_e_router.utils import RouterError
        with pytest.raises(RouterError) as exc_info:
            self._call([{"role": "user", "content": content}])
        assert exc_info.value.code == "INVALID_INPUT"

    def test_system_message_list_content_joins_text_parts(self):
        """A list-form system message used to be dropped."""
        sys_instr, _ = self._call([
            {"role": "system", "content": [
                {"type": "text", "text": "Be terse.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Answer in French."},
            ]},
            {"role": "user", "content": "hi"},
        ])
        assert sys_instr == "Be terse.\nAnswer in French."

    @pytest.mark.parametrize("content", [
        [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        ["bare string"],
        {"type": "text", "text": "hi"},
    ])
    def test_system_message_non_text_content_raises(self, content):
        from skell_e_router.utils import RouterError
        with pytest.raises(RouterError) as exc_info:
            self._call([{"role": "system", "content": content}, {"role": "user", "content": "hi"}])
        assert exc_info.value.code == "INVALID_INPUT"

    def test_whitespace_only_text_part_still_skipped(self):
        parts = self._user_parts([
            {"type": "text", "text": "   "},
            {"type": "text", "text": ""},
            {"type": "text", "text": "real"},
        ])
        assert parts == [{"text": "real"}]

    @pytest.mark.parametrize("url,mime", [
        ("https://example.com/pic.png", "image/png"),
        ("https://example.com/pic.webp", "image/webp"),
        ("https://example.com/pic.png?w=200&h=100", "image/png"),
        ("https://example.com/image", "image/jpeg"),
    ])
    def test_url_image_mime_from_extension(self, url, mime):
        parts = self._user_parts([{"type": "image_url", "image_url": {"url": url}}])
        assert parts[0] == {"uri": url, "mime_type": mime}

    def test_video_data_uri_in_image_url_keeps_video_mime(self):
        """Consumers send video as a data URI inside an image_url part."""
        parts = self._user_parts([
            {"type": "image_url", "image_url": {"url": "data:video/mp4;base64,aGVsbG8="}},
        ])
        assert parts[0] == {"bytes": b"hello", "mime_type": "video/mp4"}

    def test_malformed_image_data_uri_raises(self):
        err = self._raises([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64NO_COMMA"}},
        ])
        assert err.details["part_type"] == "image_url"

    def test_tool_role_list_content_with_unknown_part_raises(self):
        from skell_e_router.utils import RouterError
        msgs = [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "grab", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": [
                {"type": "text", "text": "frame"},
                {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}},
            ]},
        ]
        with pytest.raises(RouterError) as exc_info:
            self._call(msgs)
        assert exc_info.value.code == "INVALID_INPUT"
        assert exc_info.value.details["part_type"] == "video_url"

    def test_tool_role_list_content_file_part_rides_in_user_turn(self):
        uri = "https://generativelanguage.googleapis.com/v1beta/files/abc123"
        msgs = [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "grab", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": [
                {"type": "file", "file": {"file_id": uri, "format": "video/mp4"}},
            ]},
        ]
        _, contents = self._call(msgs)
        all_parts = [p for c in contents for p in c["parts"]]
        assert {"uri": uri, "mime_type": "video/mp4"} in all_parts


# ===================================================================
# TestBuildGenerateConfig
# ===================================================================

class TestBuildGenerateConfig:
    """Tests for _build_generate_config."""

    def _call(self, ai_model, kwargs):
        mock_types = _mock_types()
        with patch("skell_e_router.gemini_direct.types", mock_types):
            from skell_e_router.gemini_direct import _build_generate_config
            return _build_generate_config(ai_model, kwargs)

    def _gemini_model(self, **overrides):
        defaults = dict(
            provider="gemini",
            name="gemini/gemini-2.5-flash",
            supported_params={"temperature", "top_p", "top_k", "stop", "max_tokens",
                              "reasoning_effort", "stream", "tools", "tool_choice",
                              "candidate_count", "safety_settings", "web_search_options"},
            accepted_reasoning_efforts={"minimal", "low", "medium", "high"},
        )
        defaults.update(overrides)
        return make_model(**defaults)

    def test_max_tokens(self):
        config, _ = self._call(self._gemini_model(), {"max_tokens": 1000})
        assert config._kw["max_output_tokens"] == 1000

    def test_temperature_top_p_top_k(self):
        config, _ = self._call(self._gemini_model(), {"temperature": 0.5, "top_p": 0.9, "top_k": 40})
        assert config._kw["temperature"] == 0.5
        assert config._kw["top_p"] == 0.9
        assert config._kw["top_k"] == 40

    def test_stop_string(self):
        config, _ = self._call(self._gemini_model(), {"stop": "END"})
        assert config._kw["stop_sequences"] == ["END"]

    def test_stop_list(self):
        config, _ = self._call(self._gemini_model(), {"stop": ["END", "STOP"]})
        assert config._kw["stop_sequences"] == ["END", "STOP"]

    def test_reasoning_effort_low_uses_thinking_level(self):
        """Model with reasoning_effort but no budget_tokens -> thinking_level."""
        config, _ = self._call(self._gemini_model(), {"reasoning_effort": "low"})
        tc = config._kw["thinking_config"]
        assert tc.thinking_level == "LOW"

    def test_reasoning_effort_medium_uses_thinking_level(self):
        config, _ = self._call(self._gemini_model(), {"reasoning_effort": "medium"})
        tc = config._kw["thinking_config"]
        assert tc.thinking_level == "MEDIUM"

    def test_reasoning_effort_high_uses_thinking_level(self):
        config, _ = self._call(self._gemini_model(), {"reasoning_effort": "high"})
        tc = config._kw["thinking_config"]
        assert tc.thinking_level == "HIGH"

    def test_reasoning_effort_minimal_sends_minimal_thinking_level(self):
        """Regression: "minimal" went out as thinking_budget=0, which
        gemini-3.5-flash-lite rejects with a 400. Every Gemini model that lists
        "minimal" accepts thinkingLevel MINIMAL (live probe, 2026-12-12)."""
        config, _ = self._call(self._gemini_model(), {"reasoning_effort": "minimal"})
        assert "thinking_config" not in config._kw
        assert config._kw["http_options"].extra_body == {
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}
        }

    def test_budget_tokens_zero_sends_minimal_thinking_level(self):
        config, _ = self._call(self._gemini_model(), {"budget_tokens": 0})
        assert "thinking_config" not in config._kw
        assert config._kw["http_options"].extra_body == {
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}
        }

    def test_every_model_listing_minimal_sends_the_thinking_level(self):
        """The real registry entries, so a model added with "minimal" is covered."""
        from skell_e_router.model_config import MODEL_CONFIG
        models = {m.name: m for m in MODEL_CONFIG.values()
                  if m.provider == "gemini" and "minimal" in (m.accepted_reasoning_efforts or ())
                  and "budget_tokens" not in m.supported_params}
        assert "gemini/gemini-3.5-flash-lite" in models
        for model in models.values():
            config, _ = self._call(model, {"reasoning_effort": "minimal"})
            assert "thinking_config" not in config._kw, model.name
            assert config._kw["http_options"].extra_body == {
                "generationConfig": {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}
            }, model.name

    def test_timeout_becomes_http_timeout_in_milliseconds(self):
        """Regression: ask_ai(timeout=...) never reached the Gemini SDK."""
        config, _ = self._call(self._gemini_model(), {"timeout": 2.5})
        assert config._kw["http_options"].timeout == 2500
        assert "extra_body" not in config._kw["http_options"]._kw

    def test_sub_millisecond_timeout_rounds_up_to_one(self):
        """0 ms would mean "no limit" to httpx callers; never round down to it."""
        config, _ = self._call(self._gemini_model(), {"timeout": 0.0001})
        assert config._kw["http_options"].timeout == 1

    def test_huge_timeout_is_capped_instead_of_overflowing(self):
        config, _ = self._call(self._gemini_model(), {"timeout": 1e306})
        assert config._kw["http_options"].timeout == 2**31 - 1

    def test_timeout_keeps_raw_thinking_level(self):
        model = self._gemini_model(accepted_reasoning_efforts={"low", "medium", "high", "xhigh"})
        config, _ = self._call(model, {"reasoning_effort": "xhigh", "timeout": 30})
        http = config._kw["http_options"]
        assert http.timeout == 30000
        assert http.extra_body == {"generationConfig": {"thinkingConfig": {"thinkingLevel": "XHIGH"}}}

    def test_no_timeout_adds_no_http_options(self):
        config, _ = self._call(self._gemini_model(), {"reasoning_effort": "low"})
        assert "http_options" not in config._kw

    def test_reasoning_effort_xhigh_goes_in_raw_request_body(self):
        """xhigh is newer than some SDK ThinkingLevel enums, so it travels as extra_body."""
        model = self._gemini_model(
            name="gemini/gemini-4-hydrogen",
            accepted_reasoning_efforts={"low", "medium", "high", "xhigh"},
        )
        config, _ = self._call(model, {"reasoning_effort": "xhigh", "max_tokens": 100})
        assert "thinking_config" not in config._kw
        assert config._kw["http_options"].extra_body == {
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "XHIGH"}}
        }
        assert config._kw["max_output_tokens"] == 100

    def test_reasoning_effort_without_gemini_level_raises(self):
        """A declared effort with no Gemini mapping must fail, not turn thinking off."""
        from skell_e_router.utils import RouterError
        model = self._gemini_model(accepted_reasoning_efforts={"low", "medium", "high", "max"})
        with pytest.raises(RouterError, match="INVALID_PARAM"):
            self._call(model, {"reasoning_effort": "max"})

    def test_xhigh_rejected_on_model_that_does_not_accept_it(self):
        from skell_e_router.utils import RouterError
        with pytest.raises(RouterError, match="INVALID_PARAM"):
            self._call(self._gemini_model(), {"reasoning_effort": "xhigh"})

    def test_reasoning_effort_on_budget_model_uses_thinking_budget(self):
        """Model with budget_tokens in supported_params -> thinking_budget."""
        model = self._gemini_model(
            name="gemini/gemini-2.5-flash-lite",
            supported_params={"temperature", "top_p", "stop", "max_tokens", "budget_tokens",
                              "thinking", "reasoning_effort", "stream", "tools", "tool_choice",
                              "candidate_count", "safety_settings", "web_search_options"},
        )
        config, _ = self._call(model, {"reasoning_effort": "high"})
        tc = config._kw["thinking_config"]
        assert tc.thinking_budget == 4096

    def test_reasoning_effort_validation_error(self):
        from skell_e_router.utils import RouterError
        with pytest.raises(RouterError, match="INVALID_PARAM"):
            self._call(self._gemini_model(), {"reasoning_effort": "turbo"})

    def test_budget_tokens_to_thinking_config(self):
        """budget_tokens on a model that supports it -> ThinkingConfig(thinking_budget=N)."""
        model = self._gemini_model(
            name="gemini/gemini-2.5-flash-lite",
            supported_params={"temperature", "top_p", "stop", "max_tokens", "budget_tokens",
                              "thinking", "stream", "tools", "tool_choice", "candidate_count",
                              "safety_settings", "web_search_options"},
        )
        config, _ = self._call(model, {"budget_tokens": 2048})
        tc = config._kw["thinking_config"]
        assert tc.thinking_budget == 2048

    def test_budget_tokens_maps_to_thinking_level(self):
        """budget_tokens on model w/o budget_tokens but w/ reasoning_effort -> thinking_level."""
        model = self._gemini_model()  # has reasoning_effort, no budget_tokens
        config, _ = self._call(model, {"budget_tokens": 500})
        tc = config._kw["thinking_config"]
        assert tc.thinking_level == "LOW"

    def test_thinking_dict_enabled(self):
        config, _ = self._call(self._gemini_model(), {"thinking": {"type": "enabled", "budget_tokens": 4096}})
        tc = config._kw["thinking_config"]
        assert tc.thinking_budget == 4096

    def test_thinking_dict_disabled(self):
        config, _ = self._call(self._gemini_model(), {"thinking": {"type": "disabled"}})
        assert "thinking_config" not in config._kw

    def test_candidate_count(self):
        config, _ = self._call(self._gemini_model(), {"candidate_count": 3})
        assert config._kw["candidate_count"] == 3

    def test_web_search_options(self):
        _, tools = self._call(self._gemini_model(), {"web_search_options": {"search_context_size": "high"}})
        assert tools is not None
        assert any("google_search" in str(t) for t in tools)

    def test_tools_conversion(self):
        openai_tools = [
            {"type": "function", "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }}
        ]
        _, tools = self._call(self._gemini_model(), {"tools": openai_tools})
        assert tools is not None
        # Should have a Tool with function_declarations
        fn_tool = [t for t in tools if "function_declarations" in t]
        assert len(fn_tool) == 1
        assert fn_tool[0]["function_declarations"][0]["name"] == "get_weather"

    def test_tools_schema_sanitized(self):
        """$defs/$ref are inlined and Gemini-unsupported keys dropped before
        the schema reaches FunctionDeclaration (the API rejects them)."""
        openai_tools = [
            {"type": "function", "function": {
                "name": "todo_write",
                "description": "Plan",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "$defs": {"TodoItem": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "text": {"type": "string"},
                            # property named like a schema keyword must survive
                            "required": {"type": "boolean"},
                        },
                    }},
                    "properties": {
                        "items": {"type": "array",
                                  "items": {"$ref": "#/$defs/TodoItem",
                                            "description": "one todo"}},
                        "query": {"anyOf": [{"type": "string"},
                                            {"type": "null",
                                             "additionalProperties": False}]},
                    },
                    "required": ["items"],
                },
            }}
        ]
        _, tools = self._call(self._gemini_model(), {"tools": openai_tools})
        fn_tool = [t for t in tools if "function_declarations" in t]
        params = fn_tool[0]["function_declarations"][0]["parameters"]
        assert "$defs" not in params
        assert "additionalProperties" not in params
        item_schema = params["properties"]["items"]["items"]
        assert "$ref" not in item_schema
        assert item_schema["type"] == "object"
        assert item_schema["description"] == "one todo"
        assert "additionalProperties" not in item_schema
        assert set(item_schema["properties"]) == {"text", "required"}
        assert "additionalProperties" not in params["properties"]["query"]["anyOf"][1]
        assert params["required"] == ["items"]

    def test_tools_schema_bare_arrays_get_items(self):
        """Gemini 400s on array schemas without `items` (a bare `list` type
        hint produces one) — the sanitizer injects a default."""
        from skell_e_router.gemini_direct import _sanitize_schema_for_gemini
        schema = {
            "type": "object",
            "properties": {
                "task_ids": {"anyOf": [{"type": "array"}, {"type": "null"}]},
                "tags": {"type": "array"},
                "typed": {"type": "array", "items": {"type": "integer"}},
            },
        }
        out = _sanitize_schema_for_gemini(schema)
        assert out["properties"]["task_ids"]["anyOf"][0]["items"] == {"type": "string"}
        assert out["properties"]["tags"]["items"] == {"type": "string"}
        assert out["properties"]["typed"]["items"] == {"type": "integer"}

    def test_tools_schema_empty_items_get_replaced(self):
        """pydantic v2 renders a bare `list` hint as {"items": {}, "type":
        "array"} — google.genai serializes the empty items schema to nothing,
        so Gemini 400s "items: missing field" exactly like a missing one.
        The sanitizer must treat empty items as missing."""
        from skell_e_router.gemini_direct import _sanitize_schema_for_gemini
        schema = {
            "type": "object",
            "properties": {
                "entry_ids": {"anyOf": [{"items": {}, "type": "array"},
                                        {"type": "null"}]},
                "tags": {"items": {}, "type": "array"},
            },
        }
        out = _sanitize_schema_for_gemini(schema)
        assert out["properties"]["entry_ids"]["anyOf"][0]["items"] == {"type": "string"}
        assert out["properties"]["tags"]["items"] == {"type": "string"}

    def test_sanitize_openai_tools_helper(self):
        """The litellm-path helper sanitizes every declaration and leaves
        non-function entries untouched."""
        from skell_e_router.gemini_direct import _sanitize_openai_tools_for_gemini
        tools = [
            {"type": "function", "function": {
                "name": "t1",
                "parameters": {"type": "object", "additionalProperties": False,
                               "properties": {"ids": {"type": "array"}}},
            }},
            {"type": "web_search"},
        ]
        out = _sanitize_openai_tools_for_gemini(tools)
        params = out[0]["function"]["parameters"]
        assert "additionalProperties" not in params
        assert params["properties"]["ids"]["items"] == {"type": "string"}
        assert out[1] == {"type": "web_search"}
        # original input is not mutated
        assert "additionalProperties" in tools[0]["function"]["parameters"]

    def test_tool_choice_auto(self):
        config, _ = self._call(self._gemini_model(), {"tool_choice": "auto"})
        tc = config._kw.get("tool_config")
        assert tc is not None
        assert tc["function_calling_config"]["mode"] == "AUTO"

    def test_tool_choice_none(self):
        config, _ = self._call(self._gemini_model(), {"tool_choice": "none"})
        tc = config._kw.get("tool_config")
        assert tc["function_calling_config"]["mode"] == "NONE"

    def test_tool_choice_required(self):
        config, _ = self._call(self._gemini_model(), {"tool_choice": "required"})
        tc = config._kw.get("tool_config")
        assert tc["function_calling_config"]["mode"] == "ANY"

    def test_tool_choice_specific_function(self):
        config, _ = self._call(self._gemini_model(), {
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
        })
        tc = config._kw.get("tool_config")
        assert tc["function_calling_config"]["mode"] == "ANY"
        assert tc["function_calling_config"]["allowed_function_names"] == ["get_weather"]

    def test_safety_settings_always_present(self):
        config, _ = self._call(self._gemini_model(), {})
        assert "safety_settings" in config._kw
        assert len(config._kw["safety_settings"]) == 4


# ===================================================================
# TestCallGeminiDirect
# ===================================================================

class TestCallGeminiDirect:
    """Tests for _call_gemini_direct."""

    @pytest.fixture(autouse=True)
    def clear_client_cache(self):
        """Clear cached clients so each test gets its own mock client."""
        from skell_e_router.gemini_direct import _client_cache
        _client_cache.clear()

    def test_strips_gemini_prefix(self):
        mock_genai = MagicMock()
        mock_response = MagicMock()
        mock_genai.Client.return_value.models.generate_content.return_value = mock_response

        mock_types = _mock_types()
        config = MagicMock()
        for attr in ("max_output_tokens", "temperature", "top_p", "top_k",
                      "stop_sequences", "thinking_config", "safety_settings",
                      "candidate_count", "tool_config"):
            setattr(config, attr, None)

        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.gemini_direct.types", mock_types):
            from skell_e_router.gemini_direct import _call_gemini_direct
            result = _call_gemini_direct("gemini/gemini-2.5-flash", [], None, config, None, FAKE_GEMINI_KEY)

        call_args = mock_genai.Client.return_value.models.generate_content.call_args
        assert call_args.kwargs["model"] == "gemini-2.5-flash"
        response, request_duration = result
        assert response is mock_response
        assert isinstance(request_duration, float)

    @patch("skell_e_router.gemini_direct.time.sleep")
    def test_retries_transient_errors(self, mock_sleep):
        mock_genai = MagicMock()
        err = Exception("server error")
        err.code = 503
        mock_genai.Client.return_value.models.generate_content.side_effect = [err, err, MagicMock()]

        config = MagicMock()
        for attr in ("max_output_tokens", "temperature", "top_p", "top_k",
                      "stop_sequences", "thinking_config", "safety_settings",
                      "candidate_count", "tool_config"):
            setattr(config, attr, None)

        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.gemini_direct.types", _mock_types()):
            from skell_e_router.gemini_direct import _call_gemini_direct
            result = _call_gemini_direct("gemini-2.5-flash", [], None, config, None, FAKE_GEMINI_KEY)

        response, request_duration = result
        assert response is not None
        assert isinstance(request_duration, float)
        assert mock_sleep.call_count == 2

    def test_no_retry_on_400(self):
        mock_genai = MagicMock()
        err = Exception("bad request")
        err.code = 400
        mock_genai.Client.return_value.models.generate_content.side_effect = err

        config = MagicMock()
        for attr in ("max_output_tokens", "temperature", "top_p", "top_k",
                      "stop_sequences", "thinking_config", "safety_settings",
                      "candidate_count", "tool_config"):
            setattr(config, attr, None)

        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.gemini_direct.types", _mock_types()):
            from skell_e_router.gemini_direct import _call_gemini_direct
            with pytest.raises(Exception, match="bad request"):
                _call_gemini_direct("gemini-2.5-flash", [], None, config, None, FAKE_GEMINI_KEY)

        assert mock_genai.Client.return_value.models.generate_content.call_count == 1

    def test_import_error_when_no_genai(self):
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", False):
            from skell_e_router.gemini_direct import _call_gemini_direct
            with pytest.raises(ImportError, match="google-genai"):
                _call_gemini_direct("gemini-2.5-flash", [], None, None, None, FAKE_GEMINI_KEY)


# ===================================================================
# TestBuildResponse
# ===================================================================

class TestBuildResponse:
    """Tests for _build_response."""

    def test_content_tokens_finish_reason_grounding(self):
        resp = make_gemini_response(
            text="Hello",
            prompt_tokens=5,
            completion_tokens=10,
            total_tokens=15,
            finish_reason="STOP",
            grounding_metadata={"key": "value"},
        )
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-2.5-flash", 1.5)
        assert ai_resp.content == "Hello"
        assert ai_resp.prompt_tokens == 5
        assert ai_resp.completion_tokens == 10
        assert ai_resp.total_tokens == 15
        assert ai_resp.finish_reason == "STOP"
        assert ai_resp.grounding_metadata == {"key": "value"}
        assert ai_resp.model == "gemini-2.5-flash"
        assert ai_resp.duration_seconds == 1.5

    def test_cost_calculation(self):
        resp = make_gemini_response(prompt_tokens=1_000_000, completion_tokens=1_000_000)
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-2.5-flash", 1.0)
        # 1M * 0.30/1M + 1M * 2.50/1M = 0.30 + 2.50 = 2.80
        assert ai_resp.cost == pytest.approx(2.80)

    def test_cost_includes_thinking_tokens(self):
        """Gemini reports thoughts_token_count separately from candidates_token_count; both bill as output."""
        resp = make_gemini_response(prompt_tokens=8, completion_tokens=1, total_tokens=70, reasoning_tokens=61)
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-3.8-flash", 1.0)
        expected = 8 * 0.75 / 1_000_000 + (1 + 61) * 3.75 / 1_000_000
        assert ai_resp.reasoning_tokens == 61
        assert ai_resp.cost == pytest.approx(expected)

    def test_cost_with_implicit_cache_discount(self):
        # Gemini 2.5+ implicit caching: cached_content_token_count is a SUBSET
        # of prompt_token_count and is billed at the cached-input rate.
        resp = make_gemini_response(
            prompt_tokens=1_000_000, completion_tokens=1_000_000, cached_tokens=600_000,
        )
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-2.5-flash", 1.0)
        # 400k uncached * 0.30/1M + 600k cached * 0.03/1M + 1M * 2.50/1M
        expected = (400_000 * 0.30 + 600_000 * 0.03 + 1_000_000 * 2.50) / 1_000_000
        assert ai_resp.cost == pytest.approx(expected)
        # prompt_tokens still reports the full prompt size
        assert ai_resp.prompt_tokens == 1_000_000

    def test_cost_flat_when_cached_count_absent(self):
        # No cached_content_token_count field at all (older models) — flat pricing.
        resp = make_gemini_response(prompt_tokens=1_000_000, completion_tokens=1_000_000)
        del resp.usage_metadata.cached_content_token_count
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-2.5-flash", 1.0)
        assert ai_resp.cost == pytest.approx(2.80)

    def test_cached_tokens_clamped_to_prompt_tokens(self):
        # Defensive: a bogus cached count larger than the prompt must not
        # produce negative uncached tokens.
        resp = make_gemini_response(
            prompt_tokens=1_000_000, completion_tokens=1_000_000, cached_tokens=2_000_000,
        )
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-2.5-flash", 1.0)
        # All prompt tokens billed at the cached rate
        expected = (1_000_000 * 0.03 + 1_000_000 * 2.50) / 1_000_000
        assert ai_resp.cost == pytest.approx(expected)

    def test_no_cost_for_unknown_model(self):
        resp = make_gemini_response(prompt_tokens=100, completion_tokens=100)
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/unknown-model", 1.0)
        assert ai_resp.cost is None

    def test_blocked_response(self):
        resp = make_gemini_response(blocked=True)
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-2.5-flash", 0.5)
        assert ai_resp.content == ""

    def test_safety_ratings_extracted(self):
        ratings = [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "LOW"}]
        resp = make_gemini_response(safety_ratings=ratings)
        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-2.5-flash", 1.0)
        assert ai_resp.safety_ratings == ratings

    def test_tool_calls_extraction(self):
        resp = make_gemini_response(
            text=None,
            function_call_parts=[
                {"name": "get_weather", "args": {"city": "NYC"}}
            ]
        )
        # Fix: text part shouldn't be added when text is None
        # The mock adds a text part even for None; remove it
        resp.candidates[0].content.parts = [p for p in resp.candidates[0].content.parts if p.function_call is not None]
        resp.text = ""

        from skell_e_router.gemini_direct import _build_response
        ai_resp = _build_response(resp, "gemini/gemini-2.5-flash", 1.0)
        assert ai_resp.tool_calls is not None
        assert len(ai_resp.tool_calls) == 1
        tc = ai_resp.tool_calls[0]
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "get_weather"
        assert json.loads(tc["function"]["arguments"]) == {"city": "NYC"}
        assert tc["id"].startswith("call_")


# ===================================================================
# TestStreamGeminiDirect
# ===================================================================

class TestStreamGeminiDirect:
    """Tests for _call_gemini_direct_stream."""

    @pytest.fixture(autouse=True)
    def clear_client_cache(self):
        """Clear cached clients so each test gets its own mock client."""
        from skell_e_router.gemini_direct import _client_cache
        _client_cache.clear()

    def test_returns_stream_iterator(self):
        mock_genai = MagicMock()
        chunks = [MagicMock(), MagicMock()]
        mock_genai.Client.return_value.models.generate_content_stream.return_value = iter(chunks)

        config = MagicMock()
        for attr in ("max_output_tokens", "temperature", "top_p", "top_k",
                      "stop_sequences", "thinking_config", "safety_settings",
                      "candidate_count", "tool_config"):
            setattr(config, attr, None)

        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.gemini_direct.types", _mock_types()):
            from skell_e_router.gemini_direct import _call_gemini_direct_stream
            result = _call_gemini_direct_stream("gemini-2.5-flash", [], None, config, None, FAKE_GEMINI_KEY)

        collected = list(result)
        assert len(collected) == 2

    def test_chunks_have_content(self):
        mock_genai = MagicMock()
        chunk = MagicMock()
        chunk.text = "Hello"
        mock_genai.Client.return_value.models.generate_content_stream.return_value = iter([chunk])

        config = MagicMock()
        for attr in ("max_output_tokens", "temperature", "top_p", "top_k",
                      "stop_sequences", "thinking_config", "safety_settings",
                      "candidate_count", "tool_config"):
            setattr(config, attr, None)

        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.gemini_direct.types", _mock_types()):
            from skell_e_router.gemini_direct import _call_gemini_direct_stream
            result = _call_gemini_direct_stream("gemini-2.5-flash", [], None, config, None, FAKE_GEMINI_KEY)

        items = list(result)
        assert items[0].text == "Hello"


# ===================================================================
# TestAskAiDirectGeminiIntegration
# ===================================================================

class TestAskAiDirectGeminiIntegration:
    """Integration tests for _ask_ai_direct_gemini and ask_ai routing."""

    def _make_flash_model(self):
        return make_model(
            provider="gemini",
            name="gemini/gemini-2.5-flash",
            supported_params={"temperature", "top_p", "top_k", "stop", "max_tokens",
                              "reasoning_effort", "stream", "tools", "tool_choice",
                              "candidate_count", "safety_settings", "web_search_options"},
            accepted_reasoning_efforts={"minimal", "low", "medium", "high"},
        )

    @patch("skell_e_router.utils._call_gemini_direct")
    @patch("skell_e_router.utils._convert_messages_to_contents")
    @patch("skell_e_router.utils._build_generate_config")
    def test_direct_sdk_true_routes_correctly(self, mock_config, mock_convert, mock_call):
        """direct_sdk=True should use the direct Gemini path."""
        mock_convert.return_value = (None, ["<content>"])
        mock_config.return_value = (MagicMock(), None)
        mock_resp = make_gemini_response()
        mock_call.return_value = (mock_resp, 0.5)

        from skell_e_router.utils import _ask_ai_direct_gemini
        model = self._make_flash_model()
        result = _ask_ai_direct_gemini(
            model, [{"role": "user", "content": "hi"}],
            FAKE_GEMINI_KEY, "none", False, None, {}
        )
        assert result == "Hello from Gemini"
        mock_call.assert_called_once()

    @patch("skell_e_router.utils._perform_completion")
    def test_direct_sdk_false_forces_litellm(self, mock_completion):
        """direct_sdk=False should bypass direct path and use LiteLLM."""
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "from litellm"
        mock_resp.choices[0].finish_reason = "stop"
        mock_resp.usage = MagicMock()
        mock_completion.return_value = (mock_resp, 0.5)

        from skell_e_router.utils import ask_ai
        from skell_e_router.model_config import MODEL_CONFIG

        with patch.dict("skell_e_router.model_config.MODEL_CONFIG", {
            "test-flash": make_model(
                provider="gemini",
                name="gemini/gemini-2.5-flash",
                supported_params={"temperature", "stream", "safety_settings"},
            )
        }):
            # Force use_direct_sdk to True on model, but pass direct_sdk=False to ask_ai
            MODEL_CONFIG["test-flash"].use_direct_sdk = True
            result = ask_ai(
                "test-flash", "hi",
                config={"gemini_api_key": FAKE_GEMINI_KEY},
                direct_sdk=False
            )
        assert result == "from litellm"
        mock_completion.assert_called_once()

    @patch("skell_e_router.utils._call_gemini_direct_stream")
    @patch("skell_e_router.utils._convert_messages_to_contents")
    @patch("skell_e_router.utils._build_generate_config")
    def test_stream_true_uses_direct_streaming(self, mock_config, mock_convert, mock_stream):
        """stream=True should call _call_gemini_direct_stream."""
        mock_convert.return_value = (None, ["<content>"])
        mock_config.return_value = (MagicMock(), None)
        sentinel = iter(["chunk1", "chunk2"])
        mock_stream.return_value = sentinel

        from skell_e_router.utils import _ask_ai_direct_gemini
        model = self._make_flash_model()
        result = _ask_ai_direct_gemini(
            model, [{"role": "user", "content": "hi"}],
            FAKE_GEMINI_KEY, "none", False, None, {"stream": True}
        )
        assert list(result) == ["chunk1", "chunk2"]
        mock_stream.assert_called_once()

    @patch("skell_e_router.utils._call_gemini_direct")
    @patch("skell_e_router.utils._convert_messages_to_contents")
    @patch("skell_e_router.utils._build_generate_config")
    def test_budget_tokens_transformed(self, mock_config, mock_convert, mock_call):
        """budget_tokens should be handled by _build_generate_config (no crash)."""
        mock_convert.return_value = (None, ["<content>"])
        mock_config.return_value = (MagicMock(), None)
        mock_call.return_value = (make_gemini_response(), 0.5)

        from skell_e_router.utils import _ask_ai_direct_gemini
        model = self._make_flash_model()
        # Should not raise — budget_tokens is passed to _build_generate_config
        result = _ask_ai_direct_gemini(
            model, [{"role": "user", "content": "hi"}],
            FAKE_GEMINI_KEY, "none", False, None, {"budget_tokens": 2048}
        )
        assert result == "Hello from Gemini"

    def test_reasoning_effort_validated(self):
        """Invalid reasoning_effort should raise RouterError."""
        from skell_e_router.utils import _ask_ai_direct_gemini, RouterError

        mock_types = _mock_types()
        with patch("skell_e_router.gemini_direct.types", mock_types):
            model = self._make_flash_model()
            with pytest.raises(RouterError, match="INVALID_PARAM"):
                _ask_ai_direct_gemini(
                    model, [{"role": "user", "content": "hi"}],
                    FAKE_GEMINI_KEY, "none", False, None, {"reasoning_effort": "turbo"}
                )

    def test_missing_key_raises(self):
        """Missing API key should raise RouterError."""
        from skell_e_router.utils import _ask_ai_direct_gemini, RouterError

        model = self._make_flash_model()
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(RouterError, match="MISSING_ENV"):
                _ask_ai_direct_gemini(
                    model, [{"role": "user", "content": "hi"}],
                    None, "none", False, None, {}
                )

    @patch("skell_e_router.utils._call_gemini_direct")
    @patch("skell_e_router.utils._convert_messages_to_contents")
    @patch("skell_e_router.utils._build_generate_config")
    def test_provider_error_wrapped(self, mock_config, mock_convert, mock_call):
        """SDK exceptions should be wrapped in RouterError(PROVIDER_ERROR)."""
        mock_convert.return_value = (None, ["<content>"])
        mock_config.return_value = (MagicMock(), None)
        mock_call.side_effect = RuntimeError("SDK boom")

        from skell_e_router.utils import _ask_ai_direct_gemini, RouterError
        model = self._make_flash_model()
        with pytest.raises(RouterError, match="PROVIDER_ERROR"):
            _ask_ai_direct_gemini(
                model, [{"role": "user", "content": "hi"}],
                FAKE_GEMINI_KEY, "none", False, None, {}
            )
