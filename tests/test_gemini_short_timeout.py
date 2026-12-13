"""ask_ai(timeout=N) on the direct Gemini path when N is under Google's minimum.

Google answers 400 "Manually set deadline 3s is too short. Minimum allowed
deadline is 10s." when the request deadline (the X-Server-Timeout header) is
under 10 seconds. The google-genai SDK derives that header from the HTTP
timeout, so 3.57.2 broke every call with a timeout under 10. The router now
sends the 10 second minimum as the deadline and keeps N as the HTTP timeout.
"""

import json

import pytest
from unittest.mock import MagicMock, patch

from tests.helpers import make_model, FAKE_GEMINI_KEY
from tests.test_gemini_direct import _mock_types
from skell_e_router.gemini_direct import (
    GeminiStreamTimeout,
    _call_gemini_direct,
    _call_gemini_direct_stream,
    _limit_stream_wait,
)


def _model(**overrides):
    defaults = dict(name="gemini/gemini-3.5-flash-lite", provider="gemini",
                    supported_params={"max_tokens", "reasoning_effort", "stream"},
                    accepted_reasoning_efforts={"minimal", "low", "medium", "high"})
    defaults.update(overrides)
    return make_model(**defaults)


class TestServerDeadlineHeader:
    """_build_generate_config, with google.genai.types faked."""

    def _http(self, kwargs):
        with patch("skell_e_router.gemini_direct.types", _mock_types()):
            from skell_e_router.gemini_direct import _build_generate_config
            config, _ = _build_generate_config(_model(), dict(kwargs))
        return config._kw["http_options"]

    @pytest.mark.parametrize("seconds, millis", [(0.05, 50), (2.5, 2500), (9, 9000), (9.99, 9990)])
    def test_short_timeout_sends_the_minimum_deadline(self, seconds, millis):
        http = self._http({"timeout": seconds})
        assert http.timeout == millis
        assert http.headers == {"X-Server-Timeout": "10"}

    @pytest.mark.parametrize("seconds", [10, 10.5, 30, 600])
    def test_timeout_at_or_above_the_minimum_leaves_the_deadline_to_the_sdk(self, seconds):
        assert "headers" not in self._http({"timeout": seconds})._kw

    def test_short_timeout_keeps_the_raw_thinking_level(self):
        http = self._http({"timeout": 2.5, "reasoning_effort": "minimal"})
        assert http.timeout == 2500
        assert http.headers == {"X-Server-Timeout": "10"}
        assert http.extra_body == {"generationConfig": {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}}


class TestRequestSentByTheRealSdk:
    """The fix relies on the SDK keeping a deadline header it is handed, so
    check the request the installed google-genai builds. No network."""

    @pytest.fixture
    def sent(self):
        httpx = pytest.importorskip("httpx")
        genai = pytest.importorskip("google.genai")
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(200, json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Hi."}]},
                                "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
            })

        client = genai.Client(api_key=FAKE_GEMINI_KEY, http_options=genai.types.HttpOptions(
            client_args={"transport": httpx.MockTransport(handler)}))
        with patch("skell_e_router.gemini_direct._get_gemini_client", return_value=client):
            yield requests

    def _send(self, kwargs, system_instruction=None):
        from skell_e_router.gemini_direct import _build_generate_config
        config, tools = _build_generate_config(_model(), dict(kwargs))
        response, _ = _call_gemini_direct("gemini/gemini-3.5-flash-lite", "hi", system_instruction,
                                          config, tools, FAKE_GEMINI_KEY)
        return response

    def test_short_timeout_goes_out_with_a_ten_second_deadline(self, sent):
        assert self._send({"timeout": 2.5}).text == "Hi."
        (request,) = sent
        assert request.headers["x-server-timeout"] == "10"
        assert request.extensions["timeout"]["read"] == 2.5
        assert request.extensions["timeout"]["connect"] == 2.5

    def test_deadline_survives_the_system_instruction_rebuild_and_thinking_level(self, sent):
        self._send({"timeout": 2.5, "reasoning_effort": "minimal"}, system_instruction="Be brief.")
        (request,) = sent
        assert request.headers["x-server-timeout"] == "10"
        assert request.extensions["timeout"]["read"] == 2.5
        body = json.loads(request.content)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
        assert body["systemInstruction"]["parts"][0]["text"] == "Be brief."

    def test_longer_timeout_is_its_own_deadline(self, sent):
        self._send({"timeout": 30})
        (request,) = sent
        assert request.headers["x-server-timeout"] == "30"
        assert request.extensions["timeout"]["read"] == 30


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class _SlowStream:
    """Yields chunks, each after a wait on the fake clock."""

    def __init__(self, clock, waits):
        self._clock = clock
        self._waits = iter(waits)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        wait = next(self._waits, None)
        if wait is None:
            raise StopIteration
        self._clock.now += wait
        return f"chunk after {wait}s"

    def close(self):
        self.closed = True


class TestStreamWaitLimit:
    """Google's deadline ends a stream after N seconds in total. Under the
    10 second minimum the router has to do that itself."""

    def test_stream_inside_the_limit_passes_through(self):
        clock = _Clock()
        source = _SlowStream(clock, [0.5, 0.5, 0.5])
        assert len(list(_limit_stream_wait(source, 2.5, clock=clock))) == 3
        assert source.closed

    def test_stream_stops_once_it_has_waited_longer_than_the_limit(self):
        clock = _Clock()
        source = _SlowStream(clock, [1.0, 1.0, 1.0, 1.0])
        stream = _limit_stream_wait(source, 2.5, clock=clock)
        assert next(stream) == "chunk after 1.0s"
        assert next(stream) == "chunk after 1.0s"
        with pytest.raises(GeminiStreamTimeout):
            next(stream)
        assert source.closed

    def test_time_the_caller_spends_between_chunks_does_not_count(self):
        clock = _Clock()
        source = _SlowStream(clock, [1.0, 1.0])
        stream = _limit_stream_wait(source, 2.5, clock=clock)
        next(stream)
        clock.now += 60  # the caller is busy with the first chunk
        assert next(stream) == "chunk after 1.0s"

    def _open(self, sdk_stream, timeout):
        mock_genai = MagicMock()
        mock_genai.Client.return_value.models.generate_content_stream.return_value = sdk_stream
        config = MagicMock()
        from skell_e_router.gemini_direct import _client_cache
        _client_cache.clear()
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.gemini_direct.types", _mock_types()):
            return _call_gemini_direct_stream("gemini-3.5-flash-lite", ["hi"], None, config, None,
                                              FAKE_GEMINI_KEY, timeout=timeout)

    def test_stream_call_applies_the_limit(self):
        clock = _Clock()
        chunks = _SlowStream(clock, [1.0, 1.0, 1.0])
        with patch("skell_e_router.gemini_direct.time.monotonic", clock):
            stream = self._open(chunks, timeout=1.5)
            with pytest.raises(GeminiStreamTimeout):
                list(stream)
        assert chunks.closed

    def test_stream_call_without_timeout_has_no_limit(self):
        clock = _Clock()
        chunks = _SlowStream(clock, [500.0, 500.0])
        with patch("skell_e_router.gemini_direct.time.monotonic", clock):
            assert len(list(self._open(chunks, timeout=None))) == 2

    def test_ask_ai_hands_the_timeout_to_the_stream_and_reports_a_timeout(self):
        from skell_e_router.utils import RouterError, _ask_ai_direct_gemini
        clock = _Clock()
        source = _limit_stream_wait(_SlowStream(clock, [1.0, 5.0]), 2.5, clock=clock)
        with patch("skell_e_router.utils._call_gemini_direct_stream", return_value=source) as call, \
             patch("skell_e_router.utils._convert_messages_to_contents", return_value=(None, ["<content>"])), \
             patch("skell_e_router.utils._build_generate_config", return_value=(MagicMock(), None)):
            stream = _ask_ai_direct_gemini(_model(), [{"role": "user", "content": "hi"}],
                                           FAKE_GEMINI_KEY, "none", False, None,
                                           {"stream": True, "timeout": 2.5})
        assert call.call_args.kwargs["timeout"] == 2.5
        assert next(stream) == "chunk after 1.0s"
        with pytest.raises(RouterError) as caught:
            next(stream)
        assert caught.value.details["category"] == "timeout"
