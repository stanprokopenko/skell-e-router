"""ask_ai(max_attempts=N): N is the total number of HTTP requests for one call.

These tests count the requests that leave the process. The provider SDKs and
LiteLLM run for real against a local server that answers 503 (or answers too
late), so a retry hidden inside a library shows up in the count. No network.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from unittest.mock import MagicMock, patch

from skell_e_router import ask_ai
from skell_e_router.model_config import MODEL_CONFIG
from skell_e_router.utils import RouterError

MESSAGE = "hi"


class _Provider:
    """A stand-in for every provider's API: counts POSTs, answers 503."""

    def __init__(self):
        self.requests = []          # (path, parsed JSON body)
        self.delay = 0.0            # seconds to wait before answering
        self._release = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = None
                outer.requests.append((self.path, body))
                if outer.delay:
                    outer._release.wait(outer.delay)
                payload = json.dumps({"error": {"message": "overloaded", "type": "server_error",
                                                "code": 503, "status": "UNAVAILABLE"}}).encode()
                try:
                    self.send_response(503)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass  # the client gave up first

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01},
                         daemon=True).start()

    def reset(self):
        self._release.set()             # let go of any request still held back
        self._release = threading.Event()
        self.requests = []
        self.delay = 0.0

    def close(self):
        self._release.set()
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture(scope="module")
def _shared():
    """One server and one pair of SDK clients for the module; building the
    clients takes about 0.4 s."""
    anthropic = pytest.importorskip("anthropic")
    genai = pytest.importorskip("google.genai")
    server = _Provider()
    claude = anthropic.Anthropic(api_key="test-key", base_url=server.url)
    gemini = genai.Client(api_key="test-key", http_options=genai.types.HttpOptions(base_url=server.url))
    yield server, claude, gemini
    server.close()


@pytest.fixture
def provider(monkeypatch, _shared):
    server, claude, gemini = _shared
    server.reset()
    for key in ("OPENAI_API_KEY", "XAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY",
                "DEEPINFRA_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "META_API_KEY"):
        monkeypatch.setenv(key, "test-key")
    # LiteLLM reads these; the direct SDK clients are built below.
    monkeypatch.setenv("OPENAI_API_BASE", server.url + "/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", server.url + "/v1")
    monkeypatch.setenv("XAI_API_BASE", server.url + "/v1")
    monkeypatch.setenv("DEEPINFRA_API_BASE", server.url + "/v1")
    monkeypatch.setenv("GROQ_API_BASE", server.url + "/v1")
    monkeypatch.setenv("OPENROUTER_API_BASE", server.url + "/v1")
    # A model with its own api_base (Meta) carries the address in the registry.
    monkeypatch.setattr(MODEL_CONFIG["muse-ember-1.1"], "api_base", server.url + "/v1")
    monkeypatch.setenv("ANTHROPIC_API_BASE", server.url)
    monkeypatch.setenv("GEMINI_API_BASE", server.url)

    with patch("skell_e_router.anthropic_direct._get_anthropic_client", return_value=claude), \
         patch("skell_e_router.gemini_direct._get_gemini_client", return_value=gemini):
        yield server
    server.reset()


@pytest.fixture
def no_waiting(monkeypatch):
    """Skip every backoff sleep: the router's, tenacity's and the SDKs'."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr("anyio.sleep", lambda seconds: None, raising=False)


def _chat(alias, **kwargs):
    return ask_ai(alias, MESSAGE, max_tokens=50, **kwargs)


def _gemini_stream(**kwargs):
    return list(ask_ai("gemini-3.5-flash-lite", MESSAGE, max_tokens=50, stream=True, **kwargs))


def _claude_stream(**kwargs):
    with ask_ai("claude-haiku-4-5", MESSAGE, max_tokens=50, stream=True, **kwargs) as stream:
        return list(stream.text_stream)


# name -> call. Each is one ask_ai call on a different route through the router.
ROUTES = {
    "gemini direct": lambda **kw: _chat("gemini-3.5-flash-lite", **kw),
    "gemini direct stream": _gemini_stream,
    "claude direct": lambda **kw: _chat("claude-haiku-4-5", **kw),
    "claude direct stream": _claude_stream,
    "openai chat": lambda **kw: _chat("gpt-5.5", **kw),
    "openai responses": lambda **kw: _chat("gpt-6.3-astra", **kw),
    "xai": lambda **kw: _chat("grok-4.6", **kw),
    "deepinfra": lambda **kw: _chat("deepseek-v4.1-flash", **kw),
    "groq": lambda **kw: _chat("gpt-oss-120b", **kw),
    "openrouter": lambda **kw: _chat("glm-5.3-flash", **kw),
    "meta, own api_base": lambda **kw: _chat("muse-ember-1.1", **kw),
    "claude through litellm": lambda **kw: _chat("claude-haiku-4-5", direct_sdk=False, **kw),
    "gemini through litellm": lambda **kw: _chat("gemini-3.5-flash-lite", direct_sdk=False, **kw),
}


# The router provider each route exercises. Moonshot models are "openai/" names
# with their own api_base, the same shape as Meta.
ROUTE_PROVIDERS = {
    "gemini direct": "gemini", "gemini direct stream": "gemini", "gemini through litellm": "gemini",
    "claude direct": "anthropic", "claude direct stream": "anthropic", "claude through litellm": "anthropic",
    "openai chat": "openai", "openai responses": "openai", "xai": "xai", "deepinfra": "deepinfra",
    "groq": "groq", "openrouter": "openrouter", "meta, own api_base": "meta",
}


def test_every_registered_provider_has_a_route_here():
    """LiteLLM treats max_retries differently per provider, so a new provider
    needs its own route in this file before max_attempts can be trusted on it."""
    assert set(ROUTE_PROVIDERS) == set(ROUTES)
    registered = {model.provider for model in MODEL_CONFIG.values()}
    assert registered - set(ROUTE_PROVIDERS.values()) <= {"moonshot"}


def _fails(call, **kwargs):
    with pytest.raises(RouterError) as caught:
        call(**kwargs)
    return caught.value


class TestOneAttempt:
    @pytest.mark.parametrize("route", ROUTES)
    def test_max_attempts_1_sends_one_request(self, provider, route):
        error = _fails(ROUTES[route], max_attempts=1)
        assert error.code == "PROVIDER_ERROR"
        assert error.details["category"] == "unavailable"
        assert len(provider.requests) == 1

    @pytest.mark.parametrize("route", ["gemini direct", "gemini direct stream", "claude direct",
                                       "claude direct stream", "openai chat", "openai responses"])
    def test_timeout_with_one_attempt_is_a_ceiling_on_the_whole_call(self, provider, route):
        provider.delay = 5
        started = time.perf_counter()
        error = _fails(ROUTES[route], timeout=0.3, max_attempts=1)
        elapsed = time.perf_counter() - started
        assert error.details["category"] == "timeout"
        assert len(provider.requests) == 1
        assert elapsed < 2.5, f"{route} took {elapsed:.1f}s with timeout=0.3, max_attempts=1"


class TestSeveralAttempts:
    @pytest.mark.parametrize("attempts", [2, 4])
    @pytest.mark.parametrize("route", [r for r in ROUTES if r != "gemini direct stream"])
    def test_max_attempts_n_sends_n_requests(self, provider, no_waiting, route, attempts):
        _fails(ROUTES[route], max_attempts=attempts)
        assert len(provider.requests) == attempts

    def test_gemini_stream_sends_one_request_whatever_the_limit(self, provider, no_waiting):
        """The router has never retried a failed Gemini stream request: the SDK
        sends nothing until the first chunk is read, after the retry loop.
        max_attempts caps requests and does not add retries there."""
        _fails(ROUTES["gemini direct stream"], max_attempts=4)
        assert len(provider.requests) == 1
        provider.reset()
        _fails(ROUTES["gemini direct stream"])
        assert len(provider.requests) == 1

    @pytest.mark.parametrize("route, requests", [
        ("gemini direct", 3),
        ("claude direct", 9),   # 3 router tries, the Anthropic SDK sends 3 requests in each
        ("claude direct stream", 3),  # the Anthropic SDK's 3 requests; the router loop never sees the failure
        ("openai chat", 9),     # 3 router tries, the OpenAI SDK sends 3 requests in each
        ("deepinfra", 9),
        ("meta, own api_base", 9),
        ("xai", 3),
    ])
    def test_leaving_it_out_keeps_the_old_retries(self, provider, no_waiting, route, requests):
        _fails(ROUTES[route])
        assert len(provider.requests) == requests


class TestRequestBody:
    @pytest.mark.parametrize("route", ROUTES)
    def test_retry_options_stay_out_of_the_request_body(self, provider, route):
        _fails(ROUTES[route], max_attempts=1)
        (_, body), = provider.requests
        assert "max_attempts" not in body
        assert "max_retries" not in body


class TestValidation:
    @pytest.mark.parametrize("value", [0, -1, 1.5, "2", True, [1]])
    @pytest.mark.parametrize("alias", ["gemini-3.5-flash-lite", "claude-haiku-4-5", "gpt-5.5"])
    def test_bad_value_is_rejected_before_any_request(self, provider, alias, value):
        with pytest.raises(RouterError) as caught:
            _chat(alias, max_attempts=value)
        assert caught.value.code == "INVALID_PARAM"
        assert "max_attempts" in caught.value.message
        assert provider.requests == []

    def test_none_means_not_set(self, provider, no_waiting):
        _fails(ROUTES["gemini direct"], max_attempts=None)
        assert len(provider.requests) == 3


def _malformed():
    response = MagicMock()
    response.candidates = [MagicMock(finish_reason="MALFORMED_RESPONSE")]
    return response


class TestGeminiMalformedResends:
    """A malformed answer is resent like a failed request, so it counts too."""

    def _client(self):
        from skell_e_router.gemini_direct import _client_cache
        _client_cache.clear()
        return MagicMock()

    def test_one_attempt_does_not_resend_a_malformed_answer(self):
        from skell_e_router.errors import MalformedProviderResponse
        from skell_e_router.gemini_direct import _call_gemini_direct
        client = self._client()
        client.models.generate_content.return_value = _malformed()
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct._get_gemini_client", return_value=client), \
             pytest.raises(MalformedProviderResponse) as caught:
            _call_gemini_direct("gemini-3.5-flash-lite", ["hi"], None, MagicMock(), None, "k",
                                max_attempts=1)
        assert caught.value.attempts == 1
        assert client.models.generate_content.call_count == 1

    def test_one_attempt_does_not_reopen_a_malformed_stream(self):
        from skell_e_router.errors import MalformedProviderResponse
        from skell_e_router.gemini_direct import _call_gemini_direct_stream
        client = self._client()
        client.models.generate_content_stream.side_effect = lambda **kw: iter([_malformed()])
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct._get_gemini_client", return_value=client):
            stream = _call_gemini_direct_stream("gemini-3.5-flash-lite", ["hi"], None, MagicMock(), None,
                                                "k", max_attempts=1)
            with pytest.raises(MalformedProviderResponse) as caught:
                list(stream)
        assert caught.value.attempts == 1
        assert client.models.generate_content_stream.call_count == 1

    def test_default_still_resends_twice(self):
        from skell_e_router.errors import MalformedProviderResponse
        from skell_e_router.gemini_direct import _call_gemini_direct
        client = self._client()
        client.models.generate_content.return_value = _malformed()
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct._get_gemini_client", return_value=client), \
             pytest.raises(MalformedProviderResponse):
            _call_gemini_direct("gemini-3.5-flash-lite", ["hi"], None, MagicMock(), None, "k")
        assert client.models.generate_content.call_count == 3
