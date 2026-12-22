"""The router names Google's API version. It never inherits the SDK's default.

Regression: the router built ``genai.Client(api_key=...)`` and so used whatever
version google-genai defaulted to. google-genai 3.0 moved that default from
v1beta to v1. Preview models exist only on v1beta, so ``gemini-3-flash-preview``
answered 404 on every call from an install with the newer SDK, and file uploads
and Deep Research moved to v1 with it. Every test here runs offline.
"""

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from google import genai

from skell_e_router import ask_ai, gemini_deep_research, gemini_direct
from skell_e_router.gemini_direct import GEMINI_API_VERSION
from skell_e_router.model_config import MODEL_CONFIG

KEY = {"gemini_api_key": "test-key"}
DIRECT_GEMINI = sorted(alias for alias, model in MODEL_CONFIG.items()
                       if model.provider == "gemini" and model.use_direct_sdk and "/" not in alias)
REPLY = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "OK"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
}


@pytest.fixture
def google_requests(monkeypatch):
    """Paths of the requests the real SDK sends, answered without the network.

    The router still builds each client. This adds a transport to the options
    it chose and leaves its API version, or the lack of one, as it was.
    """
    paths = []

    def answer(request):
        paths.append(request.url.path)
        if "interactions" in request.url.path or "/files/" in request.url.path:
            return httpx.Response(404, json={"error": {"code": 404, "message": "stub", "status": "NOT_FOUND"}})
        if "streamGenerateContent" in request.url.path:
            return httpx.Response(200, content=("data: " + json.dumps(REPLY) + chr(10) + chr(10)).encode(),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=REPLY)

    real_client = genai.Client

    def build(*args, **kwargs):
        options = kwargs.get("http_options") or {}
        if not isinstance(options, dict):
            options = options.model_dump(exclude_none=True)
        options = {**options, "client_args": {"transport": httpx.MockTransport(answer)}}
        return real_client(*args, **{**kwargs, "http_options": options})

    monkeypatch.setattr(genai, "Client", build)
    monkeypatch.setattr(gemini_direct, "_client_cache", {})
    return paths


def test_the_version_is_one_that_serves_preview_models():
    assert GEMINI_API_VERSION == "v1beta"


def test_the_models_checked_below_use_the_direct_sdk():
    assert {"gemini-3-flash-preview", "gemini-4-neon"} <= set(DIRECT_GEMINI)


# One client serves every model, so a preview model and a released one are enough.
@pytest.mark.parametrize("alias", ["gemini-3-flash-preview", "gemini-4-neon"])
def test_direct_gemini_call_goes_to_the_named_version(google_requests, alias):
    assert ask_ai(alias, "hi", config=KEY, max_attempts=1) == "OK"
    assert google_requests and all(p.startswith(f"/{GEMINI_API_VERSION}/models/") for p in google_requests)


@pytest.mark.parametrize("options", [{"timeout": 30}, {"stream": True}, {"timeout": 30, "stream": True}],
                         ids=["timeout", "stream", "timeout and stream"])
def test_per_request_options_keep_the_named_version(google_requests, options):
    """A timeout sends its own http_options with the request."""
    reply = ask_ai("gemini-3-flash-preview", "hi", config=KEY, max_attempts=1, **options)
    if not isinstance(reply, str):
        list(reply)  # a stream sends its request when it is read
    assert google_requests and all(p.startswith(f"/{GEMINI_API_VERSION}/models/") for p in google_requests)


def test_deep_research_client_uses_the_named_version(google_requests):
    client = gemini_deep_research._get_client(KEY)
    with pytest.raises(Exception):
        client.interactions.create(model="gemini-3-flash-preview", input="hi")
    assert google_requests == [f"/{GEMINI_API_VERSION}/interactions"]


def test_file_lookup_uses_the_named_version(google_requests):
    client = gemini_direct._get_gemini_client("test-key")
    with pytest.raises(Exception):
        client.files.get(name="files/abc")
    assert google_requests == [f"/{GEMINI_API_VERSION}/files/abc"]


@pytest.mark.parametrize("build", [
    lambda: gemini_direct._get_gemini_client("test-key"),
    lambda: gemini_deep_research._get_client(KEY),
], ids=["chat and files", "deep research"])
def test_every_client_is_built_with_an_explicit_version(monkeypatch, build):
    """Holds on any google-genai, including ones whose default is already v1beta."""
    monkeypatch.setattr(gemini_direct, "_client_cache", {})
    with patch.object(gemini_direct.genai, "Client", MagicMock()) as constructor:
        build()
    options = constructor.call_args.kwargs.get("http_options")
    version = options.get("api_version") if isinstance(options, dict) else getattr(options, "api_version", None)
    assert version == GEMINI_API_VERSION
