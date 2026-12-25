"""What the installed Anthropic SDK really sends for each setting the router takes.

Regression: Anthropic SDK 1.0 removed temperature, top_p and top_k from its
methods and 2.0 moved to an API version that refuses them, so on a fresh install
Claude Sonnet 4.6, Opus 4.5, Opus 4.6 and Haiku 4.5 failed on every call with a
temperature or with thinking. The suite passed all the same, because its tests
replaced the SDK. Here the real SDK sends to a local server. No network.
"""

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from skell_e_router import anthropic_direct, ask_ai
from skell_e_router.model_config import MODEL_CONFIG
from skell_e_router.utils import RouterError

CLAUDE = sorted(alias for alias, model in MODEL_CONFIG.items() if model.is_anthropic and "/" not in alias)
WITH_TEMPERATURE = ["claude-haiku-4-5", "claude-opus-4-5", "claude-opus-4-6", "claude-sonnet-4-6"]
USAGE = {"input_tokens": 3, "output_tokens": 1}
MESSAGE = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude", "stop_sequence": None}
TOOL = {"type": "function", "function": {"name": "look", "description": "Look.",
                                         "parameters": {"type": "object", "properties": {}}}}
EVENTS = [
    {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None, "usage": USAGE}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "OK"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": USAGE},
    {"type": "message_stop"},
]


@pytest.fixture(scope="module")
def _server():
    sent = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            sent.append((dict((name.lower(), value) for name, value in self.headers.items()), body))
            if body.get("stream"):
                kind = "text/event-stream"
                payload = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in EVENTS)
            else:
                kind = "application/json"
                payload = json.dumps({**MESSAGE, "content": [{"type": "text", "text": "OK"}],
                                      "stop_reason": "end_turn", "usage": USAGE})
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload.encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", sent
    server.shutdown()
    server.server_close()


@pytest.fixture
def sent(_server, monkeypatch):
    """Requests as (headers, body), from the client the router builds itself."""
    url, requests = _server
    requests.clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setattr(anthropic_direct, "_client_cache", {})
    return requests


def ask(alias, stream=False, **kwargs):
    if not stream:
        return ask_ai(alias, "hi", verbosity="none", **kwargs)
    with ask_ai(alias, "hi", verbosity="none", stream=True, **kwargs) as events:
        return "".join(events.text_stream)


def test_these_are_the_models_that_take_a_temperature():
    assert [alias for alias in CLAUDE if "temperature" in MODEL_CONFIG[alias].supported_params] == WITH_TEMPERATURE


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("temperature", [0, 0.4, 1])
@pytest.mark.parametrize("alias", WITH_TEMPERATURE)
def test_temperature_reaches_a_model_that_takes_it(sent, alias, temperature, stream):
    assert ask(alias, stream, temperature=temperature, max_tokens=50) == "OK"

    [(headers, body)] = sent
    assert body["temperature"] == temperature
    assert headers["anthropic-version"] == "2023-06-01"  # the newer version refuses a temperature


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("alias", WITH_TEMPERATURE)
def test_thinking_works_where_the_router_sets_the_temperature_itself(sent, alias, stream):
    assert ask(alias, stream, reasoning_effort="low", temperature=0, max_tokens=5000) == "OK"

    [(_, body)] = sent
    assert body["thinking"]["type"] in ("adaptive", "enabled")
    assert body["temperature"] == 1


def test_temperature_survives_a_large_output_cap(sent):
    """Above NONSTREAM_MAX_TOKENS a plain call goes out through the SDK's stream()."""
    assert ask("claude-sonnet-4-6", temperature=0, max_tokens=64_000) == "OK"

    [(_, body)] = sent
    assert body["stream"] is True and body["temperature"] == 0


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("alias", CLAUDE)
def test_the_sdk_takes_every_argument_the_router_sends(sent, alias, stream):
    """The next argument an SDK release drops fails here, for every Claude model."""
    model = MODEL_CONFIG[alias]
    kwargs = dict(max_tokens=5000, temperature=0.5, stop=["END"], tools=[TOOL], tool_choice="auto",
                  betas=["a-beta"], timeout=30, reasoning_effort="low")
    kwargs = {name: value for name, value in kwargs.items() if name in model.supported_params | {"timeout"}}

    assert ask(alias, stream, system_message="Be brief.", enable_caching=True, **kwargs) == "OK"

    [(headers, body)] = sent
    assert headers["anthropic-version"] == "2023-06-01"
    assert headers["anthropic-beta"] == "a-beta"
    assert "timeout" not in body and "extra_body" not in body
    assert body["stop_sequences"] == ["END"]
    assert body["tools"][0]["name"] == "look"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert ("temperature" in body) == ("temperature" in model.supported_params)


def test_top_p_and_top_k_take_the_same_way():
    """No registered Claude model lists them today, but the router forwards them for one that does."""
    kwargs = anthropic_direct._sdk_kwargs("anthropic/claude-x", [], None,
                                          {"max_tokens": 5, "temperature": 0, "top_p": 0.9, "top_k": 4}, None)

    assert kwargs == {"model": "claude-x", "messages": [], "max_tokens": 5,
                      "extra_body": {"temperature": 0, "top_p": 0.9, "top_k": 4}}


def test_a_call_without_sampling_settings_has_no_extra_body(sent):
    assert ask("claude-haiku-4-5", max_tokens=50) == "OK"

    [(_, body)] = sent
    assert body == {"model": "claude-haiku-4-5", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("exception, category", [("ReadTimeout", "timeout"), ("ConnectError", "connection")])
def test_a_dropped_connection_keeps_its_category(monkeypatch, exception, category):
    """SDK 1.0 moved from httpx to httpx2, so its errors are other classes with the same names."""
    sdk = importlib.import_module("anthropic._base_client")
    transport = getattr(sdk, "httpx2", None) or sdk.httpx
    error = getattr(transport, exception)("cut")
    monkeypatch.setattr(anthropic_direct, "_client_cache", {})
    client = anthropic_direct._get_anthropic_client("test-key").with_options(max_retries=0)
    monkeypatch.setattr(anthropic_direct, "_get_anthropic_client", lambda key: client)

    def send(*args, **kwargs):
        raise error

    monkeypatch.setattr(client._client, "send", send)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    with pytest.raises(RouterError) as failed:
        ask("claude-haiku-4-5", max_attempts=1)
    assert failed.value.details["category"] == category
