"""Threads that make their first call together must share one provider client."""

import threading
import time
from unittest.mock import patch

import pytest

from skell_e_router import anthropic_direct, gemini_direct, images

THREADS = 16


def _slow_factory(built):
    def build(*args, **kwargs):
        time.sleep(0.05)  # long enough for every thread to reach the cache check
        client = object()
        built.append(client)
        return client
    return build


def _call_together(get_client):
    start = threading.Barrier(THREADS)
    got = []

    def worker():
        start.wait()
        got.append(get_client())

    threads = [threading.Thread(target=worker) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return got


@pytest.mark.parametrize("module, target, get_client", [
    (gemini_direct, "skell_e_router.gemini_direct.genai.Client",
     lambda: gemini_direct._get_gemini_client("test-key")),
    (anthropic_direct, "skell_e_router.anthropic_direct.anthropic.Anthropic",
     lambda: anthropic_direct._get_anthropic_client("test-key")),
    (images, "openai.OpenAI",
     lambda: images._get_openai_client("test-key", "https://example.invalid/v1")),
], ids=["gemini", "anthropic", "openai-images"])
def test_concurrent_first_calls_build_one_client(module, target, get_client):
    built = []
    with patch.dict(module._client_cache, clear=True), patch(target, side_effect=_slow_factory(built)):
        got = _call_together(get_client)
        assert len(built) == 1
        assert len(got) == THREADS
        assert all(client is built[0] for client in got)
        assert get_client() is built[0]
