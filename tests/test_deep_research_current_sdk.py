"""Deep Research against the reply Google sends today, decoded by the real SDK.

Regression: the router read ``outputs``, ``prompt_token_count`` and the stream
events ``interaction.start``, ``content.delta`` and ``interaction.complete``.
google-genai 2.x and 3.x return ``steps``, ``total_input_tokens`` and the
events ``interaction.created``, ``step.delta`` and ``interaction.completed``.
A real run completed with a 383 character report and the router returned no
text; both streaming calls raised STREAM_FAILED. Google also shut down the
default agent, ``deep-research-pro-preview-12-2025``, which answered 404.

The payloads below are a real run from 2026-12-22, shortened. Every test
here runs offline.
"""

import json

import httpx
import pytest
from google import genai

from skell_e_router import gemini_deep_research as dr
from skell_e_router.gemini_deep_research import (
    DeepResearchError,
    ask_deep_research,
    get_research_status,
    stream_deep_research,
)

KEY = {"gemini_api_key": "test-key"}
AGENT = "deep-research-preview-04-2026"
ID = "v1_ChdLZUlxYTdqc0RhcmhqZG9QdjhlT2tBNBIX"
QUESTION = "What year did Apollo 11 land on the Moon?"
REPORT = ("# Apollo 11 Lunar Landing Year\n\nAccording to the official NASA mission page, "
          "Apollo 11 successfully landed on the Moon in 1969 [cite: 1].\n")
THOUGHT = "***Generating research plan***"
USAGE = {"total_input_tokens": 47463, "total_output_tokens": 993, "total_thought_tokens": 6461,
         "total_tool_use_tokens": 3711, "total_cached_tokens": 0, "total_tokens": 58628}

STARTED = {"id": ID, "status": "in_progress", "agent": AGENT, "object": "interaction"}
# What GET returns once the run is over. The report is the model_output step.
FINISHED = {
    **STARTED, "status": "completed", "usage": USAGE,
    "steps": [
        {"type": "user_input", "content": [{"type": "text", "text": QUESTION}]},
        {"type": "thought", "signature": "", "summary": [{"type": "text", "text": THOUGHT}]},
        {"type": "model_output", "content": [{"type": "text", "text": REPORT}]},
    ],
}
# The closing stream event names the interaction and its usage. It has no steps.
EVENTS = [
    {"event_type": "interaction.created", "interaction": STARTED},
    {"event_type": "interaction.status_update", "interaction_id": ID, "status": "in_progress"},
    {"event_type": "step.start", "index": 0, "step": {"type": "thought"}},
    {"event_type": "step.delta", "index": 0, "event_id": "v1_MF90aG91Z2h0XzI4",
     "delta": {"type": "thought_summary", "content": {"type": "text", "text": THOUGHT}}},
    {"event_type": "step.stop", "index": 0},
    {"event_type": "step.start", "index": 1, "step": {"type": "model_output"}},
    {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": REPORT}},
    {"event_type": "step.delta", "index": 1, "delta": {"type": "text_annotation_delta", "annotations": [
        {"type": "url_citation", "start_index": 157, "end_index": 166, "title": "", "url": "https://example.com/a"}]}},
    {"event_type": "interaction.completed",
     "interaction": {**STARTED, "status": "completed", "usage": USAGE}},
]


@pytest.fixture
def google(monkeypatch):
    """A stand-in for Google behind the real SDK. ``google.final`` is what GET returns."""
    class Google:
        final = FINISHED
        requests = []

    def answer(request):
        body = json.loads(request.content) if request.content else {}
        Google.requests.append((request.method, request.url.path, body))
        if request.method == "GET":
            return httpx.Response(200, json=Google.final)
        if body.get("stream"):
            stream = "".join(f"event: {e['event_type']}\ndata: {json.dumps(e)}\n\n" for e in EVENTS)
            return httpx.Response(200, content=stream.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=STARTED)

    real_client = genai.Client

    def build(*args, **kwargs):
        options = {**kwargs["http_options"], "client_args": {"transport": httpx.MockTransport(answer)}}
        return real_client(*args, **{**kwargs, "http_options": options})

    Google.requests = []
    monkeypatch.setattr(genai, "Client", build)
    monkeypatch.setattr(dr, "RECONNECT_DELAY", 0)
    monkeypatch.setattr(dr, "STREAM_POLL_INTERVAL", 0)
    return Google


def assert_full_report(result):
    assert result.status == "completed"
    assert result.text == REPORT
    assert QUESTION not in result.text  # the user_input step is not part of the report
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (
        47463, 993, 58628)
    assert result.outputs
    assert result.error is None


def test_default_agent_is_the_one_google_serves(google):
    assert dr.DEFAULT_AGENT == AGENT == dr.DeepResearchConfig().agent
    ask_deep_research(QUESTION, config=KEY, poll_interval=0, resolve_citations=False)
    assert google.requests[0][2]["agent"] == AGENT


def test_polled_research_returns_the_report_and_token_counts(google):
    result = ask_deep_research(QUESTION, config=KEY, poll_interval=0, resolve_citations=False)
    assert_full_report(result)


def test_research_status_returns_the_report(google):
    assert_full_report(get_research_status(ID, config=KEY))


def test_streamed_research_reports_progress_and_returns_the_report(google):
    progress = []
    result = ask_deep_research(QUESTION, config=KEY, stream=True, resolve_citations=False,
                               on_progress=lambda kind, content: progress.append((kind, content)))

    assert progress == [("start", ID), ("thought", THOUGHT), ("text", REPORT)]
    assert_full_report(result)
    # One stream, then one read of the stored interaction for the report.
    assert [(method, path) for method, path, _ in google.requests] == [
        ("POST", "/v1beta/interactions"), ("GET", f"/v1beta/interactions/{ID}")]


def test_stream_generator_yields_events_and_returns_the_report(google):
    events = []
    generator = stream_deep_research(QUESTION, config=KEY)
    try:
        while True:
            events.append(next(generator))
    except StopIteration as finished:
        result = finished.value

    assert events == [("start", ID), ("thought", THOUGHT), ("text", REPORT)]
    assert_full_report(result)


def test_streamed_text_is_kept_when_google_stores_no_report(google):
    google.final = {**STARTED, "status": "completed", "usage": USAGE}
    result = ask_deep_research(QUESTION, config=KEY, stream=True, resolve_citations=False)
    assert result.text == REPORT


@pytest.mark.parametrize("status", ["failed", "cancelled", "budget_exceeded"])
def test_polling_stops_when_google_ends_the_task_without_a_report(google, status):
    """These used to poll until the one hour timeout."""
    google.final = {**STARTED, "status": status}
    with pytest.raises(DeepResearchError) as raised:
        ask_deep_research(QUESTION, config=KEY, poll_interval=0, timeout=5, resolve_citations=False)
    assert raised.value.code == "RESEARCH_FAILED"
    assert len([r for r in google.requests if r[0] == "GET"]) == 1


def test_an_incomplete_task_returns_what_google_wrote(google):
    google.final = {**FINISHED, "status": "incomplete"}
    result = ask_deep_research(QUESTION, config=KEY, poll_interval=0, timeout=5, resolve_citations=False)
    assert (result.status, result.text) == ("incomplete", REPORT)


def test_a_reported_error_list_marks_the_result(google):
    google.final = {**FINISHED, "errors": [{"code": "internal", "message": "boom"}]}
    result = get_research_status(ID, config=KEY)
    assert result.error == "The provider reported a research error."
    assert "boom" not in str(result.to_dict() if hasattr(result, "to_dict") else result.error)
