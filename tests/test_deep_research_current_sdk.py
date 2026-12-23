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
import time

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


def sse(events):
    stream = "".join(f"event: {e['event_type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, content=stream.encode(), headers={"content-type": "text/event-stream"})


@pytest.fixture
def google(monkeypatch):
    """A stand-in for Google behind the real SDK.

    ``final`` is what a plain GET returns, ``events`` what the POST streams,
    ``start`` what the POST returns without streaming and ``resumes`` what each
    resumed stream sends, in order; the last one repeats.
    A list is a stream of events and a dict a JSON reply. An exception is
    raised in the transport, and a function is called for its reply.
    """
    class Google:
        final = FINISHED
        events = EVENTS
        start = STARTED
        resumes = [[]]
        requests = []
        seen = []
        times = []  # when each request arrived

    def reply(item):
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item()
        if isinstance(item, httpx.Response):
            return item
        return sse(item) if isinstance(item, list) else httpx.Response(200, json=item)

    def answer(request):
        body = json.loads(request.content) if request.content else {}
        Google.requests.append((request.method, request.url.path, body))
        Google.seen.append(request)
        Google.times.append(time.monotonic())
        if request.method == "GET":
            if request.url.params.get("stream") == "true":
                resumes = Google.resumes
                return reply(resumes.pop(0) if len(resumes) > 1 else resumes[0])
            return reply(Google.final)
        return reply(Google.events if body.get("stream") else Google.start)

    real_client = genai.Client

    def build(*args, **kwargs):
        options = {**kwargs["http_options"], "client_args": {"transport": httpx.MockTransport(answer)}}
        return real_client(*args, **{**kwargs, "http_options": options})

    Google.requests, Google.seen, Google.times, Google.resumes = [], [], [], [[]]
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


# Review round 1, 2026-12-22. Each test below failed on fc852bf for at least one
# of the two streaming entry points, on google-genai 2.23.0 and 3.12.0.

BOTH = pytest.mark.parametrize("entry", ["ask", "generator"])
THOUGHT_EVENT_ID = "v1_MF90aG91Z2h0XzI4"
PLAN = "I will read the NASA mission page.\n\n"
COMPLETED = {"event_type": "interaction.completed", "interaction": {**STARTED, "status": "completed", "usage": USAGE}}
RETRYABLE_ERROR = {"event_type": "error", "error": {"code": "gateway_timeout", "message": "deadline expired"}}
PERMANENT_ERROR = {"event_type": "error", "error": {"code": "invalid_argument", "message": "bad request"}}


def not_found():
    return httpx.Response(404, json={"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}})


def unavailable():
    return httpx.Response(503, json={"error": {"code": 503, "message": "unavailable", "status": "UNAVAILABLE"}})


class Trickle(httpx.SyncByteStream):
    """A stream body that waits after each event: ``pause`` seconds, or one wait per event from a list."""

    def __init__(self, events, pause):
        self.events = events
        self.pauses = pause if isinstance(pause, list) else [pause] * len(events)

    def __iter__(self):
        for event, pause in zip(self.events, self.pauses):
            yield f"event: {event['event_type']}\ndata: {json.dumps(event)}\n\n".encode()
            time.sleep(pause)


def trickle(events, pause):
    return lambda: httpx.Response(200, stream=Trickle(events, pause), headers={"content-type": "text/event-stream"})


def text_delta(index, text, **extra):
    return {"event_type": "step.delta", "index": index, "delta": {"type": "text", "text": text}, **extra}


def run_stream(entry, timeout=20):
    """Run one streamed research through a public entry point. Returns (result, events)."""
    events = []
    if entry == "ask":
        result = ask_deep_research(QUESTION, config=KEY, stream=True, resolve_citations=False, timeout=timeout,
                                   on_progress=lambda kind, content: events.append((kind, content)))
        return result, events
    generator = stream_deep_research(QUESTION, config=KEY, timeout=timeout)
    while True:
        try:
            events.append(next(generator))
        except StopIteration as finished:
            return finished.value, events


def failed_stream(entry, timeout=20):
    with pytest.raises(DeepResearchError) as raised:
        run_stream(entry, timeout)
    return raised.value


def count(google, kind):
    """Requests of one kind: "start" (POST), "resume" (GET of the stream) or "read" (plain GET)."""
    kinds = ["start" if r.method == "POST" else "resume" if r.url.params.get("stream") == "true" else "read"
             for r in google.seen]
    return kinds.count(kind)


# Finding 1: the final read ran inside the loop that starts research.

@BOTH
@pytest.mark.parametrize("failure", ["type_error", "not_found"])
def test_a_failed_final_read_never_starts_research_again(google, entry, failure):
    """A TypeError from the final read started three research tasks for one question."""
    google.final = TypeError("'NoneType' object is not iterable") if failure == "type_error" else not_found
    result, _ = run_stream(entry)
    assert (count(google, "start"), count(google, "read")) == (1, 1)
    assert (result.status, result.text, result.id) == ("completed", REPORT, ID)
    assert result.usage.total_tokens == 58628


@BOTH
def test_research_is_started_once_when_the_start_fails(google, entry):
    google.events = TypeError("'NoneType' object is not iterable")
    assert failed_stream(entry).code == "STREAM_FAILED"
    assert len(google.requests) == 1


def test_a_failing_progress_callback_stops_the_stream_and_names_the_task(google):
    """The old loops caught the caller's error and reconnected until the timeout."""
    def explode(kind, content):
        raise RuntimeError("caller bug")

    with pytest.raises(DeepResearchError) as raised:
        ask_deep_research(QUESTION, config=KEY, stream=True, resolve_citations=False, timeout=3, on_progress=explode)
    error = raised.value
    assert (error.code, error.details["interaction_id"]) == ("CALLBACK_ERROR", ID)
    assert isinstance(error.__cause__, RuntimeError)
    assert len(google.requests) == 1


@pytest.mark.parametrize("entry", ["ask", "generator", "poll"])
def test_a_start_google_rejects_is_sent_once(google, entry):
    """google-genai resends a request after a 5xx reply by itself: 4 POSTs on 2.23.0, 5 on 3.12.0.

    Google may have accepted the task before the error reply, so each resend
    could be another paid task.
    """
    google.events = google.start = unavailable
    with pytest.raises(DeepResearchError) as raised:
        if entry == "poll":
            ask_deep_research(QUESTION, config=KEY, poll_interval=0, timeout=5, resolve_citations=False)
        else:
            run_stream(entry, timeout=5)
    assert raised.value.details["status_code"] == 503
    assert len(google.requests) == 1


# Finding 2: the final read had no timeout and was left out of the duration.

@BOTH
def test_the_final_read_is_held_to_the_callers_time_limit(google, entry):
    def slow():
        time.sleep(4)
        return httpx.Response(200, json=FINISHED)

    google.final = slow
    result, _ = run_stream(entry, timeout=1)
    waited = time.monotonic() - google.times[0]  # from the request that started the research

    limits = google.seen[-1].extensions["timeout"]
    assert all(limit is not None and 0 < limit <= 1 for limit in limits.values())
    assert waited < 3
    # The stream had already delivered the whole report, so it is not lost.
    assert (result.status, result.text) == ("completed", REPORT)
    assert result.duration_seconds >= 0.9


@BOTH
def test_the_final_read_counts_in_the_duration(google, entry):
    def slow():
        time.sleep(0.5)
        return httpx.Response(200, json=FINISHED)

    google.final = slow
    result, _ = run_stream(entry)
    assert_full_report(result)
    assert result.duration_seconds >= 0.5


@BOTH
def test_a_stream_that_outlasts_the_time_limit_is_stopped(google, entry):
    events = [EVENTS[0], EVENTS[2]] + [EVENTS[3]] * 40  # a thought every 0.1 s for 4 s, never a closing event
    google.events = trickle(events, 0.1)
    error = failed_stream(entry, timeout=0.5)
    assert (error.code, error.details["interaction_id"]) == ("TIMEOUT", ID)
    assert time.monotonic() - google.times[0] < 3
    assert len(google.requests) == 1


# Finding 3: a stale or thin stored reply erased what the stream delivered.

@BOTH
def test_a_stale_stored_reply_does_not_erase_a_finished_report(google, entry):
    google.final = STARTED
    result, _ = run_stream(entry)
    assert (result.status, result.text, result.id) == ("completed", REPORT, ID)
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (
        47463, 993, 58628)


@BOTH
def test_token_counts_from_the_stream_survive_a_stored_reply_without_them(google, entry):
    google.final = {key: value for key, value in FINISHED.items() if key != "usage"}
    result, _ = run_stream(entry)
    assert_full_report(result)


@BOTH
@pytest.mark.parametrize("stored", ["stale", "incomplete"])
def test_an_incomplete_stream_keeps_its_partial_text(google, entry, stored):
    closing = {"event_type": "interaction.completed", "interaction": {**STARTED, "status": "incomplete", "usage": USAGE}}
    google.events = EVENTS[:-1] + [closing]
    google.final = STARTED if stored == "stale" else {**FINISHED, "status": "incomplete"}
    result, _ = run_stream(entry)
    assert (result.status, result.text) == ("incomplete", REPORT)
    assert result.usage.total_tokens == 58628


# Finding 4: the stream reconnected forever after a permanent error.

@BOTH
def test_a_permanent_stream_error_stops_the_stream(google, entry):
    google.events = [EVENTS[0], PERMANENT_ERROR]
    google.resumes = [not_found]
    error = failed_stream(entry, timeout=3)
    assert (error.code, error.details["interaction_id"]) == ("STREAM_ERROR", ID)
    assert len(google.requests) == 1


@BOTH
def test_a_resume_google_rejects_stops_the_stream(google, entry):
    google.events = [EVENTS[0], RETRYABLE_ERROR]
    google.resumes = [not_found]
    error = failed_stream(entry, timeout=3)
    assert (error.code, error.details["status_code"], error.details["interaction_id"]) == (
        "PROVIDER_ERROR", 404, ID)
    assert (count(google, "start"), count(google, "resume"), count(google, "read")) == (1, 1, 0)


@BOTH
def test_reconnecting_ends_when_google_rejects_the_status_read(google, entry):
    google.events = [EVENTS[0], RETRYABLE_ERROR]
    google.final = not_found
    error = failed_stream(entry, timeout=10)
    assert (error.code, error.details["interaction_id"], error.details["status_code"]) == ("STREAM_FAILED", ID, 404)
    assert (count(google, "start"), count(google, "resume"), count(google, "read")) == (
        1, dr.RECONNECTS_BEFORE_STATUS_READ, 1)


@BOTH
@pytest.mark.parametrize("resume", ["nothing", "an error event"])
def test_a_finished_task_is_read_when_its_stream_cannot_be_resumed(google, entry, resume):
    google.events = [EVENTS[0], RETRYABLE_ERROR]
    google.resumes = [[] if resume == "nothing" else [RETRYABLE_ERROR]]
    result, _ = run_stream(entry, timeout=10)
    assert_full_report(result)
    assert (count(google, "start"), count(google, "resume"), count(google, "read")) == (
        1, dr.RECONNECTS_BEFORE_STATUS_READ, 1)


@BOTH
def test_a_passing_fault_on_the_status_read_does_not_drop_the_task(google, entry):
    faults = [httpx.ConnectError("network down")]

    def status():
        if faults:
            raise faults.pop()
        return httpx.Response(200, json=FINISHED)

    google.events = [EVENTS[0], RETRYABLE_ERROR]
    google.final = status
    result, _ = run_stream(entry, timeout=20)
    assert_full_report(result)
    assert (count(google, "start"), count(google, "resume"), count(google, "read")) == (
        1, 2 * dr.RECONNECTS_BEFORE_STATUS_READ, 2)


@BOTH
def test_reconnecting_to_a_running_task_stops_at_the_time_limit(google, entry, monkeypatch):
    monkeypatch.setattr(dr, "RECONNECT_DELAY", 0.01)
    monkeypatch.setattr(dr, "STREAM_POLL_INTERVAL", 0.01)
    google.events = [EVENTS[0], RETRYABLE_ERROR]
    google.final = STARTED  # Google reports the task as running, so the router keeps trying
    error = failed_stream(entry, timeout=1)
    assert (error.code, error.details["interaction_id"]) == ("TIMEOUT", ID)
    assert count(google, "start") == 1
    assert count(google, "resume") > dr.RECONNECTS_BEFORE_STATUS_READ
    assert count(google, "read") >= 1


# Finding 5: a reconnect doubled the report, and planning text joined it.

@BOTH
def test_a_replayed_report_is_not_doubled(google, entry):
    """The connection drops just before the closing event and resumes from the thought."""
    google.events = EVENTS[:7]  # through the report's text
    google.resumes = [EVENTS[4:]]  # Google replays everything after the thought
    google.final = {**STARTED, "status": "completed", "usage": USAGE}  # no steps stored
    result, events = run_stream(entry)

    assert result.text == REPORT
    assert [content for kind, content in events if kind == "text"] == [REPORT]
    assert [content for kind, content in events if kind == "start"] == [ID]
    resume = next(r for r in google.seen if r.url.params.get("stream") == "true")
    assert resume.url.params["last_event_id"] == THOUGHT_EVENT_ID
    assert count(google, "start") == 1


def step(kind, text):
    if kind == "thought":
        return {"type": "thought", "signature": "", "summary": [{"type": "text", "text": text}]}
    return {"type": kind, "content": [{"type": "text", "text": text}]}


@pytest.mark.parametrize("entry", ["ask", "generator", "poll", "status"])
def test_the_report_is_the_output_after_the_question(google, entry):
    """One rule for every path and SDK: the one google-genai 3.12 uses for output_text.

    Text the model wrote before and after a thought is one answer. Output from
    before the question is not part of it. fc852bf joined every model_output
    step in a stream event, and google-genai 2.x drops the part before the thought.
    """
    steps = [step("model_output", "An earlier answer."), step("user_input", QUESTION),
             step("model_output", PLAN), step("thought", THOUGHT), step("model_output", REPORT)]
    google.final = {**FINISHED, "steps": steps}
    closing = {"event_type": "interaction.completed",
               "interaction": {**STARTED, "status": "completed", "usage": USAGE, "steps": steps}}
    google.events = EVENTS[:-1] + [closing]
    if entry == "status":
        result = get_research_status(ID, config=KEY)
    elif entry == "poll":
        result = ask_deep_research(QUESTION, config=KEY, poll_interval=0, resolve_citations=False)
    else:
        result, _ = run_stream(entry)
    assert result.text == PLAN + REPORT


@BOTH
def test_streamed_steps_give_the_same_report_as_stored_steps(google, entry):
    google.events = [
        EVENTS[0],
        {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
        text_delta(0, PLAN),
        {"event_type": "step.stop", "index": 0},
        {"event_type": "step.start", "index": 1, "step": {"type": "thought"}},
        EVENTS[3] | {"index": 1},
        {"event_type": "step.stop", "index": 1},
        {"event_type": "step.start", "index": 2, "step": {"type": "model_output"}},
        text_delta(2, REPORT),
        {"event_type": "step.stop", "index": 2},
        COMPLETED,
    ]
    google.final = STARTED  # the stored copy is stale, so the streamed steps decide
    result, _ = run_stream(entry)
    assert result.text == PLAN + REPORT


@BOTH
@pytest.mark.parametrize("stored_report", [True, False])
def test_a_report_cut_by_a_reconnect_needs_the_stored_copy(google, entry, stored_report):
    """Half the report arrives, the connection drops, and the rest arrives on a resume."""
    half = len(REPORT) // 2
    google.events = EVENTS[:6] + [text_delta(1, REPORT[:half], event_id="v1_bWlk")]
    google.resumes = [[text_delta(1, REPORT[half:]), {"event_type": "step.stop", "index": 1}, COMPLETED]]
    if stored_report:
        result, _ = run_stream(entry)
        assert_full_report(result)
    else:
        google.final = STARTED
        error = failed_stream(entry)
        assert (error.code, error.details["interaction_id"]) == ("REPORT_UNAVAILABLE", ID)
    assert count(google, "start") == 1


# Review round 2, 2026-12-22. Each test below failed on 22f0efb on google-genai
# 2.23.0 and 3.12.0, except where it says it is a guard.

def stored_report(text):
    return {**FINISHED, "steps": FINISHED["steps"][:2] + [step("model_output", text)]}


# Finding 1: a saved report replaced a longer streamed one, and no text counted as success.

@BOTH
def test_a_shorter_saved_report_does_not_replace_the_streamed_one(google, entry):
    google.final = stored_report(REPORT[:25])
    result, _ = run_stream(entry)
    assert_full_report(result)


@BOTH
def test_a_longer_saved_report_is_returned(google, entry):
    """Guard: the stored task stays the source when it holds more than the stream delivered."""
    longer = REPORT + "\n**Sources:**\n1. nasa.gov\n"
    google.final = stored_report(longer)
    result, _ = run_stream(entry)
    assert result.text == longer


@BOTH
def test_a_finished_task_with_no_report_anywhere_is_not_a_success(google, entry):
    google.events = [EVENTS[0], COMPLETED]
    google.final = {**STARTED, "status": "completed", "usage": USAGE}
    error = failed_stream(entry)
    assert (error.code, error.details["interaction_id"]) == ("REPORT_UNAVAILABLE", ID)


@BOTH
def test_token_counts_are_filled_field_by_field(google, entry):
    google.final = {**FINISHED, "usage": {"total_tokens": 60000}}
    result, _ = run_stream(entry)
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (
        47463, 993, 60000)


@BOTH
def test_a_failed_task_does_not_get_streamed_text_as_its_report(google, entry, monkeypatch):
    monkeypatch.setattr(dr, "RECONNECTS_BEFORE_STATUS_READ", 1)
    google.events = EVENTS[:7] + [{"event_type": "step.stop", "index": 1}]  # the report step ends, then the line drops
    google.final = {**STARTED, "status": "failed"}
    result, _ = run_stream(entry)
    assert (result.status, result.text) == ("failed", None)


@BOTH
def test_the_task_id_is_taken_from_any_event_that_names_it(google, entry):
    google.events = [EVENTS[1], PERMANENT_ERROR]  # a status update and no start event
    error = failed_stream(entry, timeout=3)
    assert (error.code, error.details["interaction_id"]) == ("STREAM_ERROR", ID)


@BOTH
def test_a_lone_closing_event_is_read_by_its_id(google, entry):
    google.events = [COMPLETED]
    result, events = run_stream(entry)
    assert_full_report(result)
    assert ("start", ID) in events
    assert google.seen[-1].url.path.endswith(ID)


HALF = len(REPORT) // 2


@BOTH
@pytest.mark.parametrize("saved", ["cut short", "nothing"])
def test_a_report_cut_by_a_reconnect_is_not_returned_from_a_saved_copy_cut_short(google, entry, saved):
    """All 138 characters arrive over two connections, and the saved copy holds the first 25."""
    google.events = EVENTS[:6] + [text_delta(1, REPORT[:HALF], event_id="v1_bWlk")]
    google.resumes = [[text_delta(1, REPORT[HALF:]), {"event_type": "step.stop", "index": 1}, COMPLETED]]
    google.final = stored_report(REPORT[:25]) if saved == "cut short" else {**STARTED, "status": "completed"}
    error = failed_stream(entry)
    assert (error.code, error.details["interaction_id"]) == ("REPORT_UNAVAILABLE", ID)


@BOTH
@pytest.mark.parametrize("saved", ["ABC", "AB"])
def test_a_replayed_piece_of_text_does_not_hide_a_saved_copy_cut_short(google, entry, saved):
    """A arrives numbered, then B. The resume replays B and adds C, so the stream reads ABBC."""
    google.events = EVENTS[:6] + [text_delta(1, "A", event_id="v1_QQ=="), text_delta(1, "B")]
    google.resumes = [[text_delta(1, "B"), text_delta(1, "C"), {"event_type": "step.stop", "index": 1}, COMPLETED]]
    google.final = stored_report(saved)
    if saved == "ABC":
        result, _ = run_stream(entry)
        assert result.text == "ABC"
    else:
        assert failed_stream(entry).code == "REPORT_UNAVAILABLE"


@BOTH
def test_a_step_restarted_with_only_its_second_half_is_not_a_whole_report(google, entry):
    google.events = EVENTS[:6] + [text_delta(1, REPORT[:HALF], event_id="v1_bWlk")]
    google.resumes = [[EVENTS[5], text_delta(1, REPORT[HALF:]), {"event_type": "step.stop", "index": 1}, COMPLETED]]
    google.final = STARTED
    error = failed_stream(entry)
    assert (error.code, error.details["interaction_id"]) == ("REPORT_UNAVAILABLE", ID)


@BOTH
@pytest.mark.parametrize("saved", ["no report", "shorter than the plan", "the whole report"])
def test_text_from_a_stream_that_never_closed_is_not_the_report(google, entry, saved, monkeypatch):
    """The plan arrives whole, a thought starts and the line drops. The status read says completed."""
    monkeypatch.setattr(dr, "RECONNECTS_BEFORE_STATUS_READ", 1)
    google.events = EVENTS[:5] + [
        {"event_type": "step.start", "index": 1, "step": {"type": "model_output"}}, text_delta(1, PLAN),
        {"event_type": "step.stop", "index": 1}, {"event_type": "step.start", "index": 2, "step": {"type": "thought"}}]
    if saved == "the whole report":
        google.final = FINISHED
        result, _ = run_stream(entry)
        assert_full_report(result)
        return
    google.final = ({**STARTED, "status": "completed", "usage": USAGE} if saved == "no report"
                    else stored_report(REPORT[:25]))
    error = failed_stream(entry)
    assert (error.code, error.details["interaction_id"]) == ("REPORT_UNAVAILABLE", ID)


@BOTH
def test_a_report_of_only_white_space_is_not_a_success(google, entry):
    google.events = EVENTS[:6] + [text_delta(1, " \n"), {"event_type": "step.stop", "index": 1}, COMPLETED]
    google.final = {**STARTED, "status": "completed", "usage": USAGE}
    assert failed_stream(entry).code == "REPORT_UNAVAILABLE"


# Finding 2: the time limit did not cover the SDK's own retries, the router's wait or a silent stream.

def too_many_requests():
    return httpx.Response(429, headers={"retry-after": "5"},
                          json={"error": {"code": 429, "message": "slow down", "status": "RESOURCE_EXHAUSTED"}})


def assert_timed_out_on_time(google, error, limit):
    assert (error.code, error.details["interaction_id"]) == ("TIMEOUT", ID)
    assert time.monotonic() - google.times[0] < limit + 1.0  # counted from the request that started the research


@BOTH
@pytest.mark.parametrize("reply", ["429 with Retry-After", "503 every time"])
def test_a_resume_the_sdk_keeps_retrying_ends_at_the_time_limit(google, entry, reply):
    google.events = [EVENTS[0]]
    google.resumes = [too_many_requests, EVENTS[1:]] if reply == "429 with Retry-After" else [unavailable]
    assert_timed_out_on_time(google, failed_stream(entry, timeout=1), 1)


@BOTH
def test_no_resume_is_sent_once_the_wait_has_used_the_time_limit(google, entry, monkeypatch):
    monkeypatch.setattr(dr, "RECONNECT_DELAY", 30)
    monkeypatch.setattr(dr, "STREAM_POLL_INTERVAL", 30)
    google.events = [EVENTS[0]]
    assert_timed_out_on_time(google, failed_stream(entry, timeout=0.5), 0.5)
    time.sleep(1.5)  # a resume started on a helper thread would have arrived by now
    assert count(google, "resume") == 0


@BOTH
def test_a_slow_status_read_ends_at_the_time_limit(google, entry, monkeypatch):
    monkeypatch.setattr(dr, "RECONNECTS_BEFORE_STATUS_READ", 1)

    def slow():
        time.sleep(4)
        return httpx.Response(200, json=STARTED)

    google.events = [EVENTS[0], RETRYABLE_ERROR]
    google.final = slow
    assert_timed_out_on_time(google, failed_stream(entry, timeout=1), 1)


@BOTH
def test_a_time_limit_without_end_works(google, entry):
    """The wait on the helper thread raised OverflowError for a limit of infinity, after the start was sent."""
    google.events = EVENTS[:7]
    google.resumes = [EVENTS[4:]]
    result, _ = run_stream(entry, timeout=float("inf"))
    assert_full_report(result)
    assert count(google, "start") == 1


@BOTH
@pytest.mark.parametrize("silent", ["first stream", "resumed stream"])
def test_a_stream_that_goes_silent_ends_at_the_time_limit(google, entry, silent):
    """The rest of the stream, closing event included, arrives 4 seconds late and is not accepted."""
    late = trickle(EVENTS, [4] + [0] * (len(EVENTS) - 1))
    if silent == "first stream":
        google.events = late
    else:
        google.events = [EVENTS[0]]
        google.resumes = [late]
    assert_timed_out_on_time(google, failed_stream(entry, timeout=1), 1)


@BOTH
def test_a_time_limit_of_zero_starts_no_research(google, entry):
    with pytest.raises(DeepResearchError) as raised:
        run_stream(entry, timeout=0)
    assert raised.value.code == "TIMEOUT"
    time.sleep(2.5)  # a start sent from a helper thread would have arrived by now
    assert google.requests == []


# Review round 3, 2026-12-22. Each test below failed on d15b745 on google-genai
# 2.23.0 and 3.12.0, except the "whole" variants, which guard the saved copy.

@BOTH
@pytest.mark.parametrize("resume", ["nothing", "only the closing event"])
@pytest.mark.parametrize("saved", ["cut short", "whole"])
def test_a_failed_reconnect_does_not_erase_what_the_stream_delivered(google, entry, resume, saved):
    """Ten numbered characters, then the other 128, then the line drops before the closing event.

    The resume replays nothing. d15b745 forgot the 128 at the reconnect, so a
    saved copy of 25 characters came back as the completed report.
    """
    google.events = EVENTS[:6] + [text_delta(1, REPORT[:10], event_id="v1_dGVu"), text_delta(1, REPORT[10:])]
    google.resumes = [[] if resume == "nothing" else [COMPLETED]]
    google.final = stored_report(REPORT[:25]) if saved == "cut short" else FINISHED
    if saved == "whole":
        result, _ = run_stream(entry)
        assert_full_report(result)
    else:
        error = failed_stream(entry)
        assert (error.code, error.details["interaction_id"]) == ("REPORT_UNAVAILABLE", ID)
    assert count(google, "start") == 1


@BOTH
def test_a_blank_stream_does_not_override_a_saved_report(google, entry):
    google.events = EVENTS[:6] + [text_delta(1, " " * 20), {"event_type": "step.stop", "index": 1}, COMPLETED]
    google.final = stored_report("Done")
    result, _ = run_stream(entry)
    assert result.text == "Done"


def test_an_event_that_is_handed_over_after_the_deadline_is_not_used():
    """The wait can wake late. The deadline is checked again before the event is used."""
    stream = dr._BoundedStream(lambda: iter(()), time.time() + 0.2)

    def wake_late(timeout=None):
        time.sleep(0.4)
        return ("event", "a closing event")

    stream._events.get = wake_late
    assert list(stream) == []
    assert stream.timed_out
