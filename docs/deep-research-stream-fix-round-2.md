For developers reviewing `fix/deep-research-sdk3` after review round 1. The code fix is commit `27f7049`, on top of `fc852bf`. Round 1's note is `docs/deep-research-stream-review-2026-12-22.md` on branch `review/dr-fc852bf-2026-12-22` (`git show c94330a`). All code changes are in `skell_e_router/gemini_deep_research.py`.

## What was rebuilt

`ask_deep_research(stream=True)` and `stream_deep_research()` each had their own copy of the stream loop, and the two had drifted. Both now run through three shared pieces:

- `_StreamRun` records what the stream delivered: the id, the last event id, the closing interaction and the text of each step.
- `_research_events` starts the task once, reads the stream and reconnects.
- `_finish_stream` builds the result, reading the stored task once through `_read_stored`.

## The five findings

All five were real. One half of finding 5 is answered differently from what the note asked.

1. **A failed final read started more research.** Confirmed: the read sat inside the `try` of the loop that calls `create`. `create` now runs once per call, before any loop, and nothing after it can reach it. The router's own three create attempts are gone. Tests: `test_a_failed_final_read_never_starts_research_again`, `test_research_is_started_once_when_the_start_fails`, `test_a_failing_progress_callback_stops_the_stream_and_names_the_task`.
2. **The final read had no timeout.** Confirmed. `_read_stored` passes the time left as the request timeout, capped at `FINAL_READ_TIMEOUT` (60 s), and waits for it on a helper thread for no longer than that. The thread is there because google-genai resends a failed read by itself with a backoff, so a request timeout alone overshoots. `duration_seconds` is taken after the read. A stream that keeps sending past the limit raises `TIMEOUT`. `stream_deep_research()` takes `timeout`, 3600 s by default. Tests: `test_the_final_read_is_held_to_the_callers_time_limit`, `test_the_final_read_counts_in_the_duration`, `test_a_stream_that_outlasts_the_time_limit_is_stopped`.
3. **A stale stored reply erased the report.** Confirmed. The stored interaction is used only when its status matches the closing event's. Otherwise the result is built from the closing event, with the streamed report. Token counts fall back to the closing event. `incomplete` now reads the stored task too and keeps the streamed text. Tests: `test_a_stale_stored_reply_does_not_erase_a_finished_report`, `test_token_counts_from_the_stream_survive_a_stored_reply_without_them`, `test_an_incomplete_stream_keeps_its_partial_text`.
4. **The generator reconnected forever.** Confirmed, and the `ask` path did the same until its timeout. Both now stop on a permanent error event (`STREAM_ERROR`), on a resume Google rejects with a 4xx (`PROVIDER_ERROR` with the status), and at the timeout. After every `RECONNECTS_BEFORE_STATUS_READ` (10) reconnects the stored task is read. A finished task is returned. Reconnecting goes on only while Google reports `in_progress` or that read failed for a passing reason. Tests: the six under "Finding 4" in the test file.
5. **A reconnect doubled the report, and planning text leaked.**
   - Doubling: confirmed. Text is kept per step index. A replayed `step.start` resets its step, and text already passed to the caller is not passed again. A step whose text arrived over two connections is marked split, and a split report is never returned from the stream: the stored copy is used, or the call raises `REPORT_UNAVAILABLE` with the id. Tests: `test_a_replayed_report_is_not_doubled`, `test_a_report_cut_by_a_reconnect_needs_the_stored_copy`.
   - Planning text: the cause is confirmed, the requested outcome is not what I built. `fc852bf` joined every `model_output` step, including ones before the question. The note asks for the plan to be left out when the steps are plan, thought, report. google-genai 3.12 defines `output_text` as every `model_output` step after the last `user_input` with thought steps skipped, so on 3.12 `get_research_status` already returns plan and report together for those steps. 2.23 stops at the thought. I applied the 3.12 rule in `_report_text` for every SDK and path. Cutting at a thought would drop the first half of a report the model wrote around a thought, and Google's newer rule says that happens. Tests: `test_the_report_is_the_output_after_the_question`, `test_streamed_steps_give_the_same_report_as_stored_steps`.

## Added beyond the five findings

- **The SDK resent the start request.** google-genai resends a request after a 408, 409, 429 or 5xx reply. One 503 to `create` gave 4 POSTs on 2.23.0 and 5 on 3.12.0. `_get_start_client` builds a client that sends a request once, and all three ways of starting research use it: streamed, generator and polled. Reads keep the SDK's retries. `attempts: 1` alone still left one resend on 2.23.0, so the retryable status list is narrowed to 599, which Google never sends. Test: `test_a_start_google_rejects_is_sent_once`.
- **A raising `on_progress` callback.** The old loops caught it and reconnected. It now stops the stream and raises `CALLBACK_ERROR` with the id, with the caller's error as `__cause__`.

## What changed for callers

- `stream_deep_research()` has a `timeout` argument and can raise `TIMEOUT`, `STREAM_ERROR` and `PROVIDER_ERROR`. It used to swallow these and reconnect.
- A failed start is not retried. `ask_deep_research(stream=True)` used to try `create` three times. The error is `STREAM_FAILED` with the real category and `status_code`; before it carried `reconnect_attempts` and `last_error`. A start rejected with 429 or 5xx fails at once on every path, because the SDK no longer resends it.
- `timeout` now also stops a stream that is still sending, and covers the final read.
- New error codes: `REPORT_UNAVAILABLE` and `CALLBACK_ERROR`. Errors raised after the task has an id carry `details["interaction_id"]`.
- `duration_seconds` includes the final read.
- When the stored read is stale or fails, the result has the streamed text, status and token counts, but `outputs` and `citations` are empty and `raw_interaction` is the closing event's interaction.
- An `incomplete` closing event now causes one read of the stored task.
- Report text follows one rule on all paths. On google-genai 2.x this changes polling and `get_research_status` for a task whose output has text before and after a thought: both parts are returned.
- Progress: `start` is reported once, replayed report text is not repeated, and empty text chunks are not reported.
- Resumed streams and the final read carry a request timeout. Each call builds two SDK clients.
- The console lines about initial retries are gone.

## Known limits, left as they are

- The stream that starts research has no read timeout, so a first connection that goes silent can outlast `timeout`. In `docs/TASKS.md`.
- Thought progress can repeat after a reconnect. Report text can repeat in the progress events when a resume opens in the middle of a step. The result text is unaffected.
- A report that arrived whole on one connection, whose `step.stop` arrived on the next, is treated as split. With no stored copy that raises `REPORT_UNAVAILABLE`.
- An `incomplete` stream with a split report and a stale stored read returns `text=None`.
- `_get_start_client` is checked on google-genai 2.23.0 and 3.12.0 only.

## Evidence

- Each new test fails on `fc852bf` for at least one entry point: 48 of 61 tests in `tests/test_deep_research_current_sdk.py` fail there on google-genai 2.23.0 and 46 on 3.12.0. On the old code the generator has no `timeout` argument, so its variants fail at the call; the `ask` variants fail on the behaviour.
- Full suite at `27f7049`: 2,078 passed on each of LiteLLM 1.100.1, 1.106.6 and 1.114.2, all with google-genai 3.12.0. The Deep Research, credential and config test files, 245 tests, also pass on google-genai 2.23.0 with LiteLLM 1.100.1.
- One real streamed run on google-genai 3.12.0, 2026-12-22, about $0.25: one POST, one GET, status `completed`, 427 characters streamed and returned, 46,601 input and 975 output tokens. It ran before the start client, the report rule and the status reads were added. Those are covered offline with the real SDK behind a mock transport.
- The same finished task read back with `get_research_status` on the final code gives the same 427 characters and token counts on google-genai 2.23.0 and 3.12.0.
