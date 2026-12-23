For developers reviewing `fix/deep-research-sdk3` after review rounds 1 and 2. The fix sits on top of `fc852bf`: round 1 is answered in `27f7049`, round 2 in the commit after `22f0efb`. Round 1's note is `git show c94330a`, round 2's is `git show 264fc80`, both on branch `review/dr-fc852bf-2026-12-22`. All code changes are in `skell_e_router/gemini_deep_research.py`.

## What was rebuilt

`ask_deep_research(stream=True)` and `stream_deep_research()` each had their own copy of the stream loop, and the two had drifted. Both now run through three shared pieces:

- `_StreamRun` records what the stream delivered: the id, the last event id, the closing interaction and the text of each step.
- `_research_events` starts the task once, reads the stream and reconnects. Each connection is a `_BoundedStream`, which opens and reads the stream on a helper thread so that nothing is waited on past the deadline.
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

## Round 2 findings

Both HIGHs and the three other corrections were real. All are fixed.

1. **A saved report replaced a longer streamed one, and no text counted as success.** `_finish_stream` now picks the report in one place.
   - The stream closed and the answer arrived whole: the saved text or the streamed text, whichever is longer. A tie goes to the saved copy.
   - Otherwise the saved text is used, unless it stops partway through what the stream delivered. For that check `_StreamRun` keeps a second copy of each step's text, rebuilt on each reconnect from the last numbered event, which is exact if Google replays what followed that event. It is never returned as the report. It only shows that a saved copy is cut short, and then the call raises `REPORT_UNAVAILABLE`.
   - A `completed` task with no text left, or only white space, raises `REPORT_UNAVAILABLE` with the id. Before, an empty saved copy returned success.
   - A closing event that carries its own text goes through the same choice.
   - Tests: `test_a_shorter_saved_report_does_not_replace_the_streamed_one`, `test_a_longer_saved_report_is_returned`, `test_a_finished_task_with_no_report_anywhere_is_not_a_success`, `test_a_report_cut_by_a_reconnect_is_not_returned_from_a_saved_copy_cut_short`, `test_a_replayed_piece_of_text_does_not_hide_a_saved_copy_cut_short`, `test_a_report_of_only_white_space_is_not_a_success`.
2. **Reconnects outlasted the timeout.** A request timeout cannot bound the SDK's own retries, and a check between events only runs when an event arrives. `_BoundedStream` runs the call that opens a stream and every read of it on a helper thread and hands events over through a queue, waiting no longer than the time left. This covers the first stream as well as resumes, so the silent first connection from round 1's follow-ups is bounded too. The deadline is checked again after the pause between reconnects, and an event that arrives late, a closing event included, is not accepted. A time limit that has already passed starts no research. The reviewer's reproductions with a 0.2 second limit now raise `TIMEOUT` 0.2 seconds after the start request on both SDKs; they took 1.02 seconds with a 429 and `Retry-After: 1`, and 3.2 and 7 seconds with repeated 503s. Tests: `test_a_resume_the_sdk_keeps_retrying_ends_at_the_time_limit`, `test_no_resume_is_sent_once_the_wait_has_used_the_time_limit`, `test_a_stream_that_goes_silent_ends_at_the_time_limit`, `test_a_time_limit_of_zero_starts_no_research`.
3. **Token counts.** `_fill_usage` fills each count the stored task lacks from the closing event. A zero stays, and nothing is added. Test: `test_token_counts_are_filled_field_by_field`.
4. **A failed task got streamed text as its report.** When the stream never closed and the status read says `failed`, `cancelled` or `budget_exceeded`, the result is the stored task as it is. Test: `test_a_failed_task_does_not_get_streamed_text_as_its_report`.
5. **Documentation.** The caller documentation no longer says that an error without an id means nothing started, and it says progress text can repeat after a reconnect. It has a new section on saving the id and reading the task before starting again. The same advice is in `CHANGELOG.md` under Unreleased.

From the reviewer's follow-ups I took one, because the branch's own new error depended on it: the task id now comes from any event that names it, so a status update followed by an error, or a lone closing event, no longer leaves the caller without an id. Tests: `test_the_task_id_is_taken_from_any_event_that_names_it`, `test_a_lone_closing_event_is_read_by_its_id`. The polling follow-ups are in `docs/TASKS.md` and unchanged.

The time limit counts from the moment the clients are built, as on main. Building the two clients and looking up the key happen before it. `_build_client` also touches `client.interactions`, because the SDK builds that part on first use and it took one to two seconds of a small limit.

Before sending this round I had a blind reviewer attack the time limit and the report choice. It found no path past the limit, no second start and no hang. It did find these, all fixed:

- Text from a stream that never reached its closing event counted as a whole report, so a plan could be returned as the report after a drop. Streamed text now counts only after the closing event. Test: `test_text_from_a_stream_that_never_closed_is_not_the_report`.
- A resume that sent `step.start` again and then only the rest of the text made the second half look like a whole step. A restarted step must begin with the text it replaced. Test: `test_a_step_restarted_with_only_its_second_half_is_not_a_whole_report`.
- A limit of infinity crashed the wait on the helper thread after the start was sent. Waits now run in slices of 60 seconds, and request timeouts handed to the SDK are capped at 3600. Test: `test_a_time_limit_without_end_works`.
- Two of my tests passed with their guard removed, because they counted requests at the moment of the raise. They now wait before counting, and both fail with the guards removed.

## Round 3 findings

The note is `git show 4a356c0`. One commit answers it.

- **D3A, high, fixed.** A reconnect cut each step's record of delivered text back to the last numbered event before Google replayed anything. When the resume replayed nothing, the record of 138 characters was down to 10, and a saved copy of 25 passed as complete. `_StreamStep.deliver` now keeps the record across reconnects. A reconnect only moves the place where the next text is expected, a replay of text already held changes nothing, and a replay that disagrees replaces the record from that point. The rule in `_finish_stream` is also simpler and stricter: when the stream cannot vouch for its own text, a saved copy is returned only if it is at least as long as what the stream delivered. The check no longer needs the saved copy to be a prefix. Tests: `test_a_failed_reconnect_does_not_erase_what_the_stream_delivered`, `test_text_from_a_stream_that_never_closed_is_not_the_report`.
- **D3B, medium, fixed.** Blank text is no candidate on either side, so 20 streamed spaces no longer beat a saved `Done`. Test: `test_a_blank_stream_does_not_override_a_saved_report`.
- **D3D, medium, fixed.** `_BoundedStream.__next__` checks the deadline again after the wait wakes and before it hands the event over. Test: `test_an_event_that_is_handed_over_after_the_deadline_is_not_used`.
- **D3C, medium, filed in `docs/TASKS.md`.** A helper thread can outlive the deadline on a start that Google accepted and never answered, and a paused generator lets the queue grow. The caller is released on time in both cases. Bounding the queue means the helper must wait on the consumer, which changes how a stream is abandoned, so it is not a change for a one-commit check.

One wrong refusal is now possible and accepted: a stream that never closed after showing a long plan, when the finished report is shorter than that plan. The call raises `REPORT_UNAVAILABLE` with the id, and `get_research_status` returns the report.

## Added beyond the five findings

- **The SDK resent the start request.** google-genai resends a request after a 408, 409, 429 or 5xx reply. One 503 to `create` gave 4 POSTs on 2.23.0 and 5 on 3.12.0. `_get_start_client` builds a client that sends a request once, and all three ways of starting research use it: streamed, generator and polled. Reads keep the SDK's retries. `attempts: 1` alone still left one resend on 2.23.0, so the retryable status list is narrowed to 599, which Google never sends. Test: `test_a_start_google_rejects_is_sent_once`.
- **A raising `on_progress` callback.** The old loops caught it and reconnected. It now stops the stream and raises `CALLBACK_ERROR` with the id, with the caller's error as `__cause__`.

## What changed for callers

- `stream_deep_research()` has a `timeout` argument and can raise `TIMEOUT`, `STREAM_ERROR` and `PROVIDER_ERROR`. It used to swallow these and reconnect.
- A failed start is not retried. `ask_deep_research(stream=True)` used to try `create` three times. The error is `STREAM_FAILED` with the real category and `status_code`; before it carried `reconnect_attempts` and `last_error`. A start rejected with 429 or 5xx fails at once on every path, because the SDK no longer resends it.
- `timeout` is a ceiling on the whole wait: a stream that is still sending, a silent stream, the SDK's retries, the pauses between reconnects and the final read. A closing event that arrives after it is not accepted. A limit of zero starts no research.
- A `completed` task with no report text raises `REPORT_UNAVAILABLE`. It used to return `text=None`.
- The report is the longer of the saved text and the text streamed whole.
- Each stream is read on a daemon helper thread. A thread left behind at the deadline ends when its request does.
- New error codes: `REPORT_UNAVAILABLE` and `CALLBACK_ERROR`. Errors raised after the task has an id carry `details["interaction_id"]`.
- `duration_seconds` includes the final read.
- When the stored read is stale or fails, the result has the streamed text, status and token counts, but `outputs` and `citations` are empty and `raw_interaction` is the closing event's interaction.
- An `incomplete` closing event now causes one read of the stored task.
- Report text follows one rule on all paths. On google-genai 2.x this changes polling and `get_research_status` for a task whose output has text before and after a thought: both parts are returned.
- Progress: `start` is reported once, replayed report text is not repeated, and empty text chunks are not reported.
- Resumed streams and the final read carry a request timeout. Each call builds two SDK clients.
- The console lines about initial retries are gone.

## Known limits, left as they are

- The request that starts research has no request timeout. The caller is released at the deadline, but if the limit passes while that request is in flight the error has no id and Google may still have started the task. In `docs/TASKS.md`.
- Thought progress can repeat after a reconnect. Report text can repeat in the progress events when a resume opens in the middle of a step. The result text is unaffected. Dropping the repeat would mean trusting Google's replay rule, and guessing it wrong would drop new text instead.
- A report that arrived whole on one connection, whose `step.stop` arrived on the next, is treated as split. With no stored copy that raises `REPORT_UNAVAILABLE`.
- An `incomplete` stream with a split report and a stale stored read returns `text=None`.
- After the deadline, a helper thread that is still inside an SDK call can send the SDK's remaining retries of a read. The caller is not held, and no start is ever among them.
- `ask_deep_research` resolves citation links after the research returns, outside the time limit. Older code, in `docs/TASKS.md`.
- `_get_start_client` is checked on google-genai 2.23.0 and 3.12.0 only.

## Evidence

- Round 1: each new test fails on `fc852bf` for at least one entry point, 48 of 61 on google-genai 2.23.0 and 46 on 3.12.0. On that code the generator has no `timeout` argument, so its variants fail at the call; the `ask` variants fail on the behaviour.
- Round 3: 9 of the 17 tests added or changed since `d15b745` fail on `d15b745`, on google-genai 2.23.0 and on 3.12.0. The other 8 are guards.
- Round 2: 34 of the 44 tests added since `22f0efb` fail on `22f0efb`, on google-genai 2.23.0 and on 3.12.0. The other 10 are guards that passed before and must keep passing.
- The round 2 reviewer's reproductions, with its numbers, against the fix on both SDKs: the 25 character saved copy returns all 138 characters; the empty saved copy raises `REPORT_UNAVAILABLE` with the id; a 0.2 second limit with a 429 and `Retry-After: 1`, and with repeated 503s, raises `TIMEOUT` 0.2 seconds after the start request. Script and logs: `.agent-scratch/2026-12-22-deep-research-round-2/round3/` in the main checkout.
- Full suite at `275195a`: 2,124 passed on each of LiteLLM 1.100.1, 1.106.6 and 1.114.2, all with google-genai 3.12.0.
- The Deep Research, credential, config and API version test files, 302 tests, pass on google-genai 2.23.0 with LiteLLM 1.100.1 and on 3.12.0 with 1.106.6.
- One real streamed run on google-genai 3.12.0, 2026-12-22, about $0.25, at the round 1 fix: one POST, one GET, status `completed`, 427 characters streamed and returned, 46,601 input and 975 output tokens. The round 2 reviewer asked for no further paid run.
