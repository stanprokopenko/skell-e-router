For developers reviewing `22f0efb` against `fc852bf`. Hold the merge. Both SDK versions can return a truncated report as complete. The new timeout also misses time spent retrying a reconnect.

## Fix before merging

Line numbers refer to `skell_e_router/gemini_deep_research.py`. Reproductions use the HTTP fixture in `tests/test_deep_research_current_sdk.py`, with the installed SDK decoding responses. Both streaming entry points gave the same results on google-genai 2.23.0 and 3.12.0.

1. High, lines 946 to 956. Keep the normal 138 character stream. Return `FINISHED` with only the first 25 characters in its model output. Both methods return those 25 characters as the completed report. The status alone cannot establish that the saved copy is complete. With only the start and closing events and a completed GET containing usage but no steps, both methods also return success with no text. Preserve a whole streamed answer when the saved text is a strict prefix. Raise `REPORT_UNAVAILABLE` with the ID if neither source has a reliable answer. Test both cases. Main returns `STREAM_FAILED` for these current events. The prefix problem remains from round 1.
2. High, lines 810 to 824 and 863 to 877. End the first connection after the start event. Set the router reconnect delay to zero and timeout to 0.2 seconds. Return 429 with `Retry-After: 1` on the resume, then send the remaining events. The SDK sent another GET after the deadline. Both methods took about 1.02 seconds to raise `TIMEOUT`. Repeated 503s took the generator 3.2 seconds and four GETs on 2.23, 7 seconds and five GETs on 3.12. The request timeout does not bound SDK retry waits. Even the router's own sleep can use all the time left and still start a GET. Check the deadline after sleeping and before accepting a closing event. Bound the resume operation including SDK retries, as the final read already does. Main exits on the same current start event without resuming. The separate silent initial connection problem predates this branch.

## Other corrections

- Medium, lines 947 to 953. A stored usage object with only `total_tokens` overwrites the closing event's 47,463 input and 993 output counts with two nulls. Fill gaps field by field. Keep explicit zeros and never add the two snapshots together.
- Medium, lines 935 to 951. Close an output step, disconnect and let the periodic status read return `failed` without text. The result has status `failed` and all 138 characters as its report. Restrict the streamed fallback to report-bearing statuses. I shortened the wait to one reconnect for this check.
- Medium, public documentation lines 1080, 1106 and 1118. Remove the claim that no ID means research never started. The response can be lost after Google accepted the POST. Qualify the promise that progress text arrives once. Send A with an event ID, then B without one. Resume after A with B and C. The callback sees ABBC while the stored answer is ABC.

## What passed

I ran the Deep Research, config, credential error and Gemini API version tests one SDK at a time. All 256 passed on each pairing, google-genai 2.23.0 with LiteLLM 1.100.1 and google-genai 3.12.0 with LiteLLM 1.106.6. Three independent reviewers checked the changes. The extra HTTP probes isolated the router's Deep Research module and supplied the test key and API version locally. No paid calls ran.

The five original reproductions are covered. A failed final read no longer starts another task. A slow final read respects the caller's limit. A stale `in_progress` reply no longer replaces the completed stream, and an incomplete stream keeps its partial text. Permanent stream errors and a rejected resume stop both methods. Replaying a full step no longer doubles the report. The two high findings above concern additional cases.

I accept the revised text rule. A model output before a thought and another after it can be parts of one answer. The fixture produced 138 characters in 2.23's own `output_text` and 174 in 3.12's. The router returned 174 on both. It skips the thought itself and excludes output before the latest user input. Cutting at every thought would lose valid text on 2.x.

The 429 and 503 start tests each sent one POST on all three paths. A simulated connection loss also sent one. A failed start raises `STREAM_FAILED` for streams and `PROVIDER_ERROR` for polling, with the HTTP status when available. I support removing automatic start retries because a duplicate can start another paid task. On a clear rate-limit rejection, back off before an explicit retry. On an ambiguous 503 or lost response, check for an existing task before risking another start. Save the ID as soon as it arrives. Use `get_research_status` for that ID after a timeout, callback failure or disconnect. Stopping the local wait does not cancel the Google job.

I found no runtime caller or test in this repo that requires indefinite reconnection or the old retry fields. The old documentation's automatic retry example has been replaced. No new paid run is needed before merge. Another successful run would not test the failure paths, and the changes to retry policy and text extraction can be verified with the real SDK offline.

## Follow-ups also on main

- A polling GET error at line 621 loses the known ID. A 404 after a successful POST returned only category and status code on both main and the branch. Pass the ID to the error wrapper. Polling unknown states still lasts until timeout.
- Lines 687 and 722 only capture the ID on a start event. A status update followed by an error loses its ID. A lone closing event has an ID too, but the branch attempts to read with no ID and raises `REPORT_UNAVAILABLE` without a handle. Main also loses those IDs. Take them from available lifecycle events.
- A silent first stream can outlast the requested timeout. Progress can repeat after a mid-step reconnect. Dollar costs remain unset.
