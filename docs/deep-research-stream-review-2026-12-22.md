For developers reviewing `fc852bf06` against `1db59d3`. Hold the merge. The new default and normal report parsing work on both SDKs. A second lookup can still lose a finished report, block the caller or start another paid job.

## What I ran

The 117 tests in `test_deep_research.py`, `test_deep_research_current_sdk.py`, `test_gemini_api_version.py` and `test_litellm_versions_script.py` passed on each pair of google-genai and LiteLLM versions, 2.23.0 with 1.100.1 and 3.12.0 with 1.106.6. The new tests replace the HTTP transport. The installed SDK decodes the responses and the router parses them.

I replayed the fixture in `tests/test_deep_research_current_sdk.py` with the changes below through the public router methods. Both SDK versions gave the same results. All requests stayed offline. Normal streaming made one POST and one GET. The 138 character report came back with 47,463 input, 993 output and 58,628 total tokens, including thought and tool tokens. Polling returned the same counts. The diff changes no other provider's runtime code.

## Fix before merging

All line numbers refer to `skell_e_router/gemini_deep_research.py` at `fc852bf06`.

1. High, lines 298, 730 to 769 and 838 to 842. The final GET runs inside the loop that starts research. Injecting `TypeError("'NoneType' object is not iterable")` at the GET transport triggered three POSTs for one query. This is a fault injection, not evidence of a real charge. A 404 made `ask_deep_research` send a second GET and raise `PROVIDER_ERROR`. The generator raised after one GET. Both had already delivered the full text. Keep finalization outside the create retry loop. After receiving an ID, never create another job to recover a read.
2. High, lines 298, 731 and 1185. Both SDKs sent the GET with all four HTTP timeout fields set to `None`. With a 70 ms caller limit, a 150 ms GET still succeeded. The reported duration excluded the GET. Bound the request by the remaining time, give the generator a finite limit and count the read in elapsed time.
3. High, lines 294 to 301. Return `STARTED` for GET after the full `EVENTS` stream. Both methods returned `in_progress` with no report or usage. Return `FINISHED` without usage and the 58,628 tokens in the closing event disappear. Preserve the terminal status and counts. Use a verified complete report if available. On a stale or failed read, return reliable streamed data or a controlled error with the interaction ID if completeness is uncertain. For an `incomplete` closing status both paths dropped all 138 characters without a GET. Keep partial text labeled incomplete, as polling does.
4. High, lines 1118 to 1179. Send `interaction.created`, then an error, then 404 on every resume. The generator ignored the error and kept yielding `reconnecting`. I stopped after five such events. The loop has no deadline or exit on permanent failure. On main the same current event sequence raised `STREAM_FAILED` with no resume. Handling the new start event makes the old loop reachable on today's stream. Stop on permanent errors and bound transient retries.
5. Medium, lines 260, 300, 657 and 1131. Drop the connection just before completion, replay from the last event ID on the thought, then return a completed GET with usage and no steps. Both methods returned 276 characters, the 138 character report twice. A closing payload with a planning output, a thought and the report also prepended the plan to the report. Track which output and which events belong to the final answer. If replay leaves gaps or overlaps that cannot be resolved, require a trustworthy saved report before declaring success.

## Existing issues on main

Unknown polling statuses still fall through to sleep at line 604. Three unknown responses followed by failure produced four GETs on both revisions. Only continue for states that can progress on their own. Return a controlled error or explicit status for the rest.

The cost fields remain empty. The router copies token counts without calculating dollars. Keep unavailable cost distinct from zero and update the public documentation, which still says usage is unavailable.
