For developers checking `d15b745..4fb8fe6`. Hold the merge. A second replay can still turn 138 characters into 25 without an error. The deadline fix also drops a job ID in one timing case.

## D3A remains open, high

The original empty resume and closing-only resume cases now raise `REPORT_UNAVAILABLE` with the ID when the saved copy is short. With two replays of the same step, both public streaming methods still return `completed` with only the first 25 characters. I reproduced this on google-genai 2.23.0 and 3.12.0.

Use the existing HTTP fixture in `tests/test_deep_research_current_sdk.py`. The first connection delivers the whole report without closing. The next two repeat the start of the same step and send matching prefixes.

```python
google.events = EVENTS[:7]
google.resumes = [
    [EVENTS[5], text_delta(1, REPORT[:12])],
    [EVENTS[5], text_delta(1, REPORT[:25]), {"event_type": "step.stop", "index": 1}, COMPLETED],
]
google.final = stored_report(REPORT[:25])
error = failed_stream(entry)
assert (error.code, error.details["interaction_id"]) == ("REPORT_UNAVAILABLE", ID)
```

The caller saw 138 characters of progress. The router sent one POST, two resume GETs and a final GET. The same truncation occurred with a stale `STARTED` response instead of the saved prefix. With a complete saved copy, the result contained 138 characters.

In `skell_e_router/gemini_deep_research.py:734-736`, the new record still holds 138, but `before` only holds the previous replay's 12. At lines 808 to 810 the 25 character prefix passes as whole because it begins with those 12. Lines 1106 to 1109 skip the length safeguard for a whole step. Check the selected completed answer against the retained nonblank record even when the step looks whole. This is a remaining gap in D3A.

## D3E is new, medium

At lines 879 to 882, the deadline check discards the first event's ID along with the late event. Lines 955 to 957 then raise `TIMEOUT` with no handle for a potentially paid job.

I delayed the caller immediately after the real queue retrieved an `interaction.created` event. It arrived within 1 ms. I held the handoff for 220 ms with a 120 ms limit. On both public paths, `d15b745` returned `TIMEOUT` with the known ID. At `4fb8fe6` the same error had a null ID. There was one start. Keep the ID as error metadata if the event already supplied it. Do not accept late output or invoke late progress callbacks.

## What passed

I ran the 17 added or changed cases directly against both revisions with the test HTTP fixture and real SDK decoders. Nine failed on `d15b745` and all 17 passed on `4fb8fe6` on each SDK. The two-replay case above failed on both revisions. I isolated the Deep Research module, supplied the test key and API version locally and reused the test clients. The deadline comparison used a controlled iterator and delayed queue handoff. I did not rerun the full suite or make paid calls.

D3B is closed. Twenty streamed spaces no longer override the saved answer `Done`. D3D is closed for late completion. With the same scheduling delay on the closing event, both paths now raise `TIMEOUT` with the previously received ID instead of returning success. D3C is filed in the builder's `docs/TASKS.md` and was outside this check.

Normal completion and a resume with different chunk boundaries returned the full report. I saw no duplicate paid starts. I accept refusing a short saved answer after an unclosed stream showed a longer plan. Both methods returned `REPORT_UNAVAILABLE` with the ID, and `get_research_status` recovered the answer using that ID without another POST.
