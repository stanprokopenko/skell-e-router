# Handoff: Deep Research fix, review round 1 not cleared

For the lead continuing `fix/deep-research-sdk3`. Written 2026-12-22 21:35 UTC by the lead that built it, handing off for context pressure.

## Your job

Fix the five review findings below on branch `fix/deep-research-sdk3`, then send the orchestrator the new head and the fix range for review round 2. The loop is capped at 3 rounds. No merge, no version bump, no release.

Read first, in this order:

1. The reviewer's note, in full: `git fetch`, then `git show c94330a` (branch `review/dr-fc852bf-2026-12-22`).
2. `skell_e_router/gemini_deep_research.py` on this branch. The parts that matter: `_finished_stream_result`, `_extract_text`, `_step_text`, `_stream_research` (its two retry loops) and `stream_deep_research` (the generator).
3. `tests/test_deep_research_current_sdk.py`. Its `google` fixture serves a shortened real run to the real SDK through `httpx.MockTransport`. Build the new tests on it.

## Where things stand

- Router `main` is `1db59d3`. It has the OpenAI Responses fix (`c267930`) and the Gemini API version fix (`1db59d3`). Both were reviewed and merged with the orchestrator's go.
- `fix/deep-research-sdk3` is at `fc852bf`, pushed, two commits on top of main. `2f4020e` is the first reviewer's note, cherry-picked. `fc852bf` is the fix. Round 1 did not clear it.
- What `fc852bf` already fixed, confirmed by the reviewer in normal use: the default agent is `deep-research-preview-04-2026`, and the router reads the current reply (`steps`, `output_text`, `total_input_tokens`, `total_output_tokens`, `errors`) and the current stream events (`interaction.created`, `step.delta`, `interaction.completed`) while still reading the older names.
- 2,028 tests pass on LiteLLM 1.100.1, 1.106.6 and 1.114.2 at `fc852bf`.

## The findings, in the orchestrator's words

- HIGH `gemini_deep_research.py:730-769` A simulated final lookup error started three research jobs for one query, risking duplicate charges.
- HIGH `gemini_deep_research.py:298` The final lookup has no timeout and can exceed the caller's deadline indefinitely.
- HIGH `gemini_deep_research.py:294-301` A stale saved response discards the completed report and token counts. Incomplete streams also lose their partial text.
- HIGH `gemini_deep_research.py:1118-1179` The generator reconnects forever after a permanent stream error and repeated 404s.
- MEDIUM `gemini_deep_research.py:260,300,657,1132` Reconnecting can duplicate the entire report. Earlier planning text can also leak into the final answer.

The orchestrator's instructions for them: verify each against the code before fixing, and give a one-line reason for any that is wrong. The first matters most: a retry must never start a second paid research job for the same query. One failing-first test per finding, on both Google SDK generations. Full suite on LiteLLM 1.100.1, 1.106.6 and 1.114.2. Commit by path.

The reviewer recorded unknown polling states and missing dollar costs as separate follow-ups because main has them too. They are not part of this round.

## What I know that will save you time

None of this is verified against the reviewer's reproductions. I had not read `c94330a` when I wrote it.

- Why the final lookup exists. In a real stream the closing `interaction.completed` event carries the interaction's id, status and usage, and no `steps`. I captured this from Google on 2026-12-22. So after a stream the report has to come from `client.interactions.get(id)` or from the text deltas. `_finished_stream_result` does the lookup, and I put that call inside the `try` of the create-retry loop in `_stream_research`. That placement is the likely source of the first finding: an error from the lookup is handled by the same `except` branches that retry `interactions.create`.
- A direction that would answer several findings at once: once an interaction id is known, never call `create` again. Do the final lookup outside both retry loops, through `call_provider`, with the time left of the caller's `timeout`. Treat the closing event's usage and the streamed text as data to keep, and let the stored interaction add to them, so a stale or failed lookup cannot erase a finished report.
- For duplicated and leaked text: the router appends every `text` delta to one string. Deltas carry an `index`, and `step.start` names the step type for that index (`thought` or `model_output`). Collecting text per step index, only for `model_output` steps, and replacing on replay would fix both. A reconnect passes `last_event_id`, and only some events carry an `event_id`.
- `_step_text` joins every `model_output` step. If Google sends more than one, the report is their concatenation. Check that against the reviewer's "planning text" case.
- The generator `stream_deep_research` has no deadline and no reconnect limit. Its loop is `while interaction_id and not final_interaction`, and it swallows every exception.

## Real data and tools

- Scratch folder: `C:\Users\Stan\Documents\GitHub\skell-e-router\.agent-scratch\2026-12-22-responses-drop-params\`
  - `dr-capture-sdk3.jsonl`: every event and the final interaction from a real run with the raw SDK.
  - `dr-router-live-sdk3.json`: a real streamed run through the router at `fc852bf`.
  - `dr_capture.py`, `dr_router_live.py`, `dr_status.py`: the scripts behind them. `dr_status.py` reads a finished run back for free on any SDK.
- Test environments: `D:\agent-builds\skell-e-router\responses-drop-params-2026-12-22\litellm-<version>\`. Each has google-genai 3.12.0. The shared Python on this PC has google-genai 2.23.0 and LiteLLM 1.100.1, so it is the second SDK generation.
- Full suite on three LiteLLM versions, from the worktree:

```
python scripts/test_litellm_versions.py --venv-dir D:\agent-builds\skell-e-router\responses-drop-params-2026-12-22 --also 1.114.2 -- -W ignore
```

- One file on the newer SDK: `PYTHONPATH=<worktree> D:/agent-builds/skell-e-router/responses-drop-params-2026-12-22/litellm-1.106.6/Scripts/python -m pytest -q tests/test_deep_research_current_sdk.py`

Gotchas that cost me time:

- Git Bash's `timeout` command segfaults on this PC and takes the Python run with it, silently. Do not wrap commands in it. Use the tool's own timeout.
- The shared Python fails two tests in `tests/test_output_limits.py` (`test_luna_limit_reaches_chat_http[True-...]`). They need the `o200k_base` tokenizer and are a known open item in `docs/TASKS.md`. The three environments pass them.
- `scripts/test_litellm_versions.py` reinstalls the router into each environment on every run, pointing at the checkout it runs from. Run it from the worktree you are testing.
- A real Deep Research run costs roughly $0.25 and takes about two minutes. Two were run. Another is only needed if a fix changes what the router sends to Google.

## Still to verify in production

The OpenAI fix was never confirmed against a real ticket run. skell-e-web revision `skell-e-backend-00449-5nd` was created 2026-12-22 20:19 UTC, after `c267930` reached main and before `1db59d3` did. The next support pipeline run is 22:00 UTC. In the logs of Cloud Run job `skell-e-support-pipeline` (project `skell-e-web-475219`), a healthy run has no `Failed to process ticket N: PROVIDER_ERROR` lines. Before the fix the 14:00 UTC run had 20. The skell-e-web lead (lead-850ef6be-285d-4efe-9ce8-ba1d00ee9b51) owns the deploy and may already have confirmed it. Ask the orchestrator before repeating the check.

## Resources handed to you

- Worktree `C:\Users\Stan\Documents\GitHub\skell-e-router\.worktrees\deep-research-sdk3-2026-12-22`, branch `fix/deep-research-sdk3`.
- Build folder `D:\agent-builds\skell-e-router\responses-drop-params-2026-12-22`. Post `RELEASED:` for it when the branch is merged.

## Asks to Stan

None open. Stan was asked nothing in this thread and decided nothing. Every decision so far came from the orchestrator.

## Not yours

- OpenAI audio with LiteLLM's bundled model list belongs to lead-7481acf5-c39d-407b-8fee-e9e8af532b67.
- The router release waits for this branch and is the orchestrator's to dispatch.
- Open item recorded in `docs/TASKS.md`: Deep Research citations still come from the report text only, though Google now sends `url_citation` annotations.

Spend so far: about $0.50, estimated from token counts for two real research runs.
