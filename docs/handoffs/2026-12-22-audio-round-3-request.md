For the developer or agent reviewing round 3 of the OpenAI audio fix. Written 2026-12-22 by the lead that built the per-call design.

# Audio fix, round 3 review request

## What to review

- Branch `fix/audio-bundled-model-list`, pushed. Round 2 reviewed head `79f98cd`. The fix range is `79f98cd..8b1eeef`. Commits after `8b1eeef` change docs only.
- Code: `skell_e_router/openai_responses.py`, `_litellm_audio_model` (line 157) and `_responses_request` (line 171). Against `main` the file changes by 70 added and 16 removed lines.
- Tests: `tests/test_audio_litellm_model_list.py`, `tests/test_litellm_versions_script.py`, `tests/conftest.py`.
- Task entry: `docs/TASKS.md`, section "Audio on LiteLLM's packaged model list".

## The design

The router no longer writes to LiteLLM's model list. `_list_audio_model_in_litellm`, `_model_list_rows`, `_restore_rows`, `_audio_listing_lock`, `_MAX_ROWS_PER_WRITE` and the `inspect` and `threading` imports are gone. There is no `litellm.register_model` call and no write to `litellm.model_cost` in the package.

LiteLLM 1.106.6 and 1.114.2 keep the audio when either the model or `litellm_params["base_model"]` is audio capable. `_responses_request` converts once. If the audio is gone and the registry marks the model `supports_audio_input`, it converts once more with `base_model` naming an OpenAI audio row the list already has: the first by name among rows with `litellm_provider` `openai` and `supports_audio_input` true, confirmed with `litellm.supports_audio_input`. LiteLLM copies its parameters into the request, so `build` removes the parameter it passed (line 202) before the request goes to `litellm.responses`. The final refusal is unchanged.

## Round 2 findings and what answers each

| Finding | Answer | Test |
| --- | --- | --- |
| 1 HIGH, `openai_responses.py:239-247`: a bare row for OpenAI switched audio on for `azure/gpt-6.3-astra` with the capability unset | No row is written, so LiteLLM has no bare row to fall back to | `test_an_azure_deployment_a_host_registered_keeps_refusing_audio[its own prefix, audio unset (round 2 finding 1)]` registers the deployment with the real `register_model` and checks Azure's real conversion before and after. `test_an_audio_request_changes_nothing_in_litellm[azure lists it under its own prefix, audio unset]` covers the same row set directly |
| 2 HIGH, `:252-263` and `:180-190`: the undo deleted a deployment another thread registered, or a row of a newly published list | There is no undo and no snapshot | `test_a_deployment_another_thread_registers_mid_request_keeps_its_row` has another thread register a priced Azure deployment after every conversion, every `supports_audio_input` call and every `register_model` call, then checks each row and its prices. `test_a_list_published_between_the_two_conversions_keeps_its_rows` publishes a priced row with audio off just before conversion two |
| 3 MEDIUM, `:247` and `:291-293`: exceptions skipped the undo | Nothing is written, so there is nothing to clean up after an exception | `test_a_conversion_that_raises_leaves_litellm_as_it_was` raises in the second conversion and compares the rows, the name lists and the `register_model` calls |
| 4 MEDIUM, `:247` and `:180-194`: the name stayed in provider listings after a refused request | No registration, so no name is added | `test_a_refused_request_leaves_litellm_as_it_was` compares `_shared_state()`, which holds the rows and every module-level list, set and dict of names in `litellm` that mentions the model, plus the names LiteLLM replays over a reloaded list |
| 5 LOW, `tests/conftest.py:38-46`: the wait accepted a remote list with the download thread alive at the deadline | `pytest_sessionstart` exits when the thread is still alive after the wait | `test_a_remote_list_run_does_not_start_while_litellm_still_installs_the_list` runs the real hook with a controlled clock and thread list |

Twelve assertions across the audio file also check that `litellm.register_model` was never called.

## Evidence

All of it is in `.agent-scratch/2026-12-22-audio-per-call/` of the main checkout.

- **Equivalence.** `equiv_probe.py` and `equiv-<version>-local<True|False>.log`. On 1.100.1, 1.106.6 and 1.114.2, on both lists, for every OpenAI audio row (23 to 30 per list), a request with prompt cache marks, tools and reasoning differs from the one built without `base_model` only in the `base_model` key, and equals the request LiteLLM builds when its list marks the model itself. `test_the_request_equals_the_one_litellm_builds_when_its_list_marks_the_model` keeps this in the suite for the row the router picks.
- **Fail first.** `failfirst-79f98cd-1.106.6-local.log` and `failfirst-79f98cd-1.114.2-local.log`: the new tests on the code at `79f98cd`, 30 failed and 130 passed on each. The copy of that code is `D:\agent-builds\skell-e-router\audio-bundled-list-2026-12-22\prev-79f98cd`. After that run I swapped the order of two assertions in two tests. The copy has the current test file, and I did not rerun it.
- **Audio tests on the fix.** `new2-<version>-<list>.log`: 160 passed in each of the six combinations.
- **Full suite.** `matrix-run2.log`, run on `8b1eeef`: 2,065 passed on 1.100.1, 1.106.6 and 1.114.2, each on the remote and the local list.
- **Real call.** `live-r3-final-1.114.2-local.json`, on `8b1eeef` with LiteLLM 1.114.2 and the packaged list: `gpt-6.3-astra` returned the clip's exact transcript, 159 input tokens, $0.001872. LiteLLM's list had no row for the model before or after. Two such calls were made, $0.0037 in total.

## Things to weigh

- **What else `base_model` steers.** In `transform_request` it is read in three places on 1.114.2 (lines 297, 315, 1561) and two on 1.106.6 (lines 181, 806): the audio check and prompt cache breakpoint support. LiteLLM counts breakpoints supported when either name supports them. `gpt-6.3-astra` supports them by its own name, so the borrowed row cannot change the answer for it. A future OpenAI audio model that does not would gain breakpoints from a borrowed row that has them. On the packaged lists no audio row has them, and on the downloaded lists only the `gpt-6.3-astra` family does. `docs/TASKS.md` lists this as open.
- **No OpenAI audio row in the list.** The request is refused as before, with nothing sent (`test_request_is_refused_when_litellm_has_no_openai_audio_model`). Both stock lists hold 23 or more.
- **A list swap between the row choice and the second conversion.** If the chosen row disappears in that gap, the second conversion drops the clip and the request is refused. The request is not retried.
- **One behaviour change.** A row named `gpt-6.3-astra` with no `litellm_provider` and audio off used to end in a refusal, because that row was not OpenAI's to change. The request now gets through and the row is untouched (`test_an_audio_request_changes_nothing_in_litellm[a row without a provider, audio off]`).
- **The borrowed row can be any OpenAI row with the flag**, including realtime and transcription models and, on the downloaded list, `gpt-6.3-astra` itself or `openai/Qwen/Qwen3-ASR-1.7B`. Only its audio flag and its breakpoint support are read.
- **The clean-up at line 202 removes only the parameter the router passed.** A first conversion returns exactly what it returned on `main`.
- **`test_pre_send_error_reaches_caller_unwrapped_and_unretried`** still expects two conversions: the first and the one with `base_model`.
