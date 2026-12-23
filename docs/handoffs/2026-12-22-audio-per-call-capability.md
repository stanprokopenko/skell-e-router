For the developer or agent finishing the OpenAI audio fix. Written 2026-12-22 by the lead that built rounds 1 and 2, handing off because its context was full.

# Audio fix handoff: pass the capability per call

## Where things stand

- Branch `fix/audio-bundled-model-list`, head `79f98cd` plus this doc, off `main` at `1db59d3`. Pushed, not merged. No version bump, no release.
- Two review rounds are done and both came back not clear. Round 3 is the last one (cap of 3). Keep the change as small as the design allows.
- Review notes, read both in full: `docs/openai-audio-model-list.md` on `review/audio-bundled-pricing` (round 1) and `docs/openai-audio-provider-isolation.md` on `review/audio-provider-isolation` (round 2, commit `d7ddd7a`).
- The task entry is `docs/TASKS.md`, section "Audio on LiteLLM's packaged model list". It describes the round 2 design and must be rewritten when the redesign lands.
- No open asks to Stan. Spend so far is $0.005 of the $20 for real API calls.

## The bug, in three facts

1. LiteLLM 1.106.0 and later removes `input_audio` parts from an OpenAI Responses request when its model list does not mark the model audio capable. The drop is in `litellm/completion_extras/litellm_responses_transformation/transformation.py`: `_drops_audio_input` and `_supports_audio_input` (1.106.6 lines 178-192, 1.114.2 lines 295-340), applied in `transform_request` after the content is converted. It only runs because the router sets `litellm.drop_params = True`. LiteLLM 1.100.1 never drops audio.
2. The list inside the package does not know `gpt-6.3-astra`. LiteLLM is on that list when `LITELLM_LOCAL_MODEL_COST_MAP=True` (Solar Sailer forces it), when the download fails, and on 1.114 for the first moments of every process, because 1.114 installs the downloaded list from a background thread after import.
3. The router's own check in `skell_e_router/openai_responses.py` then refuses the request as `INVALID_INPUT` "Audio input would not reach OpenAI as audio". Nothing is sent. That refusal must stay as the last check.

## Why rounds 1 and 2 failed review

Both wrote to LiteLLM's shared model list during a request (`litellm.register_model`), and round 2 added an undo. The list is shared by every provider and every thread in the process, and the router's lock covers only the router. Round 2 findings, all reproduced by the reviewer on 1.106.6 and 1.114.2:

- A new bare `gpt-6.3-astra` row makes an Azure deployment keyed `azure/gpt-6.3-astra` with the audio field unset accept audio, because LiteLLM's `supports_factory` falls back to the bare row when the provider's own row leaves a capability unset.
- The undo can delete a deployment another thread registered meanwhile, or erase prices from a list LiteLLM loaded meanwhile.
- Exceptions skip the undo, and `register_model` also adds the name to provider model sets that the undo never cleans.

## The redesign: no write to a real model's row, no undo

`_supports_audio_input(model, litellm_params)` also returns true when `litellm_params["base_model"]` names an audio-capable row. The router builds `litellm_params` itself in `_responses_request`, so the capability can travel with the one call.

Probe result on the packaged list (script `base_model_probe.py`, logs `base-model-probe-<version>.log`, both in `.agent-scratch/2026-12-22-audio-litellm-list/` of the main checkout):

| LiteLLM | no `base_model` | `base_model` = an OpenAI audio row LiteLLM already has | `base_model` = a private marker row |
| --- | --- | --- | --- |
| 1.106.6 | clip dropped | clip kept | clip kept |
| 1.114.2 | clip dropped | clip kept | clip kept |
| 1.100.1 | clip kept | clip kept | clip kept |

In every case LiteLLM's answers for `gpt-6.3-astra` stayed unchanged for both OpenAI and Azure, and no row for the model was created.

Two variants. Pick one after the check in step 1 below.

- **Borrow a row LiteLLM already has.** Zero writes to shared state, ever. Both packaged lists carry nine OpenAI rows with `supports_audio_input: true` (`gpt-audio`, `gpt-audio-mini`, `gpt-4o-audio-preview-2024-12-17` and others). Risks: the borrowed model's other fields may steer other parts of the conversion that read `base_model` (in 1.114.2, `_reads_prompt_cache_breakpoints` does), and a future list may drop the row. Choose the row at call time from what the list has, and refuse as today when none exists.
- **One marker row the router owns.** Register a row under a name no provider uses (the probe used `skell-e-router/audio-input`) once, never undo it, never touch a row named after a real model. It is a single write of a row nothing else resolves. On 1.106.6 and 1.100.1 `register_model` adds the name to `litellm.open_ai_chat_completion_models`; 1.114.2 takes `add_to_provider_model_sets=False`. Round 2 finding 4 is about exactly that residue, so handle it or say why it is acceptable.

My recommendation is the borrowed row if step 1 shows the request is otherwise identical, because it removes every shared-state question at once. If it changes anything else in the request, use the marker row.

## Steps

1. **Settle the equivalence question first.** For a text request and for an audio request, compare the request `transform_request` returns with and without `base_model`, field by field, on 1.106.6 and 1.114.2. With the downloaded list, where astra is audio capable by itself, the two must be identical. My probe's quick comparison reported a difference on every version including 1.100.1, where `base_model` should do nothing, so the comparison is suspect, not the design. Find which fields differ before trusting either result.
2. **Rewrite `_responses_request`.** Keep its shape: build once; if the audio is gone and the registry marks the model `supports_audio_input`, build once more with `base_model`; keep the final refusal. Delete `_list_audio_model_in_litellm`, `_model_list_rows`, `_restore_rows`, `_audio_listing_lock`, `_MAX_ROWS_PER_WRITE` and the `inspect` import.
3. **Tests, each failing on `79f98cd`.** Rework `tests/test_audio_litellm_model_list.py`. Required by the orchestrator: a test per round 2 finding. Finding 1: only `azure/gpt-6.3-astra` listed with the audio field unset, and Azure's real conversion (`_clips_after_conversion("azure")`) is unchanged after an OpenAI audio request. Finding 2: a deployment registered by another thread during the request survives with its prices, and a list published between the two conversions keeps its rows. Findings 3 and 4: after a request that raises, LiteLLM's list and its provider model sets are as before. With the borrowed-row variant the strongest single assertion is that an audio request changes nothing in `litellm.model_cost` or the provider sets; `_what_a_write_could_change()` in the test file explains why whole-row equality across the list is not usable on 1.114.2. Keep the tests for the registry gate, the cost, the Gemini and Meta routes, concurrency, and the mid-request list change.
4. **Low finding in `tests/conftest.py`.** At the 120 second deadline the wait accepts `source == "remote"` with the refresh thread still alive. Require the thread to have ended too.
5. **Verify.** Run the audio tests against `79f98cd` to show they fail, then the full matrix, then one real astra call on 1.114.2 with the packaged list (about $0.002).
6. **Docs and report.** Rewrite the two fix bullets in `docs/TASKS.md`, push, and send the orchestrator the new head and fix range for round 3. No merge without its go.

## Commands and resources

- Worktree: `C:\Users\Stan\Documents\GitHub\skell-e-router\.worktrees\audio-bundled-list-2026-12-22`.
- Environments, one per LiteLLM version, already built: `D:\agent-builds\skell-e-router\audio-bundled-list-2026-12-22\litellm-<version>`. The same folder holds `unfixed` (code at `1db59d3`) and `prev-ba27281` (round 1 code) for fail-before runs: copy the new test file into their `tests` folder and run pytest from there.
- Full matrix, about 10 minutes on a quiet PC, run it detached with a log: `python -u scripts/test_litellm_versions.py --venv-dir D:\agent-builds\skell-e-router\audio-bundled-list-2026-12-22 --also 1.114.2 -- -rf --tb=short`. Last result at `f5853ab`: 2,056 passed in each of the six combinations.
- One version and list by hand: set `LITELLM_LOCAL_MODEL_COST_MAP` to `True` or `False`, `SKELL_E_ROUTER_EXPECT_MODEL_LIST` to `local` or `remote`, `SKELL_E_ROUTER_LITELLM_VERSIONS_RUN=1` (it only hides the closing note about which versions ran), then `<env>\Scripts\python.exe -m pytest -p no:cacheprovider tests/test_audio_litellm_model_list.py tests/test_openai_audio.py -q`.
- Real call: `live_audio_calls.py <checkout> <label> gpt-6.3-astra` in the scratch folder, with `LITELLM_LOCAL_MODEL_COST_MAP=True`. The clip's transcript is "Okay, and then there's two hands going on here."
- Evidence and logs: `.agent-scratch/2026-12-22-audio-litellm-list/` in the main checkout.

## Things that cost me time

- The first `import litellm` in a fresh environment takes one to two minutes on this PC, 40 seconds after that. Give pytest runs a timeout of at least three minutes.
- `D:\agent-builds\skell-e-router\responses-drop-params-2026-12-22` belongs to another lead and is in use. Do not run from it.
- Do not time file reads with a PowerShell pipeline. It measures PowerShell.
- On the downloaded list, 1.114.2 changes the prices of an unrelated row (`perplexity_orchestrator/perplexity/glm-5.3-flash`) by itself during lookups, and `register_model` for a model also changes its alias row (`gpt-astra-latest`).
- LiteLLM 1.106.6 downloads its list during import and falls back to the packaged one on failure. 1.114.2 always starts on the packaged one.
- Merge order is set by the orchestrator. `ci/test-matrix` and `fix/deep-research-sdk3` conflict with this branch in the version script and its tests; their leads resolve that on their side.
