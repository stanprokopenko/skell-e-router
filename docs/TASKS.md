# Active Tasks & Deferred Follow-ups

## Anthropic SDK 1.x and 2.x, 2026-12-25

- [x] Fixed in 3.65.1: calls with a temperature or thinking failed on the four Claude models that take a temperature ([changelog](../CHANGELOG.md)). Live calls to all four passed on SDK 0.77.0, 1.5.0, 2.23.0 and 2.25.0: temperature 0 and 1, thinking and streaming.
- [ ] skell-e-web production runs SDK 2.23.0 and has this bug until its backend is deployed with 3.65.1. No model picker offers an affected model. What can reach one is the old chat page (`/chatv1`), whose research step uses Claude Haiku 4.5, and saved chats or settings that still name it. The backend logs show no such call in the 30 days before 2026-12-25.
- [ ] Solar Sailer locks SDK 1.5.0. Its `main` takes router 3.66.0 on 2026-12-25, so installed apps up to 0.4.30 keep this bug until the next installer. Its built-in settings use Claude Haiku 4.5 and Sonnet 4.6 only as backups without a temperature or thinking, so they do not fail. A person who picks one of the four models in Preferences together with a reasoning effort gets the failure. The Frontier and Agent tiers keep their built-in effort when only the model is changed.
- [ ] skell-e-web does not pin the Anthropic SDK, and `scripts/test_litellm_versions.py` compares only its LiteLLM pin with the tested list. Its backend keeps the SDK in its cached install layer (2.23.0 on 2026-12-25). When that layer is rebuilt, after a change to `requirements.txt` or an update of the Python base image, it gets the newest 2.x, whether or not the suite ran on it. To close this, pin `anthropic` in its `requirements.txt` and check that pin here as for LiteLLM.
- [ ] The four models keep `temperature` only while Anthropic serves API version 2023-06-01. No end date was on the [migration page](https://platform.claude.com/docs/en/api/migration-2026-10-21) on 2026-12-25. Before it ends, take `temperature` out of their `supported_params` and raise `ANTHROPIC_API_VERSION`.

## Release 3.64.0, 2026-12-22

- [x] Released everything on `main` since 3.63.0 ([changelog](../CHANGELOG.md)). The number skips 3.63.1 because Solar Sailer already shipped wheels under that name from a branch commit (`e0d7bef`) that lacks the LiteLLM, audio, Gemini API version and model removal changes.
- [x] `requires-python` is now 3.11. Checked on 2026-12-22, every consumer runs 3.11 or later: skell-e-web's images are 3.11 (the GPU one through `pytorch/pytorch:2.5.1`), Solar Sailer and benchmark lock CPython 3.11, skell-e-agent already requires 3.11, Image Extender's worker is 3.12, and proko-yt, houston and the other scripts use the shared Python 3.11.9. skell-e and buzzer-beater do not use the router.
- Solar Sailer's build of this release is `3.64.0+solar1`. Its pin is recorded in [`locked-wheels/README.md`](../../solar-sailer/editor/server/locked-wheels/README.md).

## Audio on LiteLLM's packaged model list, 2026-12-22

- [x] Released in 3.64.0: an audio call to `gpt-6.3-astra` was refused as `INVALID_INPUT` "Audio input would not reach OpenAI as audio" on LiteLLM 1.106.0 and later whenever LiteLLM was on the model list inside its package. LiteLLM removes audio from a Responses request unless its list marks the model audio capable, and the packaged list does not know `gpt-6.3-astra`. LiteLLM is on that list when `LITELLM_LOCAL_MODEL_COST_MAP=True` (Solar Sailer sets it in every server process), when the download of the current list fails, and on 1.114 for the first moments of every process, because 1.114 downloads the list on a background thread after import. LiteLLM 1.100.1 never removes audio.
- [x] The fix: LiteLLM's list is shared by every provider and thread in the process, so the router only reads it. LiteLLM also keeps the audio when the `base_model` in the call's `litellm_params` is audio capable. When a request for a model the registry marks `supports_audio_input` loses its audio, `openai_responses._responses_request` converts it once more with `base_model` naming an OpenAI audio model the list already has: the first by name among rows with `litellm_provider` `openai` and `supports_audio_input` true (`_litellm_audio_model`). The router removes `base_model` from the request before sending, so it reaches neither OpenAI nor LiteLLM's pricing and logs. Nothing is registered and nothing is undone. A text call, an audio call that got through, and a model the registry says cannot hear are converted once without it. The refusal stays as the last check. Tests: `tests/test_audio_litellm_model_list.py`.
- [x] Do not write to `litellm.model_cost` or call `litellm.register_model` from a request. Two earlier designs on this branch did, the second with an undo, and both failed review ([round 1](openai-audio-model-list.md) on `review/audio-bundled-pricing`, [round 2](openai-audio-provider-isolation.md) on `review/audio-provider-isolation`). A bare `gpt-6.3-astra` row switched audio on for an Azure deployment keyed `azure/gpt-6.3-astra` with the capability unset. The undo could delete a deployment another thread registered meanwhile, or a row of a list LiteLLM loaded meanwhile. An exception skipped the undo, and the model's name stayed in LiteLLM's lists of each provider's models. Each of the five round 2 findings has a test that fails on `79f98cd`. [Round 3](openai-audio-request-capability.md) on `review/audio-request-capability` cleared the per-call design at `2344744`.
- [x] `base_model` changes nothing else in the request. On 1.100.1, 1.106.6 and 1.114.2, on both lists and for every OpenAI audio row (23 to 30 per list), the converted request equals the one LiteLLM builds when its list marks the model itself. LiteLLM reads `base_model` for one more thing, prompt cache breakpoint support, and counts it supported when either name supports it. `gpt-6.3-astra` supports it by its own name, so the borrowed row cannot change that answer. Probe and logs: `.agent-scratch/2026-12-22-audio-per-call/equiv_probe.py`.
- [ ] Before another OpenAI audio model joins the registry, check that LiteLLM gives it prompt cache breakpoints by its own name (GPT 5.6 and later). If not, a borrowed row that has them would switch them on for it. On the packaged lists no audio row has them, and on the downloaded lists only the `gpt-6.3-astra` family does. `test_every_openai_audio_model_gets_through_unlisted` fails until the audio tests are widened for the new model.
- [ ] If LiteLLM's list holds no OpenAI model marked audio capable, LiteLLM 1.106 and later drops the clip and the router refuses the request with nothing sent. Both stock lists hold 23 or more on all three versions.
- [x] `scripts/test_litellm_versions.py` runs each LiteLLM version twice, on the downloaded ("remote") and the packaged ("local") list, and a run stops if LiteLLM loaded the other list than the one asked for. 2,065 tests pass on 1.100.1, 1.106.6 and 1.114.2, each on both lists. Before the fix 25 audio tests failed on 1.114.2 with the packaged list.
- [x] Real calls on LiteLLM 1.114.2 with the packaged list, one six-second WAV: refused before the fix with nothing sent; after it `gpt-6.3-astra` transcribed the clip (159 input tokens, $0.0019), `gemini-3.1-flash-lite` through LiteLLM (`direct_sdk=False`) did too, and so did `muse-ember-1.1`. Evidence: `.agent-scratch/2026-12-22-audio-litellm-list/`. Repeated for `gpt-6.3-astra` on the per-call fix: same transcript, 159 input tokens, $0.0019, and LiteLLM's list had no row for the model before or after. Evidence: `.agent-scratch/2026-12-22-audio-per-call/`.
- [x] Nobody could hit this on 2026-12-22. Solar Sailer ships LiteLLM 1.100.1 and sends audio to Gemini by default. skell-e-web runs 1.106.6 and sends audio only to Gemini on Google's SDK.
- [ ] Solar Sailer must stay on router 3.64.0 or later when its LiteLLM lock moves past 1.100.1. It forces the packaged list (`editor/server/litellm_prices.py`), so `gpt-6.3-astra` audio would fail on every call without this fix.
- [ ] `supports_audio_input` in the registry is enforced for OpenAI models only. That Gemini and Meta models take audio is recorded in the README and an error message, not in the registry. Tests now send audio on the Gemini-through-LiteLLM and Meta routes on every LiteLLM version and list.
- [ ] `test_timeout_with_one_attempt_is_a_ceiling_on_the_whole_call[openai chat]` failed once in 17 full runs, on a busy PC (3.5 seconds against its 2.5 second limit, LiteLLM 1.100.1). It measures wall-clock time, so load can fail it.
- [ ] The first `import litellm` in a freshly built environment took 130 seconds for 1.114.2 on Stan's PC (about 3,200 modules compiled), 38 to 49 seconds after that. The model list in use made no difference.

## Gemini API version, 2026-12-22

- [x] Released in 3.64.0: the router built Google clients without naming an API version, so it used the SDK's default. google-genai 3.0 moved that default from v1beta to v1. Preview models exist only on v1beta, so `gemini-3-flash-preview` answered 404 on any install with google-genai 3.x (skell-e-web production from 2026-12-15), and file lookups and Deep Research moved to v1 with it. Every client now names `GEMINI_API_VERSION` (`v1beta`) in `gemini_direct.py`. Tests: `tests/test_gemini_api_version.py`. Real calls on google-genai 3.12.0: 404 before, a reply after.
- [x] Checked against Google's model list on 2026-12-22: all 14 Gemini model ids the router registers answer on v1beta, so none was removed. Only `gemini-3-flash-preview` and `gemini-3.1-pro-preview` are missing from v1. `gemini-3.1-pro-preview` goes through LiteLLM, which names v1beta itself, and was never affected.
- [ ] Deep Research on google-genai 3.x is checked by request path only, with no real run. Run one before relying on it there.
- [x] The suite runs on google-genai 2.23.0 (Solar Sailer's lock, the shared Python) and 3.12.0 (a fresh install, as skell-e-web gets).

## OpenAI Responses on LiteLLM 1.106 and later, 2026-12-22

- [x] Released in 3.64.0: every OpenAI Responses call raised `TypeError` on LiteLLM 1.106.0 and later, reported as `PROVIDER_ERROR` "Provider request failed" before any request left. Router 3.59.0 overrode LiteLLM's private `_convert_content_to_responses_format` as `(self, content, role)`; LiteLLM 1.106.0 passes it `drop_params` and later releases add `target_trims_breakpoints`. The override now takes `*args, **kwargs` and passes both on. skell-e-web production (LiteLLM 1.106.6) failed every support draft from 2026-12-18. Tests: `tests/test_responses_litellm_compat.py`.
- [x] Same change: a malformed content part is refused as `INVALID_INPUT` before LiteLLM reads the messages. LiteLLM 1.114 reads every part first and raised `TypeError` on one, reported as `PROVIDER_ERROR`.
- [x] `python scripts/test_litellm_versions.py --venv-dir <dir>` runs the suite on every supported version. Every other pytest run ends with a line saying which versions it covered. 1,996 tests pass on 1.100.1, 1.106.6 and 1.114.2.
- [x] GitHub runs the suite on every push and pull request, for each LiteLLM and google-genai in `[tool.skell-e-router.tested-versions]`, on both of LiteLLM's model lists ([how it works](../README.md#testing-and-releasing)).
- [x] 3.64.0 raised `requires-python` from 3.10 to 3.11. LiteLLM 1.100.1, the router's minimum, does not import on 3.10 (`NotRequired` from `typing`), and 45 tests used `add_note`, also new in 3.11.

## Claude Opus 5.6 and Sonnet 5.6, 2026-12-21

- [x] Released 3.63.0 with `claude-opus-5-6` and `claude-sonnet-5-6` (same prices as 5.5, effort low..max, default medium, thinking cannot be turned off) and the Sonnet 5.5 cache-read price fix ($0.10, 0.05x). Benchmarked at pinned low and high: Sonnet 5.6 high scores 93.97%, rank 2 of 147, at $0.0119 per prompt ([results](../../benchmark/docs/claude-opus-sonnet-5-6-benchmark-results.md)). Outcome (Stan, 2026-12-21): the relay helper, epic-cleanup preset, summarizer and Houston's Opus crons moved to Opus 5.6; skell-e-web's RAG planner moved to Sonnet 5.6 low. skell-e-web's chat tiers, its "opus" nickname and caption translation stay on Opus 5.5, and the fast tier stays on Haiku 5.5, after the chat agent benchmark (skell-e-web `docs/claude-5-6-chat-agent-benchmark.md`) and a caption test (claude-orchestrator `docs/caption-model-test-2026-12-21.md`).
- [x] The two new aliases resolve in the shared default Python on Stan's PC and in Solar Sailer since their move past 3.63.0 on 2026-12-22.

## Gemini Helium, 2026-12-19

- [x] Released 3.61.0 with `gemini-helium` (GA December 18, free and paid tiers, Google's successor to `gemini-4-hydrogen` at the same $1.50/$7.50/$0.075 per 1M flat, 1M context, 65,536 max output, thinking level minimal/low/medium/high/xhigh, default high). Google's id has no "4"; `gemini-4-helium` is an alias because Google's API answers it with the same model. Benchmarked at pinned minimal, low, high and xhigh in the benchmark repo: low scores 92.30% (rank 27 of 143) at $0.0081 per prompt with a 2.0 second median, 1.9 points above Hydrogen low, 18% cheaper and almost twice as fast ([results](../../benchmark/docs/gemini-helium-benchmark-results.md)).
- [x] 3.61.0 also corrects reported cost for `gemini-4-carbon` and `gemini-4-argon` to $4/$20/$0.20 per 1M. Google doubled the price on December 1, so cost was reported at half the real charge for 18 days.
- [x] Released 3.61.1: the Gemini, Anthropic and image client caches build one client when threads make their first call together. Before it, 48 simultaneous first calls on the direct Gemini path each waited about 26 seconds.
- [x] Released 3.62.0 without `gemini-4-argon`, which Google retired on December 15 and answers with `gemini-4-carbon`. skell-e-web, Solar Sailer and the benchmark dropped it the same day; skell-e-web and the frontend map saved Argon picks to Carbon.
- [x] Solar Sailer pins `3.62.0+solar1` in both Python locks on its main branch (2026-12-19), and the shared default Python on Stan's PC has that build, so `gemini-helium` resolves there.

## Keys from 1Password, 2026-12-17

- [x] Released 3.60.0: one lookup, `resolve_secret`, tries config, then the environment, then 1Password, and the router always passes the key to the provider. Real calls passed with every provider variable hidden from the child process. See the [changelog](../CHANGELOG.md).
- [x] Reviewed 3.60.0 and fixed CLI selection, cache scope, provider diagnostics and pytest isolation in [3.60.1](../CHANGELOG.md).
- [x] Released [3.60.2](../CHANGELOG.md): the router names no vault and reads the one vault the service account can read. Solar Sailer has `3.60.2+solar1` in both Python [locks](../../solar-sailer/editor/server/locked-wheels/README.md) on its main branch.
- [ ] `META_API_KEY` has no item in the vault. Save it before the Windows variable is removed, or Meta models stop working.
- [ ] `scripts/run_security_tests_offline.py tests` fails about 60 tests in `tests/test_ask_ai_max_attempts.py`, because it blocks the local server those tests call. Plain `pytest` passes them. Let the runner allow loopback connections, or skip that file under it.

## ask_ai timeout, Gemini minimal effort and Jev image cost, 2026-12-12

- [x] Released 3.57.2: `ask_ai(timeout=N)` reaches every provider path, `reasoning_effort="minimal"` works on `gemini-3.5-flash-lite`, and `classify()` reports cost for image calls. Each was reproduced with a real call first and verified with real calls after ([changelog](../CHANGELOG.md)).
- [x] Released 3.57.3: a timeout under 10 seconds works on direct Gemini calls. 3.57.2 sent it to Google as the request deadline and Google rejects any deadline under 10 seconds, which broke skell-e-web's 2.5 second routing classifier. Gemini streams with a timeout now also stop after N seconds of waiting in total.
- [x] Released 3.58.0: `ask_ai(..., max_attempts=N)` caps the total requests of one call on every provider path and switches off the Anthropic and OpenAI SDKs' own retries when set. Left out, nothing changes. With `timeout=1, max_attempts=1` a call that cannot finish gives up after about 1.05 seconds; without `max_attempts` it took 9.1 seconds on Gemini, 15.5 on OpenAI and 19.4 on Claude.
- [ ] Outside Gemini, `timeout` on a stream limits the wait for each chunk, so a stream that keeps sending runs past N. A Claude stream with `timeout=1` ran 23 seconds on 2026-12-12. Give Claude and LiteLLM streams the total limit Gemini streams got in 3.57.3 if a caller needs it.
- [ ] A Gemini stream never retries a failed request. `generate_content_stream` sends nothing until the first chunk is read, so the retry loop around opening the stream cannot catch a 503 or a timeout. Measured with a local 503 server on 2026-12-12: one request, where the non-streaming call sends three, and `max_attempts=4` does not change that. Fixing it changes a default (one request becomes up to three), so it needs a plan.
- [ ] `generate_image(..., max_attempts=N)` now takes effect on Gemini image models, because it forwards extra arguments to `ask_ai`. On the OpenAI image route the same argument goes into the provider parameters. Give `generate_image` its own `max_attempts` if a caller needs it.
- [ ] Meta models were not called live for 3.58.0, there is no `META_API_KEY` in the vault. The local-server tests cover that route.
- [ ] skell-e-web still sends no `reasoning_effort` to `gemini-3.5-flash-lite` in `backend/rag/routing.py` as a workaround. It can send `minimal` once it installs 3.57.2.

## GPT-6.3 Astra and GPT-6.2 Astra, 2026-12-11

- [x] Released 3.56.0 with `gpt-6.3-astra` (OpenAI, released December 11) and `gpt-6.2-astra` (released November 17, never registered before). Both: $8/$40/$0.40 per 1M, 2x input and 1.5x output above 272K input tokens, 1,050,000 context, 128,000 max output, effort `low` to `max`. Real calls passed at every effort, with tools and with streaming.
- [x] Benchmarked both at pinned low and high in the benchmark repo, two passes of the 64-prompt set: 6.3 high scores 93.03% (rank 7 of 139, behind only the six Claude Fable rows), 6.3 low 92.56%, 6.2 high 92.69%, 6.2 low 92.09%, against 91.53% for `gpt-6-astra` at default effort. 6.3 led 6.2 by 0.3 to 0.7 points in both passes, about the size of the run-to-run movement ([results](../../benchmark/docs/gpt-6-3-astra-benchmark-results.md)).
- [x] The shared default Python on Stan's PC is past 3.56.0, so both aliases resolve there.
- [ ] OpenAI's beta persistent reasoning for GPT-6.3 Astra (`reasoning.experimental.persistent.deadline`, plus the hosted `clock` tool, Responses only) is not wired. Add it only when a caller needs it.
- [x] All 18 failures seen on 3.56.0 passed during the 3.59.1 review on LiteLLM 1.100.1. The 3.59.0 bridge fix resolved 16. Preloading the tokenizer resolved the two Luna streaming tests.

## Muse Ember 1.1 and dropped reasoning effort, 2026-12-09

- [x] Released 3.55.0 with `muse-ember-1.1` (Meta, released December 8, $0.07/$0.35/$0.002 per 1M, 1M context, 524,288 max output, effort `minimal` to `max`, default `max`). Free on Meta's API through December 15, 2026. Benchmarked at pinned low, high and max in the benchmark repo: high scores 79.11% (rank 98 of 135), ahead of Claude Haiku 5.5 and behind GPT-6 Luna and GLM 5.3 Flash ([results](../../benchmark/docs/muse-ember-1-1-benchmark-results.md)).
- [x] Fixed in 3.55.0: `reasoning_effort` never reached Meta or Moonshot. LiteLLM stripped it, so `muse-spark-*` and `kimi-*` calls always ran at the provider default. The router now sends it in `extra_body`.
- [ ] The stored `META_API_KEY` (User scope on Stan's PC, not in 1Password) answered for `muse-ember-1.1` on December 9 during Meta's free week. In October the same key got 402 `billing_not_configured` on Muse Spark. It answered again on December 22, after the free week, at the listed price ($0.0008 for one audio call), so the expected 402 did not come. Moving the key into the `Stan Dev Secrets` vault is also open.
- [ ] Moonshot now accepts `reasoning_effort` `medium` and `none` for `kimi-k3.1-pro` (raw calls, December 9; `none` returned no reasoning tokens). The registry still lists `low`, `high`, `max`. Check Moonshot's docs before widening it.
- [ ] The benchmark's Kimi K3.1 Pro low and high rows all ran at max because of the dropped effort. Rerun is listed in the benchmark repo's `docs/TASKS.md`.
- [x] Solar Sailer and the shared default Python on Stan's PC are past 3.55.0, so they have the dropped-effort fix.

## Audio to OpenAI sent as text, 2026-12-15

- [x] Released 3.59.0: audio reaches `gpt-6.3-astra` as audio, other OpenAI models refuse it before sending, and three pre-send checks stop a clip or an unknown content part going out as text. Found by Solar Sailer's rough-cut work: two calls billed $16.76 (`solar-sailer/.agent-scratch/2026-12-15-roughcut-clean-cuts/api-test/results.json`). Real-call evidence: `.agent-scratch/2026-12-15-openai-audio/`.
- [x] Same release: on LiteLLM 1.100.1 the router missed calls LiteLLM moves to Responses by itself, so they went out without `store: false` and without reasoning replay. Cause was an import of `peek_reasoning_summary_aliases` from a module that lacks it in that release. This was 16 of the long-failing Responses tests.
- [x] Reviewed 3.59.0 and fixed remaining audio and routing gaps in 3.59.1. The review reproduced a malformed audio object sent as text and audio overrides that bypassed validation. See the [changelog](../CHANGELOG.md).
- [x] Solar Sailer and the shared default Python are past 3.59.1, the first build safe for OpenAI audio.
- [ ] Only `wav` has been sent to OpenAI in a real call. `mp3`, `ogg`, `m4a` and `webm` follow OpenAI's audio guide and are unverified.

## Video input and dropped file parts, 2026-11-25

- [x] Released 3.54.0: `files=[GeminiFileRef]` reaches Gemini on the direct SDK path (it was dropped with no error), `ask_ai` takes `video=`, unconvertible content parts raise on the direct Gemini and Anthropic paths, list-form system messages are no longer ignored there, and `upload_file()` waits for Gemini to finish processing. Found by Solar Sailer's take-picking prototype (`solar-sailer/docs/take-picking-audio-video-prototype-2026-11-25.md`, "Video path"). Real-call evidence: `.agent-scratch/2026-11-25-video-file-parts/`.
- [x] Solar Sailer ships 3.54.0: `sources.json` pins `3d1c910` as `3.54.0+solar1` and both Python locks are regenerated (2026-11-30), so the take-picking work can use `video=` and `files=`.
- [ ] Gemini omits `prompt_token_count` when a prompt references a file that is still processing, and the router then reports `prompt_tokens` and `cost` as `None`. Only reachable with `upload_file(wait_until_ready=False)`. Not fixed: deriving the count from the total would be a guess.
- [ ] skell-e-agent's bridge (`skell_e_agent/bridge.py:117`) and skell-e-web's copy (`backend/rag/chat_v2.py:134`) put any pydantic-ai `BinaryContent` into an `image_url` part, video and PDF included. It works on Gemini because the data URI keeps its MIME type. Moving non-image content to `file` parts is the cleaner shape; owned by those repos.

## Jev 1.14 versioned id, 2026-11-21

- [x] Released 3.53.0: `classify()` accepts `jev-1.14.0`. `jev` stays pinned to `jev-1.13.0` and `jev-latest` is unchanged. Unblocks Solar Sailer's Jev pin in Face tracking and Motion Action.
- [ ] Solar Sailer: point `sources.json` at the 3.53.0 commit, regenerate both Python locks (`editor/server/locked-wheels/README.md`), then pin `jev-1.14.0`. Its installer build refuses to start until the locks catch up with this repo's `main`. Owned by a solar-sailer lead.
- [ ] Two Luna streaming tests need the `o200k_base` tokenizer on LiteLLM 1.100.1. Preloading it before the tests block network access makes both pass.

## Gemini 4 Neon, 2026-11-18

- [x] Released 3.52.0 with `gemini-4-neon` (GA November 18, paid tier only, $3/$15/$0.15 per 1M flat with no introductory price, 1M context, 65,536 max output, thinking level low/medium/high/xhigh, default high, sampling params ignored by Google). Benchmarked at pinned low, high and xhigh in the benchmark repo: low scores 93.0% (tied for rank 7 of 132), the best Gemini 4 score so far, but costs 3.6x Carbon low and 10x Gemini 3.8 Flash low for a lead inside the noise ([results](../../benchmark/docs/gemini-4-neon-benchmark-results.md)).
- [ ] The shared default Python on Stan's PC still has Solar Sailer's locked router build (3.51.0+solar1), so `gemini-4-neon` is not available there until Solar Sailer moves its lock. The benchmark has its own runtime on 3.52.0.
- [ ] Google's `models.get` now reports a 32,768 output limit for `gemini-4-argon` and `gemini-4-carbon`, where Google's docs and our comments say 65,536. Both still accept `maxOutputTokens` 65536 (checked live 2026-11-18). Recheck if long answers start truncating.

## Gemini 4 Hydrogen, 2026-11-17

- [x] Released 3.50.0 with `gemini-4-hydrogen` (stable, released November 12, $1.50/$7.50/$0.075 per 1M flat, 1M context, 65,536 max output, thinking level low/medium/high/xhigh, default high). The same release makes the Gemini path send `xhigh` instead of turning thinking off. Benchmarked at pinned low, high and xhigh in the benchmark repo: high scores 92.5% (rank 15 of 129), level with Argon high at 71% of the cost, but Gemini 3.8 Flash low still scores higher at an eighth of the cost ([results](../../benchmark/docs/gemini-4-hydrogen-benchmark-results.md)).
- [x] Released 3.50.1: the direct Gemini path now handles finish reason `MALFORMED_RESPONSE` (seen by skell-e-web on a Hydrogen chat turn). It resends up to 3 times, restarts a stream that has delivered nothing, and otherwise raises `PROVIDER_ERROR` with category `malformed_response`. Verified with real google-genai response objects on SDK 1.62 and 2.20; the fault could not be triggered live on demand.
- [x] Released 3.51.0 with the three follow-ups: `MALFORMED_FUNCTION_CALL` gets the same resend-then-error handling as `MALFORMED_RESPONSE`, `AIResponse.cost` includes attempts discarded for a malformed finish reason (listed in `provider_specific_fields["discarded_attempts"]`), and Gemini `xhigh` with `direct_sdk=False` raises a clear `INVALID_PARAM`. skell-e-agent's bridge maps `MALFORMED_FUNCTION_CALL` to `error`; that entry is now unreachable and harmless.

## Gemini 4 Carbon, 2026-11-10

- [x] Released 3.49.0 with `gemini-4-carbon` (stable, paid tier only, same API surface and $2/$10/$0.10 launch pricing as `gemini-4-argon`, doubling December 1). Benchmarked at pinned low and high in the benchmark repo: low scores 92.5% (rank 15 of 126), just under Argon low, and high costs 16x more for a lower score ([results](../../benchmark/docs/gemini-4-carbon-benchmark-results.md)).

## Claude Fable 5.2, 2026-11-09

- [x] Released 3.48.0 with `claude-fable-5-2` ($8/$40 per 1M, $0.20 cache reads, same API surface as Fable 5.1). Benchmarked at pinned low and high in the benchmark repo: low matches Fable 5.1's best score at about half the cost and time ([results](../../benchmark/docs/claude-fable-5-2-benchmark-results.md)). Consumers moved off Fable 5.1 the same day: houston crons, skell-e-web, solar-sailer and the orchestrator's notes ([scan and resolution](fable-5-1-references-2026-11-09.md)).

## Provider integration audit, 2026-11-06

- [x] Reviewed the reasoning-state channel and released 3.45.1. Capture every raw OpenAI reasoning item before chat normalization, including collected streams; retain cutoff/refusal metadata and own-provider filtering. Review and live evidence: skell-e-agent `docs/reasoning-state-review-2026-11-06.md`.

- [x] Released 3.45.0 with the reasoning-state channel: `AIResponse.reasoning_state` returns Claude signed thinking blocks and OpenAI encrypted reasoning items and replays them to their own provider only; Responses requests ask for `reasoning.encrypted_content`. Closes R3 (replay half) and A2. Tests: `tests/test_reasoning_state.py`. Live evidence: skell-e-agent `docs/reasoning-state-live-verification-2026-11-06.md`.

- [x] Reviewed 3.44.3 and fixed the missing storage default on current LiteLLM's reasoning-summary route in 3.44.4. Agent contracts now check storage by imported router version. Both router dependency sets and all three agent compatibility runs pass. [Review and evidence](responses-storage-review-2026-11-06.md).

- [x] Reviewed 3.44.0 and corrected alternative-candidate merging, Responses text loss, LiteLLM cache-write reporting, and Gemini prompt-block retries in 3.44.1. Version 3.44.2 also declares the MCP extra required by current LiteLLM, preserves its native refusal field, keeps Gemini embedding groups intact, and verifies fresh dependency installs. Regression tests: `tests/test_audit_review.py` and `tests/test_audit_review_gemini.py`. Cross-repo review and verification: skell-e-agent `docs/provider-audit-review-2026-11-06.md`.

- [x] Released 3.44.0 with the audit's router fixes: Gemini direct tool history (function calls, grouped function responses, thought signatures), multi-choice merge on the OpenAI Responses bridge, Retry-After on the LiteLLM path, 529 retries, 1h cache-write and Haiku 5.5 tier pricing, cache token fields on `AIResponse`, gemini-2.5-flash thinking budget, forced tool choice with budget thinking. Tests in `tests/test_audit_fixes.py`. Findings, evidence and the new-provider checklist: skell-e-agent `docs/provider-integration-audit-2026-11.md`.
- [ ] Open router findings from the audit, by cost: E2 stacked SDK and router retries (up to 9 attempts); E5 out-of-credit needs a never-retried `quota` category; E7 context-length category; P1 effort `max` dropped by LiteLLM for gpt-6/6.1; P2 xhigh workaround keeps gpt-5.5/5.6 tools on chat/completions; R5 reasoning-exhausted reply retried as a fake 500; E13 Gemini intro prices expire 2026-12-01 and 2027-01-01; R2 assistant text dropped beside tool calls on replay; A5 cap cache breakpoints at four; A6 empty user content; C6 carry the provider's error type in `RouterError.details`; E4, E6, E14, P6, P7, P11, G8 one-liners. Sizes in the audit's tables.

## Tool-message cache markers

- [x] Reviewed v3.43.1 and fixed caller-history mutation on the LiteLLM route in v3.43.2. Two blind review rounds completed, the final review was clean, 1,164 tests and 17 subtests passed, and live bridge and tool-result checks passed. [Review and evidence](cache-marker-review-2026-11-06.md).

## Literal text embeddings

- [x] Added `get_embedding(..., literal_text=True)` in 3.38.1 for untrusted search and transcript text. Gemini and OpenAI preserve exact strings and batch size without input filesystem probes or URL/media interpretation. Existing image uploads keep their default path. Consumer migration requires adding this keyword; the Solar Sailer moment-search review lead owns that change. [Supported API](../skell_e_router/Skell-E-Router-DOCUMENTATION.md#literal-text-for-search-queries-and-transcripts).
- [x] Verified 34 HTTP-boundary and response regressions, plus the full suite of 1,075 tests and 17 subtests. Live Gemini and OpenAI checks each returned eight 768-dimensional vectors for eight inputs; ordinary text matched the existing transport within 4.36e-9 for Gemini and exactly for OpenAI. Live Gemini image aggregation passed. Independent security review found no blocking issues. Google may omit usage, and literal Gemini cost estimates can be unavailable; total probe spend is estimated below $0.01.

## Jev classification comparison

- [x] Added base64 image assets to `classify()` with preview-header handling and offline contract tests. Image cost remains unknown until verified with TypeSafe. [First-run checkpoint](jev-images/2026-11-04-first-run.md).
- [x] Completed the Jev image and Solar Sailer import evaluations for about $0.14, reviewed item by item by Stan. With the reworded hand question Jev 1.13 scores 51/52 against Gemini 3.1 Flash Lite's 48/52, and 7/7 against 6/7 on the import benchmark, at about a tenth of the latency. [Scored results](jev-images/2026-11-04-results.md).
- [x] Tested Jev 1.14's box question on pencil-tip position against Stan's 23 labeled tip points (router 3.43.0 added box support). Median miss 121 source px against a 452 px baseline, mark inside the box 43% of the time, confidence honest; a region finder, not a contact-point detector. [Scored results](jev-images/2026-11-04-results.md#pencil-tip-box-added-later-on-2026-11-04).
- [x] Stan declined a fresh-frame confirmation of the reworded hand question on 2026-11-04; its 98% stands as measured on the 52 frames the wording was tuned against, and he confirmed the S-12 "first marks" label.
- [ ] Handed off: Jev tool-tip tracker prototype (hand-holding-tool gate, tip box, crop-and-refine, smoothing, overlay video, speed and cost ledger) on one minute of the stroke-detection test take. Brief in [handoffs/2026-11-04-jev-tool-tip-tracker.md](handoffs/2026-11-04-jev-tool-tip-tracker.md); lives in solar-sailer `benchmarks/jev-tool-tip-tracker/`.
- [x] TypeSafe published its image billing on docs.typesafe.ai/images: image tokens count in `usage.input_tokens` at the text input rate. Router 3.57.2 reports image cost on that basis.
- [ ] Jev rejects images under 512 px wide, so a Solar Sailer adoption would raise its 384 px import frames.

- [x] Added and authenticated Jev support, including all three aliases and Choice/Noul/Score. The 333-call fixture benchmark verified integration and measured speed/cost, but used examples covered by deterministic rules. It does not establish whether Jev can replace an existing AI step. Total task API spend was about $0.0461. No production routing changed. [Evidence and corrected interpretation](jev-classification.md).
- [x] Compared Jev with gpt-5.6-luna on three real AI steps on 2026-09-19: chat routing in skell-e-web (565 labeled messages, Jev 92.4% vs Luna 87.4% vs production 86.9%), support spam triage (120 tickets labeled by the lead, roughly a tie, Jev cheapest and fastest), and rough cut sentence rating in solar-sailer (five episodes, Luna ahead). Runners in scripts/jev_real/, results in docs/jev-real/, Stan-facing write-up in [jev-classification.md](jev-classification.md). Task spend $0.78. No production change.
- [ ] Follow-up: limited live trial of Jev on chat routing. Implemented in skell-e-web behind the `SKELLE_ROUTING_JEV` switch (off, shadow, on) with gpt-5.6-luna deciding below 0.2 confidence; offline replay 515/562 (91.6%). Live since 2026-09-21 (shadow skipped on Stan's call); the secret is bound and live probes routed correctly. Pending: the seven-day audit, tracked in skell-e-web docs/TASKS.md; record the numbers here when it lands.
- [ ] Follow-up: add the contact-form bot pattern (fake name, unrelated email, one Latin word) as a spam example in the Jev spam criteria and rerun the 120-ticket set; optionally have a human pass over docs/jev-real/spam-labels.json.
- [ ] Follow-up (handed off): design a Jev-based rough cut with Stan. Brief in docs/handoffs/2026-09-19-jev-roughcut-brainstorm.md; orchestrator asked to dispatch a Fable 5.1 lead.
- [ ] Follow-up (skell-e-web, reported to orchestrator): backend/benchmarks/routing/routing-labels.jsonl still holds one customer email address in a text_head; redact it there.
- [x] Made the router the only sanctioned Jev path on 2026-09-20: verified `classify()` live against the solar-sailer probe's scoring (answers matched recorded results within model jitter), rewrote the typesafe-ai and skell-e-router skills to ban direct `typesafe_sdk` use, and synced skills to all agent accounts. Migration mapping in [jev-router-migration-target.md](jev-router-migration-target.md).
- [ ] Follow-up (for a migration lead): move remaining direct `typesafe_sdk` call sites (solar-sailer `benchmarks/jev-chapter-split-probe/`) onto `classify()` per [jev-router-migration-target.md](jev-router-migration-target.md).

## Provider error credential disclosure

- [x] Fixed the guarded credential fixture for Windows Python 3.11.9. OS-valid synthetic environment keys and NUL-containing config keys both remain checked for disclosure; h11 and SDK transport assertions prove the NUL key reaches Authorization. All 129 guarded cases passed against current source and benchmark's installed router using `D:/agent-builds/benchmark/python-3.11.9-2026-11-28/runtime/Scripts/python.exe`; one blind security review was clean. Unblocks benchmark's [Python unpin and runtime rebuild](../../benchmark/docs/benchmark-maintained-runtime.md#base-interpreter), which must refresh the validation-file hash before accepting the new runtime.
- [x] Fixed v3.26.2 provider error and traceback disclosure in v3.26.3 source `63b5fd22bacef9100b09cdee355bd8839439be78`. All 781 tests pass on source and wheel, the actual Houston helper passes offline, and fresh independent Astra review is clean in round 2 of the three-round cap. [Reproduction, validation and release record](credential-error-security.md).
- Router batch and shared-Python rollout permanently halted by Stan on 2026-09-05. The source fix is complete; no installation, phase A or activation will occur under this assignment. [Rollout preparation](credential-error-rollout.md), [SDK baselines](credential-error-sdk-baseline.json), exact recovery artifacts and [isolated-copy reconciliation](isolated-router-credential-exposure.md) are preserved as historical evidence. These are closed preparation records, not active upgrade tasks.

## Houston TLDR output limit

- [x] Released and installed v3.26.2 on 2026-09-04. The actual helper sends `max_completion_tokens=600` to OpenAI through the installed router. All 727 tests pass and the blind review was clean. [Contract and integration evidence](houston-output-limit.md). The Houston lead owns helper response validation and app shipping.

## Model registry follow-ups (from 2026-07-21 model-gap work)

- [x] **Swap `kimi-k2.6` → Kimi K3** — done 2026-07-22 (v3.16.0): Moonshot's K3 API launched early (Jul 16), so `kimi-k3` now routes first-party via `api.moonshot.ai` (MOONSHOT_API_KEY, $3/$15 per 1M) and the `kimi-k2.6` DeepInfra stand-in was removed.
- [x] **Add Kimi K3.1 Pro** — done 2026-10-26 (v3.41.0): `kimi-k3.1-pro` ($2/$10) and `kimi-k3.1-pro-highspeed` ($4/$20) route first-party like `kimi-k3`. Benchmarked in benchmark's `docs/kimi-k3-1-pro-benchmark-results.md`.
- [ ] **Re-evaluate Kimi hosting** once K3.1 Pro open weights land on third-party hosts (Moonshot promised by Nov 4, 2026). A host may undercut Moonshot's first-party pricing, but check latency first (DeepInfra ran Kimi-K2.6 at ~3.5 min/answer).
- [x] **Remove or replace the dead Groq entries** — done 2026-09-25 (v3.33.0) as part of the retired-model sweep; `groq-compound`, `groq-compound-mini`, `qwen3-32b` and `kimi-k2-0905` are gone and the Groq-only request code with them. Audit in [model-deprecation-audit-2026-09-25.md](model-deprecation-audit-2026-09-25.md).
- [ ] **Add Gemini 3.5 Pro when it goes GA** — still in limited Vertex preview as of Jul 21, 2026; Google shipped 3.6 Flash instead and teased Gemini 4.
- [x] **Consider DeepSeek first-party API** — closed 2026-09-12 (v3.27.0). DeepSeek retired V4-Flash and repriced; for the new `deepseek-v4.1-flash`, DeepInfra ($0.20/$0.60 per 1M) is cheaper than first-party peak ($0.30/$1.20). No DEEPSEEK_API_KEY needed. Revisit only if DeepInfra lags a future DeepSeek release.
- [ ] **Decide the fate of `deepseek-v4-flash`** — DeepSeek first-party retired the model on 2026-09-10 (requests now route to V4.1-Flash). DeepInfra still serves the original weights, so the alias keeps working; removal needs Stan's sign-off. Re-checked 2026-09-25: DeepInfra still lists it as active, so it stayed in the retired-model sweep.

## Retired-model sweep follow-ups (from 2026-09-25 audit)

- [x] **Delete the ten deprecated aliases** — done 2026-09-25 (v3.34.0) on Stan's call; the six xAI grok ids and four Nemotron ids are removed outright, and skell-e-web is being repointed in parallel (super-fast default becomes gpt-6-luna).
- [x] **Removed `o1`, `o3`, `gpt-5`, `gpt-5-mini` and `gpt-5-nano`** on 2026-12-22, unreleased. OpenAI's model list has none of them and a direct call to each returns 404. Repointed the same day: skell-e-scripter's picker (`o1` to `gpt-5.6-sol`) and the skell-e Slack bot's `/o1`, `/o3` and `/v5` tags (to `gpt-5.6-sol`). Benchmark's `config.yaml` dropped all five and keeps their stored results. skell-e-web already maps the old names to newer models. Solar Sailer names `gpt-5` only in its frozen legacy scripts (`main.py`, `modules/`), which do not use the router; its editor does not use any of the five.
- [x] Solar Sailer moved past this removal with its `3.64.0+solar2` build.
- [ ] 2026-12-22: OpenAI shuts down `gpt-5.4-nano` and `gpt-5.3-codex` on 2027-04-01 (named replacements `gpt-6-luna` and `gpt-6.2-sol`). They are registered at `skell_e_router/model_config.py:229` and `skell_e_router/model_config.py:236`. Remove them before that date.
- [ ] **Before 2027-05-07: drop `gemini-3.1-flash-lite`** — Google shutdown date; replacement gemini-3.5-flash-lite. skell-e-web's RAG subagent and routing-classifier fallback, solar-sailer's editor config and beverly-bica's OCR tool all pin it.
- [ ] **Watch `gemini-3-flash-preview`** — no date yet, but Google already names gemini-3.6-flash as its replacement.
- [x] **Dropped `claude-sonnet-4-5-20250929` on 2026-10-01 (v3.37.0)** after Anthropic announced its retirement for 2026-11-24 (availability may degrade from 2026-10-30). Replacement `claude-sonnet-5`. Benchmark `config.yaml`, skell-e-web (`backend/constants.py`, `proko-app/src/app/model-options.constants.ts`, `backend/benchmarks/looping_bench.py`; the old id now maps to `claude-sonnet-5` in `RETIRED_MODEL_FALLBACKS`) and skell-e-scripter (`backend/services/ai_service.py`) were repointed the same day. [Plan](plans/2026-10-01-sonnet-4-5-retirement.md).
- [ ] **Watch `claude-haiku-4-5` and `claude-opus-4-5`** — earliest possible retirement dates are claude-haiku-4-5 (2026-10-15) and claude-opus-4-5 (2026-11-24). Nothing announced; Anthropic gives 60 days' notice.

## OpenRouter / GLM 5.3 Flash follow-ups (from 2026-08-27 work)

- [ ] **Update glm-5.3-flash pricing when the 50% launch discount ends** — router `pricing` dict (model_config.py) and benchmark config.yaml both carry the discounted $0.075/$0.25 per 1M; undiscounted list is $0.15/$0.50 ($0.03 cached). Check https://openrouter.ai/z-ai/glm-5.3-flash.
- [ ] **Re-check the Z.AI endpoint if GLM answers ever look wrong** — one transient cross-prompt contamination incident during launch-day load, details in benchmark's docs/glm-5.3-flash-benchmark-results.md. Model is pinned to z-ai with fallbacks allowed (extra_body on the model entry).

## Gemini Flash intro pricing

- [ ] **Update gemini-3.7-flash and gemini-3.8-flash pricing on 2027-01-01** — intro $0.75/$3.75 (cache $0.075) doubles to $1.50/$7.50 (cache $0.15). Change `_PRICING` in gemini_direct.py and both entries in benchmark's config.yaml. Source: https://ai.google.dev/gemini-api/docs/pricing.

## Benchmark notes

- MiniMax-M3 (4×) and Kimi-K2.6 (1×) time out on the largest ~30k-token clipping prompts via DeepInfra (see benchmark run 20260722_030307_4e84ca). Re-run those pairs if DeepInfra latency improves.
- Kimi-K3 (Moonshot first-party) also failed 2 of those clipping prompts (`clipper_v30`/`v31`, run 20260723_013149_c03f00) after ~90 min of retries at reasoning high; the ones that succeeded took 20–90 min each. Re-run those two if Moonshot capacity improves, or try reasoning low for that prompt family.

## Dev environment

- [x] Derive `skell_e_router.__version__` from package metadata instead of a separate literal. Done in 3.31.1: `__version__` now comes from `importlib.metadata` (fallback `0.0.0+uninstalled` for uninstalled checkouts), guarded by tests/test_version.py; probe/verify scripts accept the missing literal. See [consumer verification](router-consumers-2026-09-22.md).
- [ ] `python -m pytest` on Stan's PC dies at startup because the global `logfire` pydantic plugin imports a missing `opentelemetry.sdk`; run tests with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` until the global env is repaired or the plugin is pinned out in pytest config.
- [ ] Jev rough cut round two, handoff at [docs/handoffs/2026-09-20-jev-roughcut-round-two.md](handoffs/2026-09-20-jev-roughcut-round-two.md); retakes panel wiring and the benchmark page arm handed to a solar-sailer lead via [docs/handoffs/2026-09-20-retakes-panel-jev-pick.md](handoffs/2026-09-20-retakes-panel-jev-pick.md). Round one (2026-09-20) built a Jev-only rough cut in scripts/jev_real/roughcut_jev.py: 80.47 sentence points with modules on the 18 ladder episodes, 17th of 24, 3.2 under the best Luna arm and 6.0 under the shipped Opus agentic, about 6 s and $0.05 per episode. Design and status: [spec](superpowers/specs/2026-09-20-jev-roughcut-design.md); results: docs/jev-real/roughcut-jev-heldout.md. Next levers, pending Stan's call: a paragraph or topic-block pass for the critiques (reuse the production Retakes module's paragraph flags), the over-keeping on greco-2.2-thumbnailing (kept ratio 178%), and the retake pass as a standalone retakes-panel feature in solar-sailer. Round-one spend about $2.40.
