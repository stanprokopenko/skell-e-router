For developers reviewing the OpenAI audio fix at `ba27281`, range `1db59d3..ba27281`.

# OpenAI audio and LiteLLM's model list

Hold the merge. I reproduced one HIGH. A failed OpenAI request can enable audio on an unrelated Azure deployment in the same process. I found no error in the cost the router reports for Astra.

## HIGH. OpenAI changes another provider's audio setting

`skell_e_router/openai_responses.py:191-195` picks the bare name first without checking who owns it. LiteLLM shares this list across callers. The lock prevents duplicate writes by the router, but it cannot tell the router which row to change.

I reproduced this on 1.106.6 and 1.114.2 with the packaged list and no provider traffic.

1. Use LiteLLM's public `register_model` to add a deployment named `gpt-6.3-astra` with `litellm_provider="azure"`, `mode="responses"` and `supports_audio_input=False`. An Azure Responses conversion drops the clip.
2. Build an OpenAI request for `openai/gpt-6.3-astra` with one WAV part. The router sets the Azure flag to true, then refuses the OpenAI request with `INVALID_INPUT`.
3. Repeat the same Azure conversion. It now includes the clip. The flag stays true after the failed OpenAI request. This requires a shared process with a name collision. I did not see that setup in the stock lists.

On 1.114.2, two OpenAI rows with audio explicitly false also reproduce the refusal. The router writes the bare row while LiteLLM reads the prefixed row.

Fix before merge. Prefer the matching OpenAI row. If another provider owns the bare name, leave it alone. In a separate check, registering `openai/gpt-6.3-astra` with `litellm_provider="openai"`, `supports_audio_input=True` and `custom_llm_provider="openai"` preserved Azure's rejection and enabled both OpenAI lookups on both newer versions. Only use that keyword where supported. LiteLLM 1.100.1 lacks it and passes the clip without registration. Add both collision cases to the tests and check the actual conversions and prices.

## Other findings

- Medium. At `skell_e_router/openai_responses.py:218-225`, the first capability check can go stale. I paused a 1.114.2 host reload after it published a replacement row with audio disabled and before it replayed registrations. The precheck saw true, the real conversion dropped the clip, and the router skipped recovery and raised `INVALID_INPUT`. Replay then restored support. The current public download already says true. Check again when audio disappears, allow a bounded rebuild and keep the final refusal if the clip still differs. The test at `tests/test_audio_litellm_model_list.py:325` only switches lists between requests.
- Low. At `tests/conftest.py:38-40`, the remote check can pass too soon. I saw `source="remote"` while the live Astra entry still had no prices, just before LiteLLM called `_install`. Wait for the startup refresh to finish on 1.114.2 and verify the installed list. Retain the timeout and wrong-list failure.
- Low. At `tests/test_audio_litellm_model_list.py:32,57-60`, the fixture restores a compatibility dictionary that 1.114.2 leaves empty. After fixture teardown the entry was gone, but calling `reapply_runtime_model_cost_registrations()` brought it back. Save and restore the actual registration state where supported or isolate reload tests in a fresh process.

## What I verified

I reran the full suite in sequence on LiteLLM 1.100.1, 1.106.6 and 1.114.2, each with the bundled and downloaded lists. All six runs passed 2,038 tests each. The extra checks below used the real LiteLLM request conversion without calling a model.

- On the bundled list the real conversion produced zero audio parts, then one after registration on 1.106.6 and 1.114.2. On 1.100.1 it produced one on the first try and wrote no row. The request tests capture the outgoing body. The eight-thread test observed one registration.
- An unlisted model gained no price fields. LiteLLM's own `cost_per_token` returned zero both before and after registration on both newer bundled lists. The router used the registry and returned $0.048 for 1,000 input and 1,000 output tokens. Solar Sailer's price check also gives the registry priority.
- A priced OpenAI entry retained its rates, cache price and input limit. The claim that only one field changes is too strong. LiteLLM also filled in fields such as `key` and `supports_reasoning`. The test at line 123 only checks fields in the original sample. The text request comparison passed.
- I held 1.114.2's real background download until after registration, then released it. The downloaded input, cached input and output rates survived at $8, $0.40 and $40 per million tokens. The input limit stayed at 922,000. LiteLLM added `key` and `max_tokens` during replay.
- Only GPT-6.3 Astra has the OpenAI audio flag in the router. Other OpenAI models still fail before transport. The Gemini and Meta request checks passed.

## Merge coordination

I used `git merge-tree` against each branch separately.

- `fix/deep-research-sdk3` at `22f0efb` merges the script cleanly. Only `tests/test_litellm_versions_script.py` conflicts. Keep both the pin checks and the two-list tests.
- `ci/test-matrix` at `522b21e` conflicts in `scripts/test_litellm_versions.py`, `tests/conftest.py` and `tests/test_litellm_versions_script.py`. Run both lists inside each LiteLLM and Google SDK pair, report failures per pair and list, and preserve the list check. GitHub invokes that script for each pair.

Local evidence is in `.agent-scratch/2026-12-22-audio-pricing-review/`. See `azure.py`, `probe.py`, `scopedcheck.py` and their logs.
