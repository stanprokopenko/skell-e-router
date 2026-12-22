For developers reviewing `1db59d3` against `c267930`. The chat fix works. Two pre-existing Deep Research failures block clearance on google-genai 3.12.0.

## Deep Research

1. High. The default request returned HTTP 404 on v1beta. Google [shut down the December agent on October 23](https://aistudio.google.com/docs/deprecations#managed-agents). Use `deep-research-preview-04-2026` for both defaults in `gemini_deep_research.py:113,123`.
2. High. With that replacement, Google completed a live Apollo 11 query. The SDK returned 383 characters including the correct year. The router returned no text, no input or output counts, and 59,367 total tokens. Both streaming methods raised `STREAM_FAILED` when the real SDK decoded a simulated stream using [Google's documented events](https://aistudio.google.com/docs/deep-research#long-running-tasks). Streaming was tested offline only.

Update `gemini_deep_research.py:173-245,563-596,1048-1066` to read `output_text`, `steps`, `total_input_tokens`, `total_output_tokens` and the current events `interaction.created`, `step.delta` and `interaction.completed`. Preserve older SDK formats. Test a successful report and both streams on both SDK generations. The new test at `tests/test_gemini_api_version.py:87` checks the URL with a chat model and a simulated 404.

## Why keep one API version

Google listed all 14 distinct chat registry IDs on v1beta. Only the two preview IDs were absent on v1. Through the router, Flash Preview returned 404 on v1 and replied on v1beta. Stable 3.5 Flash Lite identified a red square through the same required function on both versions. Both reported 1,140 input and 16 output tokens, with no safety ratings.

[Google's feature table](https://aistudio.google.com/api-reference/api-versions) and the [v1](https://generativelanguage.googleapis.com/$discovery/rest?version=v1) and [v1beta](https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta) schemas agree on structured output, core tools, image input, usage and safety fields. Beta adds fields such as cached tokens in `countTokens`. The direct path exposes neither a response schema nor a separate token count call. Image generation goes through LiteLLM. I did not test blocked prompts or image generation live.

Keep the explicit beta version for now. Google gives v1 stronger compatibility guarantees, but a model split alone cannot cover beta-only features. Check the two live examples at SDK upgrades. Revisit when all required operations have stable support.

## Test follow-ups

LiteLLM 1.106.6 passed all 2,012 tests. The missing pin now exits 2 even with `--also`. The compatibility test observes both values of `drop_params`. No non-Gemini runtime files changed.

- Medium. Reject conflicting pins or clearly flag overrides in `scripts/test_litellm_versions.py:65,102`. With 1.106.6 present, `--web-version 1.100.1` scheduled only the minimum and labeled it production. Parse the whole version so a prerelease suffix cannot silently disappear.
- Medium, pre-existing. With `LITELLM_LOCAL_MODEL_COST_MAP=True`, the same 10 OpenAI audio tests failed on both commits. The bundled model list lacks `gpt-6.3-astra`. The online list marks it audio capable. All 102 audio tests passed on both commits with default settings. Cover the offline case so audio support does not depend on a successful download.
