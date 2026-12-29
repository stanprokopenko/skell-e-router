# skell-e-router

Simple AI router using LiteLLM with Gemini Deep Research Agent support.

## Install

Needs Python 3.11 or later.

```bash
pip install git+https://github.com/stanprokopenko/skell-e-router@main
```

## Quick Start

### AI Completion

```python
from skell_e_router import ask_ai

response = ask_ai(
    "gemini-3.8-flash",
    "Explain quantum computing in simple terms",
    verbosity="response"
)
```

### Gemini 2.5 redirects

`gemini-2.5-pro` now calls `gemini-3.8-flash`; `gemini-2.5-flash` now calls `gemini-3.5-flash-lite`. The aliases use each successor's parameter rules and prices, and rich responses name the successor. Provider-prefixed aliases also work. `gemini-2.5-flash-lite` stays unchanged. This follows [Google's December 1, 2026 redirect](https://ai.google.dev/gemini-api/docs/deprecations).

### Output token limits

Pass `max_tokens=600` to cap generated tokens on OpenAI reasoning models, including `gpt-5.6-luna`. The router forwards the provider's output-limit field. The cap includes reasoning tokens, so the visible answer may be shorter or empty. See the [parameter contract](skell_e_router/Skell-E-Router-DOCUMENTATION.md#output-token-limits) for aliases and validation rules.

### Classification with Jev

Direct TypeSafe support with offline contract tests and authenticated verification. Jev returns typed decisions rather than text, so use `classify()` instead of `ask_ai()`. See the comparison report below for measured performance and its limits.

```python
from skell_e_router import classify

result = classify("jev", "I was charged twice.", {
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this message?",
        "criteria": {"billing": "Payments or refunds", "technical": "Bugs or outages"},
    }
})
print(result.answers["team"]["choice"])
print(result.answers["team"]["probabilities"])
```

Set `TYPESAFE_API_KEY`, or pass `config={"typesafe_api_key": key}`. The `jev` alias pins `jev-1.13.0`; `jev-latest` follows TypeSafe upgrades. To pin a version yourself, pass its full id: `jev-1.13.0`, `jev-1.14.0` (added in 3.53.0) or `jev-1.16.0` (added in 3.70.0). See the [classification reference](skell_e_router/Skell-E-Router-DOCUMENTATION.md#classification-with-jev) and [research and comparison status](docs/jev-classification.md).

Version 3.45.1 preserves every OpenAI reasoning item before chat normalization, including responses with several items. Version 3.45.0 added `AIResponse.reasoning_state`, the reasoning a model expects back on its next turn. Replay it on the assistant message as `reasoning_state`; each provider gets only its own state back, and OpenAI Responses requests ask for `reasoning.encrypted_content`. See [CHANGELOG.md](CHANGELOG.md).

Version 3.44.2 supports current LiteLLM installs, preserves refusal text, and keeps combined Gemini embeddings together. Version 3.44.1 keeps alternative answers separate, preserves all Responses text, reports Claude cache writes on the LiteLLM route, and stops retries after Gemini blocks a prompt. See [CHANGELOG.md](CHANGELOG.md).

Version 3.44.0 fixes ten provider-integration bugs from the 2026-11-06 audit. Gemini now receives tool calls and tool results in its native format, LiteLLM's Responses API path keeps a tool call that arrives next to text, Anthropic 529 overloads retry, and Anthropic cost covers 1-hour cache writes and Haiku 5.5's above-100k tier. `AIResponse` gains `cache_read_tokens` and `cache_write_tokens`. See [CHANGELOG.md](CHANGELOG.md).

Version 3.43.2 keeps Anthropic cache adjustments out of the caller's saved conversation on the LiteLLM path. Reusing a conversation no longer retains a one-hour cache setting added for an earlier request.

Version 3.43.1 fixes two Anthropic tool-loop bugs. A `role: tool` message whose content is a block list (skell-e-agent 0.8.7 sends one when a CachePoint follows a tool return) now becomes real `tool_result` content instead of a Python repr of the list, and a `cache_control` marker on the tool message or inside its blocks is carried onto the `tool_result` block (the skell-e-agent 0.8.8 contract). The router also enforces Anthropic's non-increasing cache TTL rule itself on both provider paths: any caller marker ahead of a 1h marker is raised to 1h instead of failing the request with HTTP 400. See [prompt caching](skell_e_router/Skell-E-Router-DOCUMENTATION.md#prompt-caching-enable_caching).

Version 3.43.0 adds TypeSafe box questions to `classify()`: `{"type": "box", "instructions": ...}` with image assets returns one `box` of edge fractions plus confidence, validated by the router. Jev 1.14 answers them; Jev 1.13 rejects them. See the [classification reference](skell_e_router/Skell-E-Router-DOCUMENTATION.md#classification-with-jev).

Version 3.42.0 adds `classify(..., assets=...)` for TypeSafe's base64 PNG/JPEG image preview API. A real-frame smoke test passed on Jev 1.13 and 1.14. Since 3.57.2 image calls report `cost`: TypeSafe bills image tokens at the text input rate and counts them in `input_tokens`. See [image assets](skell_e_router/Skell-E-Router-DOCUMENTATION.md#image-assets).

### Image Input (Vision)

Send an image alongside your prompt. You can pass a local file path, a URL, or a base64 data URI — the router handles encoding for you.

```python
from skell_e_router import ask_ai

response = ask_ai(
    "gemini-3-pro-preview",
    "What does this image say?",
    images=["path/to/photo.jpg"],
)
print(response)
```

This works with any vision-capable model across providers (Gemini, GPT-4o, Claude, etc.).

### Audio Input

Send an audio clip alongside your prompt. Same accepted forms as `images` — a local file path or a base64 `data:audio/...` URI.

```python
from skell_e_router import ask_ai

response = ask_ai(
    "gemini-3-pro-preview",
    "Transcribe and summarize this clip.",
    audio=["interview.mp3"],
)
```

Use 3.59.1 or later for OpenAI audio. Pass clips in `audio=` or as `input_audio` parts in a message's content list. A single object in place of that list could send audio as text in 3.59.0.

Gemini 2.5+/3.x and `gpt-6.3-astra` accept audio. For every other OpenAI model and every Anthropic model, the router raises `RouterError("UNSUPPORTED_MODALITY")` before sending.

**Format support**: `mp3`, `wav`, `ogg`, `m4a/mp4` and `webm` work on both. `flac` is Gemini-only and raises `INVALID_INPUT` on OpenAI.

**Cost on OpenAI**: about 1,200 input tokens per minute of audio. A six-second WAV was 159 input tokens, $0.0019, on 2026-12-15.

**Size**: OpenAI takes up to 50 MiB per inline clip after base64 encoding, 64 MiB of decoded audio per request and 20 minutes per recording. The router raises `INVALID_INPUT` above the byte limits without sending. On Gemini, for files larger than ~20 MB use `upload_file()` and pass via `files=[ref]`.

### Video Input

Send video to a Gemini model with `video=`. Each item is a local file path, a base64 `data:video/...` URI, or a `GeminiFileRef` from `upload_file()`.

```python
from skell_e_router import ask_ai, upload_file

# Short clip, sent inline (up to 100 MB)
response = ask_ai("gemini-4-neon", "Which take has the cleanest delivery?", video=["take-3.mp4"])

# Long or reused video: upload once, then reference it
with open("episode.mp4", "rb") as f:
    ref = upload_file(f, "video/mp4", display_name="episode.mp4")
response = ask_ai("gemini-4-neon", "Summarize this episode.", video=[ref])
```

`upload_file()` returns once Gemini has finished processing the file, and Google deletes uploads after 48 hours. Video needs a Gemini model; any other model raises `RouterError("UNSUPPORTED_MODALITY")`. See the [video reference](skell_e_router/Skell-E-Router-DOCUMENTATION.md#video-input).

### Image Generation

Generate images using the `nano-banana-3` model. Use `rich_response=True` to access the generated image data.

```python
import base64
from skell_e_router import ask_ai

response = ask_ai(
    "nano-banana-3",
    "Generate a watercolor painting of a sunset over the ocean",
    rich_response=True,
)

# Save the generated image
if response.images:
    data_url = response.images[0]["image_url"]["url"]
    header, encoded = data_url.split(",", 1)
    with open("output.png", "wb") as f:
        f.write(base64.b64decode(encoded))
```

You can also combine image input and output — send a reference image and ask the model to generate something based on it:

```python
response = ask_ai(
    "nano-banana-3",
    "Create a painting inspired by this photo",
    images=["reference.jpg"],
    rich_response=True,
)
```

For standalone image files, `generate_image()` hands back decoded bytes plus a `save()` helper. One call covers OpenAI GPT-Image, ByteDance Seedream on DeepInfra, and Gemini.

```python
from skell_e_router import generate_image

resp = generate_image("gpt-image", "a simple red circle on white", quality="low")
resp.save("circle.png")
print(resp.cost, resp.input_tokens, resp.output_tokens)

# Same call, cheaper provider — Seedream bills a flat $0.04 per image
resp = generate_image("seedream-4.5", "a simple red circle on white", size="2048x2048")
resp.save("circle.jpg")   # returns JPEG; resp.format says what the bytes really are

# Pass reference images to edit instead of generate
resp = generate_image(
    "gpt-image-2.5-sunburst",
    "put this character on a beach at sunset",
    images=["character.png"],
    size="1536x1024",
    quality="high",
    n=2,
)
resp.save("out/", stem="beach")  # ['out/beach_0.png', 'out/beach_1.png']
```

Available models: `gpt-image` / `gpt-image-2.5` (both the fast `gpt-image-2.5-flare`), `gpt-image-2.5-sunburst`, `gpt-image-2`, `seedream-4.5`, `seedream-4`, `seedream-5-pro`, and `nano-banana-3` / `gemini-3-pro-image` / `nano-banana-pro`.

`quality`, `background`, `output_format` and `output_compression` are GPT-Image only. Setting one on Seedream or Gemini raises `RouterError("INVALID_PARAM")` instead of silently ignoring it; the defaults pass everywhere. See [the technical reference](skell_e_router/Skell-E-Router-DOCUMENTATION.md#image-generation-generate_image) for sizes, quality tiers, pricing, and error codes.

### Embeddings

Route embedding calls through skell-e-router with `get_embedding()`. Supports OpenAI text embeddings and Gemini multimodal embeddings.

```python
from skell_e_router import get_embedding

# Literal text → list[float], safe for search queries and transcripts
v = get_embedding("openai-embedding-3-large", "hello world", literal_text=True)

# Batch → list[list[float]]
vs = get_embedding(
    "openai-embedding-3-large",
    ["doc 1", "doc 2", "doc 3"],
    literal_text=True,
)

# Multimodal aggregation (Gemini): text + image → one fused embedding
v = get_embedding(
    "gemini-embedding-2",
    [["a red shoe on wood", "shoe.jpg"]],
)
```

Use `literal_text=True` for untrusted text with either provider. It preserves exact strings and one vector per batch item, without probing file paths or interpreting URLs and media. The default retains automatic local-file uploads and media detection for existing callers. Nested media inputs use the default path.

Available models: `openai-embedding-3-large`, `openai-embedding-3-small`, `gemini-embedding-2`. See [the technical reference](skell_e_router/Skell-E-Router-DOCUMENTATION.md#embeddings) for the capability matrix, input shape rules, and error codes.

### Deep Research

```python
from skell_e_router import ask_deep_research

result = ask_deep_research(
    "Research the competitive landscape of EV batteries",
    verbosity="info"
)
print(result.text)
```

## API Keys

Set the environment variable for the provider you're calling:

```
OPENAI_API_KEY
GEMINI_API_KEY
ANTHROPIC_API_KEY
GROQ_API_KEY
XAI_API_KEY
OPENROUTER_API_KEY
MOONSHOT_API_KEY
META_API_KEY
```

Only the one you need is required — you don't need them all.

> **OpenRouter models** (`glm-5.3-flash`) use the `OPENROUTER_API_KEY`.

> **Moonshot models** (`kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`, `kimi-k3`) use the `MOONSHOT_API_KEY`. They always reason; set `reasoning_effort` to `low`, `high`, or `max` (default `max`). Moonshot fixes temperature server-side, so the router drops it. `kimi-k3.1-pro` costs $2 input, $0.20 cache reads and $10 output per million tokens; the Highspeed variant is the same model 2-3x faster at $4 / $0.20 / $20. See Moonshot's [pricing](https://platform.kimi.ai/docs/pricing/chat).

> **Meta models** (`muse-ember-1.1`, `muse-spark-1.2`, `muse-spark-1.2-contributor`, `muse-spark-1.1`) use the `META_API_KEY` and need billing set up on the Meta account. They always reason, so `reasoning_effort` `none` is rejected. `muse-ember-1.1` takes `minimal`, `low`, `medium`, `high`, `xhigh` or `max` (Meta's default is `max`); the Muse Spark models stop at `xhigh`. Meta rejects `stop` and any `tool_choice` other than `auto`. `muse-ember-1.1` costs $0.07 input, $0.002 cache reads and $0.35 output per million tokens. See Meta's [pricing](https://dev.meta.ai/docs/pricing-rate-limits).

> **Groq-hosted models** (`gpt-oss-120b`, `gpt-oss-20b`) use the `GROQ_API_KEY`.

You can also pass keys directly so your code doesn't depend on environment variables:

```python
response = ask_ai(
    "gpt-5.6-sol",
    "Explain quantum computing",
    config={"openai_api_key": "sk-..."},
)
```

### Where the router looks for a key

For each key the router tries, in order:

1. The `config` dictionary passed to the call.
2. The environment variable.
3. 1Password, by running `op read "op://<vault>/<NAME>/credential"` against the one vault the service account can read. This requires `OP_SERVICE_ACCOUNT_TOKEN` and an installed copy of `op` on `PATH`. On Windows, use WinGet. The router skips project folders even if they come first on `PATH`. See `_op_install_dirs` in `utils.py` for the supported installation folders.

The router names no vault. It runs `op vault list` and uses the vault when the service account can read exactly one. A service account that can read several vaults gets no 1Password lookup until `SKELL_E_ROUTER_OP_VAULT` holds the name or id of the vault to use. A value that cannot be a vault name, such as one with a `/` in it, turns the 1Password step off.

The first read takes about 2.5 seconds, one to find the vault and 1.5 for the key. Later keys take about 1.5 seconds each. The router caches the vault and each key for the life of the process under the same service account token and `SKELL_E_ROUTER_OP_VAULT` value. It retries a failed read or a failed vault search after 60 seconds. Restart a running process to pick up a changed vault item.

The router always passes the key it found to the provider, so LiteLLM and the provider SDKs never do their own environment lookup.

`resolve_secret("NAME", config=None)` runs the same lookup for any variable name and returns `None` when nothing has it.

Call `clear_vault_cache()` on sign-out to forget vault results and discard outstanding reads. `vault_retry_at(name)` returns the retry deadline on the Python `time.monotonic()` clock for a cached item or vault search failure, or `None` without a cached failure. Neither function starts a lookup.

## Testing and releasing

GitHub runs the whole offline suite on every push and pull request, once for each supported LiteLLM with each supported google-genai, and once for each older Anthropic SDK. Each of those runs twice, on the model list LiteLLM downloads and on the one inside its package, which Solar Sailer uses. The result shows on the commit and on the pull request. The workflow is `.github/workflows/tests.yml`. It has no secrets and makes no provider calls. It runs on Linux with Python 3.11, so three Windows-only tests are skipped there. Run the suite on Windows to cover them.

The supported versions are listed once, in `pyproject.toml` under `[tool.skell-e-router.tested-versions]`. To add or drop one, edit that list and keep it oldest first. The script and the workflow both read it. The script stops if the list misses the minimum LiteLLM or Anthropic SDK in `dependencies`. The router refuses Anthropic SDK majors above the newest one listed (`<3`). To allow the next major, add it to the list and raise that limit in the same change. When skell-e-web is checked out next to this repo, it also stops if the list misses that repo's production pin or if it cannot read one exact `litellm==` pin there. GitHub cannot see skell-e-web, so when its pin changes, update the list here.

Run the same matrix locally with Python 3.11 or later:

```bash
python scripts/test_litellm_versions.py --venv-dir <folder for the environments>
python scripts/test_litellm_versions.py --venv-dir <folder> --litellm 1.106.6 --google-genai 3.12.0 --anthropic 2.25.0  # one failing combination
python scripts/test_litellm_versions.py --venv-dir <folder> --also 1.115.0  # a LiteLLM you plan to move to
```

Plain `pytest tests` covers only the versions installed. On LiteLLM 1.100.1 two streaming tests in `tests/test_output_limits.py` fail until the `o200k_base` tokenizer has been downloaded once: `python -c "import litellm, tiktoken; tiktoken.get_encoding('o200k_base')"`. LiteLLM must be imported first, because it moves the tokenizer cache to its own folder. The script does this itself.

Before a release:

1. Run the script on a PC with skell-e-web checked out, so its production pin is compared with the list. `--list-json` makes only that check, in seconds.
2. Bump `version` in `pyproject.toml` and add the entry to `CHANGELOG.md`.
3. Push, and wait for every combination to pass on that commit. Do not build a wheel or move another repo's pin to a commit with a failed run.

## Documentation

Version 3.31.1 derives `__version__` from the installed distribution metadata (`importlib.metadata`) instead of a hardcoded literal, which had drifted (3.31.0 reported itself as 3.30.1). Uninstalled source checkouts report `0.0.0+uninstalled`.

Version 3.26.5 defaults direct-SDK Anthropic calls to each model's published output cap (128k for the current Claude family, 64k for haiku 4.5 / opus 4.5 / sonnet 4.5, from the Models API) instead of 4096 when the caller sets no `max_tokens`. Pass `max_tokens` to cap lower.

Version 3.26.4 lets direct-SDK Anthropic calls ask for `max_tokens` above the SDK's ~21k non-streaming guard: the router streams under the hood and returns the assembled response, so long tool-call arguments (30k-token files) no longer need a streaming caller.

Version 3.26.3 protects provider failure diagnostics from credential disclosure, including escaped header values and Python exception chains. Errors keep safe categories and HTTP status numbers. See the [error contract](skell_e_router/Skell-E-Router-DOCUMENTATION.md#provider-error-diagnostics) and [security release record](docs/credential-error-security.md).

### Direct SDK Path

Gemini and Claude models bypass LiteLLM by default, calling the provider SDK directly for lower latency (eliminates 0.3-1.7s overhead). This is controlled per-model via `use_direct_sdk` and can be overridden per-call:

```python
# Force LiteLLM path even for direct-SDK models
response = ask_ai("claude-sonnet-4-6", "Hello", direct_sdk=False)

# Force direct SDK path
response = ask_ai("claude-opus-4-6", "Hello", direct_sdk=True)
```

### Streaming

Gemini and Claude models support streaming via the direct SDK path:

```python
# Gemini streaming
for chunk in ask_ai("gemini-2.5-flash", "Tell me a story", stream=True):
    print(chunk.text, end="", flush=True)

# Claude streaming (returns a context manager)
with ask_ai("claude-sonnet-4-6", "Tell me a story", stream=True) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

### Function Calling

```python
tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
}}]

# Works with both Gemini and Claude models
response = ask_ai(
    "claude-sonnet-4-6", "What's the weather in NYC?",
    tools=tools, tool_choice="auto", rich_response=True
)
print(response.tool_calls)
```

### Reasoning Effort / Thinking

Control thinking depth across providers with `reasoning_effort`:

```python
# Works with Gemini, Claude, and other thinking models
response = ask_ai("gemini-3.1-flash-lite-preview", "Solve this", reasoning_effort="low")
response = ask_ai("claude-opus-4-6", "Analyze this code", reasoning_effort="high")

# Budget tokens (explicit control, Claude & Gemini)
response = ask_ai("claude-sonnet-4-6", "Solve this math problem", budget_tokens=4096)

# Thinking dict (full control, Claude)
response = ask_ai("claude-sonnet-4-6", "Complex task", thinking={"type": "enabled", "budget_tokens": 2048})
```

`gpt-6.3-astra` is OpenAI's flagship reasoning model, released December 11, 2026. `gpt-6.2-astra` is the version it replaced, released November 17, 2026. Both use the Responses API bridge and accept `low`, `medium`, `high`, `xhigh`, and `max`; `none` is rejected. Both have a 1,050,000 token context and a 128,000 token output limit. Input costs $8 per million tokens, output $40, and cache reads $0.40. Cache writes cost $10. The cost estimate applies 2x input and cache rates and 1.5x output rates above 272,000 input tokens. See OpenAI's [GPT-6.3 Astra reference](https://developers.openai.com/api/docs/models/gpt-6.3-astra), [GPT-6.2 Astra reference](https://developers.openai.com/api/docs/models/gpt-6.2-astra) and [pricing](https://developers.openai.com/api/docs/pricing).

`gpt-6-astra` automatically uses LiteLLM's Responses API bridge. OpenAI requires the Responses API when Astra combines reasoning with function tools; callers keep using the same `ask_ai` messages, tools, and rich-response interface. The router also uses its official rates instead of LiteLLM's stale launch-day cost entry: $10 input, $50 output, $1 cache reads and $12.50 cache writes per million tokens, with the same surcharge above 272,000 input tokens.

`gpt-6-sol` and `gpt-6-luna` use the same Responses API bridge, because OpenAI allows function calling on Chat Completions only at `reasoning_effort="none"`. Both accept `none`, `low`, `medium`, `high`, `xhigh`, and `max`; OpenAI defaults to `medium`. Router pricing is authoritative: Sol costs $2 input and $10 output per million tokens, Luna $0.10 and $0.50. Cache writes cost 1.25x input, and requests above 272,000 input tokens cost 2x input and cache rates and 1.5x output.

Every OpenAI request that reaches the Responses API, including gpt-5.4+ calls with tools plus a reasoning effort and current LiteLLM's reasoning-summary route, sends `store: false` to disable stored response state; pass `store=True` to opt back in.

`gpt-5.6-sol`, `gpt-5.6-terra`, and `gpt-5.6-luna` accept `reasoning_effort="xhigh"` on the plain chat path. LiteLLM releases before 1.83 reject that value for these models even though OpenAI accepts it, so the router sends `xhigh` through `extra_body`, which LiteLLM forwards to the request body untouched. Other effort levels travel as a normal parameter.

`gpt-6.1-terra` is the mid-tier GPT-6.1 model, released October 26, 2026. It uses the same Responses API bridge, context, output limit and long-context surcharge as `gpt-6.1-sol`, and additionally accepts `none`. Input costs $1 per million tokens, output $5, cache reads $0.05 and cache writes $1.25. See OpenAI's [model reference](https://developers.openai.com/api/docs/models/gpt-6.1-terra).

`gpt-6.1-sol` uses the Responses API bridge for tool support. It accepts `low`, `medium`, `high`, `xhigh`, and `max`, with `medium` as the provider default. It has a 1,050,000 token context and a 128,000 token output limit. Input costs $2 per million tokens, output $10, and cache reads $0.10. Cache writes cost $2.50. The cost estimate applies 2x input and cache rates and 1.5x output rates above 272,000 input tokens. See OpenAI's [model reference](https://developers.openai.com/api/docs/models/gpt-6.1-sol) and [pricing](https://developers.openai.com/api/docs/pricing).

`gpt-6.2-sol`, released November 17, 2026, has the same bridge, efforts, limits and prices as `gpt-6.1-sol`. See OpenAI's [model reference](https://developers.openai.com/api/docs/models/gpt-6.2-sol).

`grok-4.7` has a 500,000 token context and accepts `low`, `medium`, `high` and `xhigh`, with `high` as the default. Input costs $2 per million tokens, cache reads $0.50 and output $6, and all of it doubles once the prompt reaches 200,000 tokens. xAI publishes no output limit for the model. See xAI's [model reference](https://docs.x.ai/docs/models/grok-4.7).

`claude-opus-5-6` and `claude-sonnet-5-6` (both released December 21, 2026) use Anthropic directly, with a 1M token context and a 128,000 token output limit, batch included. Set `reasoning_effort` to `low`, `medium`, `high`, `xhigh`, or `max`; Anthropic defaults to `medium` on both. Opus 5.6 costs $4 per million input tokens, $20 output and $0.20 for cache reads, the same as Opus 5.5. Sonnet 5.6 costs $2, $10 and $0.10, the same as Sonnet 5.5. Both always think adaptively: thinking type `enabled`, `disabled` or `between_tools` returns a 400, so Sonnet 5.6 cannot turn thinking off the way Sonnet 5.5 can. Both reject `budget_tokens`, sampling parameters, forced tool choices and a prefilled assistant turn; the router drops the sampling parameters and converts forced tool choices to `auto`. See Anthropic's [Opus 5.6 overview](https://platform.claude.com/docs/en/models/opus-5-6/overview) and [Sonnet 5.6 overview](https://platform.claude.com/docs/en/models/sonnet-5-6/overview).

`claude-opus-5-5` uses Anthropic directly, with a 1M token context and a 128,000 token output limit. Set `reasoning_effort` to `low`, `medium`, `high`, `xhigh`, or `max`. Anthropic defaults to `medium` when omitted. Input costs $4 per million tokens, output $20, and cache reads $0.20.

Opus 5.5 always uses adaptive thinking. Do not send `budget_tokens` or a `thinking` dictionary with type `enabled`, type `disabled`, or a token budget. Raw thinking dictionaries pass through, and Anthropic rejects these settings. The router drops `temperature`, `top_p`, and `top_k` and converts forced tool choices to `auto`, so tool execution is never guaranteed. See Anthropic's [Opus 5.5 overview](https://platform.claude.com/docs/en/models/opus-5-5/overview) and [effort reference](https://platform.claude.com/docs/en/build-with-claude/effort).

`claude-sonnet-5-5` (released September 28, 2026) uses Anthropic directly, with a 1M token context and a 128,000 token output limit. Set `reasoning_effort` to `low`, `medium`, `high`, `xhigh`, or `max`; Anthropic defaults to `high` when omitted. Input costs $2 per million tokens, output $10, and cache reads $0.10. Like Opus 5.5, it rejects `budget_tokens`, thinking type `enabled` or `disabled`, sampling parameters, and forced tool choices; the router drops the sampling parameters and converts forced tool choices to `auto`. See Anthropic's [Sonnet 5.5 overview](https://platform.claude.com/docs/en/models/sonnet-5-5/overview).

`gemini-helium` (released December 18, 2026) is Google's successor to `gemini-4-hydrogen`, listed with the Gemini 4 models and pitched for high-volume workloads and parallel subagents. Google's model id has no "4" in it; the router also accepts `gemini-4-helium`, which Google's API answers with the same model. It uses the Gemini SDK directly, with a 1M token context shared by input, thinking and output, and a 65,536 token output limit. Set `reasoning_effort` to `minimal`, `low`, `medium`, `high`, or `xhigh`; Google defaults to `high`. `minimal` is near-off: most calls report no thinking tokens, and a few report several dozen. Input costs $1.50 per million tokens, output $7.50 (thinking tokens included), and cached input $0.075, flat across the whole context with no launch discount, the same as Hydrogen. It has a free tier. See Google's [Gemini Helium model page](https://ai.google.dev/gemini-api/docs/models/gemini-helium).

`gemini-4-neon` (released November 18, 2026) sits between `gemini-4-hydrogen` and `gemini-4-carbon`, and Google pitches it for high-frequency complex tasks. It uses the Gemini SDK directly, with a 1M token context shared by input, thinking and output, and a 65,536 token output limit. Set `reasoning_effort` to `low`, `medium`, `high`, or `xhigh`; Google defaults to `high` and thinking cannot be turned off, so `minimal` is rejected. Input costs $3 per million tokens, output $15 (thinking tokens included), and cached input $0.15, flat across the whole context with no introductory price. It is paid tier only. Google ignores `temperature`, `top_p`, and `top_k` for this model, so the router passes them through with no effect. See Google's [Gemini 4 Neon model page](https://ai.google.dev/gemini-api/docs/models/gemini-4-neon).

`gemini-4-hydrogen` (released November 12, 2026) is the fast Gemini 4 model and Google's upgrade path from `gemini-3.8-flash`. It uses the Gemini SDK directly, with a 1M token context shared by input, thinking and output, and a 65,536 token output limit. Set `reasoning_effort` to `low`, `medium`, `high`, or `xhigh`; Google defaults to `high` and thinking cannot be turned off, so `minimal` is rejected. Input costs $1.50 per million tokens, output $7.50 (thinking tokens included), and cached input $0.075, flat across the whole context with no launch discount. Unlike Carbon it also has a free tier. See Google's [Gemini 4 Hydrogen model page](https://ai.google.dev/gemini-api/docs/models/gemini-4-hydrogen).

`gemini-4-carbon` (announced October 28, 2026, stable and publicly callable on the paid tier) is Google's strongest reasoning model, aimed at software engineering, and uses the Gemini SDK directly. It has a 1M token context shared by input, thinking and output, a 65,536 token output limit, and `reasoning_effort` of `low`, `medium`, or `high` (default `medium`, `minimal` rejected). It is paid tier only, and Google ignores `temperature`, `top_p`, and `top_k` for it. It costs $4/$20/$0.20 per million input/output/cached tokens since December 1, 2026, double its launch prices. See Google's [Gemini 4 Carbon model page](https://ai.google.dev/gemini-api/docs/models/gemini-4-carbon).

`claude-haiku-5-5` (released October 7, 2026) uses Anthropic directly, with a 1M token context and a 128,000 token output limit. Set `reasoning_effort` to `low`, `medium`, `high`, `xhigh`, or `max`; Anthropic defaults to `medium` when omitted. Input costs $0.10 per million tokens and output $0.50 for prompts up to 100,000 tokens; above that Anthropic charges $0.50 and $2.50. It rejects `budget_tokens`, non-default sampling parameters and assistant prefill, and the router drops `temperature`, `top_p`, and `top_k`. Unlike Sonnet 5.5 it accepts forced tool choices. See Anthropic's [Haiku 5.5 overview](https://platform.claude.com/docs/en/models/haiku-5-5/overview).

### Anthropic Betas

Pass beta feature flags to Claude models:

```python
response = ask_ai(
    "claude-sonnet-4-6", "Write a long essay",
    betas=["context-management-2025-06-27"]
)
```

### Input longer than the model takes

The provider refuses the request, and the error is a `RouterError` with `details["context_overflow"]` set to True. Sending it again fails the same way, so shorten the conversation first. A `max_tokens` that is too large is a different refusal and does not set it.

### Claude thinking after a changed history

Newer Claude models refuse a replayed `reasoning_state` when anything in front of it changed since: the system prompt, a tool, an earlier message. The error is a `RouterError` with `details["thinking_prefix_mismatch"]` set to True. Keep the history append-only if you can. If you cannot, send the request again with `drop_mismatched_thinking=True`, and keep sending it for that conversation. Claude then works without the thinking that no longer fits. The setting never switches thinking on: with thinking off or on a manual budget it changes nothing. Do not set it on every call, because it hides a change your code makes. See Anthropic's [guide](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation).

### Tools changed in the middle of a conversation

A change in `tools=` makes the provider read the whole conversation at full price again, because the tools stand at its very start. A `tool_changes` message changes them from its own place on, and everything in front of it is still read from the cache:

```python
messages = [
    {"role": "user", "content": "How long is the timeline?"},
    {"role": "tool_changes", "add": [full_text_of_trim], "remove": ["open_manuals"]},
    {"role": "assistant", "content": "71 minutes."},
    {"role": "user", "content": "Trim the last clip."},
]
ask_ai("claude-opus-5-5", messages, tools=tools, enable_caching=True)
```

`add` takes the same entries as `tools=`. An entry with the name of an earlier tool replaces it. `remove` takes names. Keep `tools=` and the place of the message the same in every later request.

- **Models.** Those with `AIModel.supports_late_tools`. Any other model raises `RouterError("INVALID_INPUT")` before anything is sent, and so does `direct_sdk=False` on Claude.
- **Place.** Behind a user or tool message, and in front of an assistant message or at the end. These are Anthropic's rules. The router applies them to OpenAI too, so a conversation can change its model.
- **OpenAI cannot withdraw a tool.** One named in `remove` can still be called there, so your code has to answer that call.
- **Cache marker on Claude.** Put a `cache_control` marker on the message in front of the change. Anthropic looks back 20 blocks from a marker, and every added or withdrawn tool is one block.
- **Thinking on Claude.** A `reasoning_state` made before the change came in does not fit any more, see above. Leave it out of the assistant message right behind the change, or send `drop_mismatched_thinking=True`.
