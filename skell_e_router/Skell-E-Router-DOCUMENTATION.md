# skell-e-router — Technical Reference

Full technical documentation for the `skell_e_router` package. For installation and quick start, see the [root README](../README.md).

## API Keys

By default the router reads API keys from environment variables:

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

Only the key for the provider you're actually calling is required — you don't need them all set.

### Passing Keys via `config`

Instead of (or in addition to) environment variables, you can pass keys directly with a `config` dictionary. This keeps the router generic so each consumer (Obsidian plugins, CLI scripts, web apps, etc.) can source its own keys however it wants.

```python
from skell_e_router import ask_ai

response = ask_ai(
    "gpt-5.6-sol",
    "Explain quantum computing",
    config={"openai_api_key": "sk-..."},
)
```

```python
from skell_e_router import ask_deep_research

result = ask_deep_research(
    "Research EV battery trends",
    config={"gemini_api_key": "AIza..."},
)
```

A key in `config` is used directly. A key that `config` lacks, or any key when `config` is `None`, comes from the lookup below.

### Lookup order

For each key the router tries, in order:

1. The `config` dictionary passed to the call.
2. The environment variable.
3. 1Password, by running `op read "op://<vault>/<NAME>/credential"` against the one vault the service account can read. This requires `OP_SERVICE_ACCOUNT_TOKEN` and an installed copy of `op` on `PATH`. On Windows, use WinGet. The router skips project folders even if they come first on `PATH`. See `_op_install_dirs` in `utils.py` for the supported installation folders.

The router names no vault. It runs `op vault list` and uses the vault when the service account can read exactly one. A service account that can read several vaults gets no 1Password lookup until `SKELL_E_ROUTER_OP_VAULT` holds the name or id of the vault to use. A value that cannot be a vault name, such as one with a `/` in it, turns the 1Password step off.

The first read takes about 2.5 seconds, one to find the vault and 1.5 for the key. Later keys take about 1.5 seconds each. The router caches the vault and each key for the life of the process under the same service account token and `SKELL_E_ROUTER_OP_VAULT` value. It retries a failed read or a failed vault search after 60 seconds. Restart a running process to pick up a changed vault item.

The router always passes the key it found to the provider, so LiteLLM and the provider SDKs never do their own environment lookup.

`resolve_secret("NAME", config=None)` runs the same lookup for any variable name and returns `None` when nothing has it.

Call `clear_vault_cache()` on sign-out to forget vault results and discard outstanding reads. `vault_retry_at(name)` returns the retry deadline on the Python `time.monotonic()` clock for a cached item or vault search failure, or `None` without a cached failure. Neither function starts a lookup.

**Config key names** are the lowercase form of the environment variable:

| Config Key | Environment Variable |
|---|---|
| `openai_api_key` | `OPENAI_API_KEY` |
| `gemini_api_key` | `GEMINI_API_KEY` |
| `anthropic_api_key` | `ANTHROPIC_API_KEY` |
| `groq_api_key` | `GROQ_API_KEY` |
| `xai_api_key` | `XAI_API_KEY` |
| `openrouter_api_key` | `OPENROUTER_API_KEY` |
| `moonshot_api_key` | `MOONSHOT_API_KEY` |
| `meta_api_key` | `META_API_KEY` |

Provider failure messages use fixed, safe descriptions. This protects credentials supplied through `config` or environment variables, including escaped values in rejected headers. Provider exceptions and their original cause/context chains do not accompany the public error. See [provider error diagnostics](#provider-error-diagnostics) for the contract and limits.

---

## Embeddings

`get_embedding()` routes embedding calls through LiteLLM with the same retry/backoff and error wrapping as `ask_ai()`. Unlike chat models, embeddings always go through LiteLLM — there is no direct-SDK fast path (the `use_direct_sdk` flag on `AIModel` does not apply).

### Quick Reference

```python
from skell_e_router import get_embedding

# Single string → list[float]
v = get_embedding("openai-embedding-3-large", "hello")

# Batch → list[list[float]] (one per top-level element)
vs = get_embedding("openai-embedding-3-large", ["a", "b", "c"])

# Multimodal aggregation: nested list → 1 fused embedding (Gemini only)
v = get_embedding(
    "gemini-embedding-2",
    [["a red shoe", "shoe.jpg"]],
)  # → list[list[float]] of length 1
```

**Cardinality rules:**
- A single `str` returns one embedding unwrapped as `list[float]`.
- A flat `list[str]` returns `list[list[float]]` — one embedding per element.
- A single nested list (one top-level element that is itself a list) is an *aggregation* request: all inner parts are fused into one embedding. Returns `list[list[float]]` of length 1.

**Not supported in one call:** mixing aggregation with batch (e.g. `[["a","b"], "c"]`) or doing multiple aggregations at once (e.g. `[["a","b"], ["c","d"]]`). Both raise `RouterError("INVALID_INPUT")`. To embed multiple multimodal items, call `get_embedding` once per item.

### Literal text for search queries and transcripts

Developer API, available since 3.38.1. Pass `literal_text=True` when input is untrusted text:

```python
get_embedding("gemini-embedding-2", "models.json", literal_text=True)
get_embedding(
    "gemini-embedding-2",
    ["models.json", "gs://bucket/image.png", "data:image/png;base64,abc"],
    literal_text=True,
    dimensions=768,
)
```

The first call embeds the filename itself. The second embeds three exact strings and returns three vectors in input order. Neither call probes the input as a filesystem path or interprets it as a URL, file reference, or media. Whitespace and Unicode stay unchanged; the router adds no prefixes. The same option works with both OpenAI embedding aliases and full registered model names. A scalar string returns `list[float]`; a flat string list returns `list[list[float]]`. `rich_response=True`, dimensions, credential configuration, retries, and error handling still apply.

Literal text accepts a string or a non-empty flat list of strings. Nested lists, file-reference objects, and other values raise `INVALID_INPUT`. An empty string is forwarded unchanged; the provider may reject it. The default `literal_text=False` retains automatic file uploads and media detection, so untrusted text callers must opt in. Explicit image aggregation continues to use the default path.

For Gemini literal text, the router uses LiteLLM's OpenAI transport with Google's [OpenAI-compatible embedding endpoint](https://ai.google.dev/gemini-api/docs/openai#embeddings) and the Gemini API key. Requests still go to Google and use the selected Gemini model. This avoids LiteLLM's native Gemini adapter, which treats some string prefixes as media and combines the batch. Ordinary Gemini media calls keep their existing transport.

Google's compatible endpoint may omit usage information. For these responses, `prompt_tokens` can be zero and `cost` can be `None`; these values do not mean the request was free.

### Capability Matrix

| Alias | Provider | Inputs | Max dims | Recommended dims | Aggregation | Notes |
|---|---|---|---|---|---|---|
| `openai-embedding-3-large` | OpenAI | text | 3072 | 256 / 1024 / 3072 | no | ≤2048 inputs/req, ≤300k tokens/req |
| `openai-embedding-3-small` | OpenAI | text | 1536 | 512 / 1536 | no | ≤2048 inputs/req, ≤300k tokens/req |
| `gemini-embedding-2` | Gemini | text, image, audio, video, pdf | 3072 | 768 / 1536 / 3072 | yes | per-input limits: 6 images, 120s video, 180s audio, 6 PDF pages; auto-normalizes truncated dims |

### Accepted Part Values

A "part" is each string in a flat input *or* each string/`GeminiFileRef` inside a nested list:

| Pattern | Inferred modality | Handling |
|---|---|---|
| `data:image/...` | image | passed through as data URI |
| `data:audio/...` | audio | passed through |
| `data:video/...` | video | passed through |
| `data:application/pdf` | pdf | passed through |
| `https://…` / `http://…` | from URL extension | passed through |
| `gs://…` | from extension | passed through (Vertex GCS reference) |
| Local file path that exists on disk | from `mimetypes.guess_type` | base64-encoded to data URI |
| `GeminiFileRef` instance | from `mime_type` | converted to file reference dict |
| Anything else | text | sent as text |

A path-like string that doesn't exist on disk is treated as plain text — it is **not** an error. To embed a file, the file must exist or you must pass it as a `data:` URI / URL / `GeminiFileRef`.

### Multimodal Aggregation

Aggregation fuses multiple parts (text + image, multiple texts, etc.) into a single vector. Wrap the parts in a nested list:

```python
# 1 aggregated embedding from a caption + image
get_embedding(
    "gemini-embedding-2",
    [["caption text", "image.jpg"]],
)
```

Aggregation requires `gemini-embedding-2`. Trying to nest with an OpenAI model raises `RouterError("INVALID_INPUT", "...does not support aggregation")`.

**One aggregation per call.** You cannot mix aggregation with a batch (e.g. `[["a","b"], "c"]`) or do multiple aggregations at once (e.g. `[["a","b"], ["c","d"]]`) — both raise `RouterError("INVALID_INPUT")`. The constraint comes from how the underlying API splits its endpoints: text batch and multimodal aggregation are separate calls. To embed multiple multimodal items, loop and call `get_embedding` once per item.

### `dimensions` Parameter

Optionally truncate the output vector. Must be `1 ≤ dimensions ≤ max_dimensions`. The provider auto-normalizes truncated vectors (Gemini Embedding 2 does this automatically; OpenAI text-embedding-3 returns Matryoshka-truncated vectors).

```python
v = get_embedding("openai-embedding-3-small", "hello", dimensions=512)
assert len(v) == 512
```

### Rich Response

```python
resp = get_embedding("openai-embedding-3-large", ["a", "b"], rich_response=True)
print(resp.model, resp.dimensions, resp.prompt_tokens, resp.cost)
print(resp.embeddings)  # always list[list[float]]
```

### Timeout and retries

```python
v = get_embedding("gemini-embedding-2", "red shoe", literal_text=True, timeout=10, max_attempts=1)
```

`timeout` sets the HTTP timeout in seconds for each attempt. Use a finite positive number. The default, `None`, keeps LiteLLM's limit of 600 seconds for OpenAI and Gemini literal text or 300 seconds for native Gemini.

Set `max_attempts` to a positive integer to cap HTTP attempts for retryable failures, including the first request. Use `1` to turn retries off. The default, `None`, allows three router attempts plus any retries the SDK makes within each attempt. Between attempts the router honors the provider's Retry-After up to 120 seconds, so the whole call can take longer than `timeout`. Invalid values for either option raise `INVALID_PARAM` before any request.

### Errors

All errors are `RouterError` with one of these codes:

| Code | Triggered by |
|---|---|
| `INVALID_MODEL` | unknown alias passed to `get_embedding(model=...)` |
| `MISSING_ENV` | required API key not in env or `config` |
| `INVALID_INPUT` | wrong input type, modality unsupported by model, aggregation on non-aggregating model, or mixing aggregation with batch / multiple aggregations in one call |
| `INVALID_PARAM` | `dimensions` out of range or wrong type |
| `PROVIDER_ERROR` | LiteLLM/provider failure after retries; fixed safe message and category, with no original provider exception attached |

### Provider error diagnostics

Version 3.26.3 replaces provider error text with controlled messages across embeddings, chat, file uploads and deep research. Existing `RouterError` and `DeepResearchError` codes remain. Local validation still reports errors such as `MISSING_ENV` and `INVALID_PARAM` before a provider request.

For caught SDK failures, `error.details["category"]` is one of `authentication`, `permission`, `rate_limit`, `timeout`, `connection`, `invalid_request`, `unavailable`, `dependency`, `malformed_response`, `tls` (only from `classify()`), or `provider_error`. `malformed_response` means Gemini ended an answer with finish reason `MALFORMED_RESPONSE` or `MALFORMED_FUNCTION_CALL` and the router's resends did not fix it: non-streaming calls try 3 times, and a stream restarts only while no text or tool call has reached the caller. Its details add `finish_reason`, `attempts` and `partial_output` (`True` when a stream had already delivered output, so the text received is incomplete). When a direct Gemini call that does not stream fails, whatever the category, after one or more malformed answers, `error.details["discarded_attempts"]` lists them and `error.details["cost"]` is what they cost in USD (`None` when none could be priced). Google bills them, so add that to your ledger. A stream reports no such cost. When available, `error.details["status_code"]` contains an integer HTTP status. `error.details["context_overflow"]` is `True` when the provider refused the request because the input is longer than the model takes (a 400, or a 413 for the size of the whole request). Sending it again fails the same way, so shorten the conversation first. Existing provider, model and operation details remain. Terminal research failures retain their research-specific codes; retries still examine the original failure internally.

Public provider errors omit original messages, bodies, headers, exception notes, cause and context. Standard Python traceback formatting and `logging.exception` therefore use the controlled error. Router failure logs use the same safe descriptions. Direct Gemini stream iteration and Anthropic stream entry, iteration, methods and exit also use this boundary. Returned stream objects are wrappers, so callers should use their documented iterator or context-manager behavior rather than depend on SDK object identity.

This protects provider failure diagnostics. It does not redact prompts or successful model output, raw response objects explicitly requested by the caller, traceback frame locals captured by a debugger, or third-party SDK diagnostics that a caller independently enables. Keep credentials in credential settings rather than prompt content or request overrides. Provider error text is intentionally unavailable even when it appears harmless, because encoded and partial credentials cannot be reliably recognized by string replacement.

---

## Output token limits

For the registered first-party OpenAI reasoning models, pass `max_tokens=N` or `max_completion_tokens=N` to `ask_ai()`. This includes every registered GPT-5.x and GPT-6.x model. The router accepts either name and forwards one `max_completion_tokens` value through LiteLLM. Astra's Responses API bridge serializes that value as `max_output_tokens`.

```python
response = ask_ai(
    "gpt-5.6-luna",
    "Summarize this conversation.",
    max_tokens=600,
    rich_response=True,
)
```

- A supplied limit must be a positive integer. Booleans, floats, strings, zero and negative values raise `RouterError` with code `INVALID_PARAM` before a provider request.
- `None` means no limit was supplied. If both aliases have a value, their values must match. Different values raise `INVALID_PARAM`.
- Set limits through these top-level keywords. Combining a top-level cap with `max_tokens`, `max_completion_tokens` or `max_output_tokens` in `extra_body` raises `INVALID_PARAM`, because those body fields can override the cap during serialization.
- Use the same two keywords for Astra. `max_output_tokens` is the generated Responses request field, not an `ask_ai()` keyword supported by this contract.
- This limit covers generated answer and reasoning tokens together. A response can use its budget on reasoning and return empty text, or stop before completing its answer. Inspect `AIResponse.finish_reason` and content before accepting it. The limit does not cap input tokens, total dollars or separate retry attempts. See the [OpenAI parameter reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

The router adds `max_completion_tokens` to LiteLLM's `allowed_openai_params` so a stale LiteLLM model registry cannot silently remove it. Other providers keep their existing output-limit parameter handling.

## Rich Response Object

### GPT-6 Astra endpoint routing

`gpt-6-astra` automatically uses LiteLLM's Responses API bridge. OpenAI requires the Responses API for Astra tool calling. The bridge converts the router's existing chat-shaped messages and function tools to Responses input items, then converts the result back to the normal `AIResponse` contract. Callers do not need endpoint-specific code. Router-level pricing is authoritative for Astra because LiteLLM's launch-day cost entry is stale; `AIResponse.cost` uses the official $10 input, $1 cache-read, $12.50 cache-write and $50 output rates per million tokens, and the 272,000-token long-context surcharge described below.

`gpt-6.3-astra` (released December 11, 2026) and `gpt-6.2-astra` (released November 17, 2026) use the same Responses API bridge as `gpt-6-astra`. Accepted efforts are `low`, `medium`, `high`, `xhigh`, and `max`; `none` is invalid. The router drops sampling parameters. Context is 1,050,000 tokens and maximum output is 128,000 tokens. Authoritative rates for both are $8 input, $0.40 cache reads, and $40 output per million tokens, with the same 272,000-token long-context surcharge as GPT-6.1 Sol. Cache writes cost $10 per million. The router does not send OpenAI's beta persistent reasoning setting (`reasoning.experimental.persistent`). See the [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) and [GPT-6.2 Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra) model references.

`gpt-6-sol` and `gpt-6-luna` use the same bridge, because OpenAI allows function calling on Chat Completions only at `reasoning_effort="none"`. Both accept `none` through `max`. Their router pricing is authoritative too: Sol $2/$10 and Luna $0.10/$0.50 per million input/output tokens, with the same 272,000-token long-context surcharge as GPT-6.1 Sol. Cache writes cost $2.50 and $0.125 per million.

`gpt-6.1-sol` also uses the Responses API bridge. Tools require this endpoint; Chat Completions supports text-only requests. Accepted efforts are `low`, `medium`, `high`, `xhigh`, and `max`; omitting effort selects OpenAI's `medium` default. `none` and `minimal` are invalid. The router drops sampling parameters. Context is 1,050,000 tokens and maximum output is 128,000 tokens.

Every OpenAI request that reaches `/v1/responses`, through these aliases, LiteLLM's gpt-5.4+ tools-plus-reasoning-effort bridge, or its reasoning-summary route, carries `store: false` to disable stored response state. The router sends it via `extra_body` because older LiteLLM drops a top-level `store`. Pass `store=True`, top-level or in `extra_body`, to keep server-side storage.

`gpt-6.2-sol`, released November 17, 2026, has the same bridge, efforts, limits and prices as `gpt-6.1-sol`. See OpenAI's [model reference](https://developers.openai.com/api/docs/models/gpt-6.2-sol).

`gpt-6.1-terra` (released October 26, 2026) shares that bridge and the same context and output limits. It accepts `none`, `low`, `medium`, `high`, `xhigh`, and `max`, with `medium` as the default. Authoritative rates are $1 input, $0.05 cache reads, and $5 output per million tokens, with the same 272,000-token long-context surcharge as Sol. Cache writes cost $1.25 per million. See the [model reference](https://developers.openai.com/api/docs/models/gpt-6.1-terra).

GPT-6.1 Sol's authoritative rates are $2 input, $0.10 cache reads, and $10 output per million tokens. Above 272,000 input tokens, the router applies 2x input and cache rates and 1.5x output rates to the whole request. Optional registry pricing keys `long_context_threshold`, `long_context_input_multiplier`, and `long_context_output_multiplier` control this calculation. From GPT-5.6 on, OpenAI bills tokens it saves to its cache at 1.25x the input rate. The registry key `cache_write` holds that rate, and `AIResponse.cost` applies it to `cache_write_tokens`. A write with OpenAI's 12-hour lifetime costs 2.5x input and is counted at the same 1.25x; the router never asks for that lifetime itself. For GPT-6.1 Sol it is $2.50 per million. See the [model reference](https://developers.openai.com/api/docs/models/gpt-6.1-sol) and [pricing](https://developers.openai.com/api/docs/pricing).

By default, `ask_ai()` returns just the response content string for backwards compatibility. To get full response metadata, use `rich_response=True`:

### Basic Usage (Backwards Compatible)
```python
content = ask_ai("gemini-3-pro-preview", "Hello")
print(content)  # Just the string
```

### Rich Response
```python
response = ask_ai("gemini-3-pro-preview", "Hello", rich_response=True)

# Access content
print(response.content)

# Token usage
print(f"Tokens: {response.prompt_tokens} + {response.completion_tokens} = {response.total_tokens}")
print(f"Reasoning tokens: {response.reasoning_tokens}")

# Cost and timing
print(f"Cost: ${response.cost:.6f}")
print(f"Duration: {response.duration_seconds:.2f}s")

# Model info
print(f"Model: {response.model}")
print(f"Finish reason: {response.finish_reason}")

# Grounding metadata (Gemini with web_search_options)
if response.grounding_metadata:
    print(f"Sources: {len(response.grounding_metadata[0].get('groundingChunks', []))}")

# Can still use as string
print(response)  # Prints content via __str__
```

### AIResponse Fields

| Field | Type | Description |
|-------|------|-------------|
| `content` | str | The response text |
| `model` | str | Model name used |
| `finish_reason` | str | Why generation stopped (provider value, e.g. `"stop"`/`"length"` on LiteLLM, `"STOP"`/`"MAX_TOKENS"` on direct Gemini) |
| `prompt_tokens` | int | Input token count |
| `completion_tokens` | int | Output token count |
| `total_tokens` | int | Total tokens used |
| `reasoning_tokens` | int | Thinking/reasoning tokens |
| `cache_read_tokens` | int | Prompt tokens served from the provider's cache (part of `prompt_tokens`); None when not reported |
| `cache_write_tokens` | int | Prompt tokens written to the cache (Anthropic, and OpenAI from GPT-5.6 on; part of `prompt_tokens`); None when not reported |
| `reasoning_state` | list[dict] | Provider-opaque reasoning to send back on the next turn (Claude thinking blocks, OpenAI encrypted reasoning items); None on plain chat/completions. See Reasoning state below |
| `cost` | float | Estimated cost in USD. On direct Gemini it includes attempts the router discarded and resent for a malformed finish reason; those are listed in `provider_specific_fields["discarded_attempts"]`, and the token counts describe the returned answer only |
| `duration_seconds` | float | Request duration |
| `grounding_metadata` | dict | Web search citations (Gemini) |
| `safety_ratings` | list | Content safety scores (Gemini) |
| `images` | list[dict] | Generated images (see Image Output below) |
| `tool_calls` | list | Function calls made |
| `raw_response` | Any | Full LiteLLM response |

### Reasoning state

Claude signs its thinking blocks and OpenAI's Responses API returns encrypted reasoning items; each expects that state back on the next request of a tool loop, or the model redoes its reasoning (or, on adaptive Claude models, re-thinks after every tool result). Since v3.45.0, `AIResponse.reasoning_state` holds those entries in provider order, each tagged with its provider:

```python
[{"provider": "anthropic", "kind": "thinking", "text": "...", "signature": "..."},
 {"provider": "anthropic", "kind": "redacted_thinking", "data": "..."},
 {"provider": "openai", "kind": "reasoning", "id": "rs_...", "encrypted_content": "...", "summary": [...]}]
```

To replay, put the list on the assistant message dict as `"reasoning_state"` next to its `content` and `tool_calls`. The router replays only the entries that belong to the provider being called and drops the rest, so a transcript that switches providers mid-run stays valid: the Anthropic path emits the blocks first in the assistant content (Anthropic requires thinking before text and `tool_use`), the OpenAI Responses path places the reasoning item right before the turn's `function_call` items, and plain chat/completions and Gemini send nothing. Replay the entries exactly as received; Anthropic rejects a modified or reordered block. Every OpenAI request on `/v1/responses` asks for `include: ["reasoning.encrypted_content"]` so the blob is present under `store: false`. Gemini's equivalent, the per-call `thought_signature`, stays on each `tool_calls[i]` and round-trips the same way. Keeping the state in a transcript adds a few KB per step. Since v3.45.1, OpenAI Responses routes call `litellm.responses` and capture all raw reasoning items before normalizing the answer, including collected streams. This avoids the chat bridge dropping earlier items when several reasoning items precede assistant text.

Since v3.44.1, cache-write counts also reach this field through LiteLLM. The router combines text and tool calls across Responses API output items, but keeps only the first alternative for ordinary multi-candidate completions. Gemini prompt-level blocks without candidates return `finish_reason="content_filter"`.

---

## Classification with Jev

Direct TypeSafe support, with offline contract tests and authenticated verification. Jev produces typed decisions and has a separate registry from chat, image and embedding models. Calling `ask_ai()` with a registered Jev alias raises `RouterError("INVALID_MODEL")` before a provider call. The measured comparison and its limitations are documented in [docs/jev-classification.md](../docs/jev-classification.md).

```python
from skell_e_router import classify, resolve_classification_alias

result = classify(
    "jev",
    "The customer requests a refund for a duplicate charge.",
    {
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this message?",
            "criteria": {"billing": "Payments and refunds", "technical": "Bugs and outages"},
        },
        "refund_requested": {
            "type": "noul",
            "instructions": "Does the customer request a refund?",
        },
        "urgency": {
            "type": "score",
            "instructions": "Rate the urgency.",
            "criteria": ["Routine", "Time-sensitive", "Immediate action needed"],
        },
    },
    timeout=30,
)
print(result.answers["team"]["choice"])
print(result.answers["refund_requested"]["noul"])
print(result.cost, result.duration_seconds)
```

`classify(model, state, questions, *, config=None, timeout=30, assets=None, max_attempts=3)` always returns `ClassificationResponse`. State is a string, JSON object or JSON array. Questions are a nonempty map of IDs to native TypeSafe question objects. IDs match the returned answer keys. Instructions and criteria descriptions may be text, objects or arrays. Choice criteria map 2 to 255 labels to descriptions or null. Score criteria contain 2 to 10 ordered descriptions. Noul asks a yes/no question and optionally describes the true and false cases. Box asks for the location of one thing in an image asset, takes instructions only and no criteria, and needs `assets` plus a model that supports it (Jev 1.14 does; Jev 1.13 rejects box questions with an invalid-request error). Unsupported chat arguments such as reasoning effort, temperature, tools and streaming are absent from this API. See [structured criteria](https://docs.typesafe.ai/primitives/advanced).

### Connections and retries

`classify()` keeps its connections to TypeSafe open and shares them between threads, so a caller can fan out from a thread pool without opening a connection per call. Up to 64 idle connections stay open for the life of the process. There is nothing to close, and a forked child builds its own. The CA certificate list is read once per process. The key travels with each request; the shared connections hold no credential and refuse cookies.

A request is sent again only when TypeSafe cannot have acted on it. TypeSafe has no idempotency key and bills an answered request, so `classify()` never repeats a request on a guess. It retries, up to `max_attempts`, when the connection never opened (refused, no route, a TLS handshake that was cut or timed out: `details["category"]` is `connection` or `timeout`, `details["retryable"] is True`) and when TypeSafe answered 429 without a quota code, 500, 502, 503, 504 or 529. Everything below is `details["retryable"] is False` and is sent once, whatever `max_attempts` says:

- **The request went out and no usable answer came back**: a read timeout, a connection dropped after the request was written, an answer still trickling in at the deadline. `details["request_sent"] is True`, category `timeout` or `connection`. The request may have been answered and billed. Your application decides whether to send it again.
- **A 200 that is not a usable answer** (not JSON, or answers that do not match the questions): category `malformed_response`. When the body reported token counts, `details["input_tokens"]` and `details["output_tokens"]` carry them so your ledger can count the call.
- **A secure connection that cannot be set up or verified**: an untrusted or expired certificate, a hostname that does not match, no shared protocol version or cipher. Category `tls`. It fails the same way on the next try and is not an outage.
- **A refusal**: 400, 401, 403 and a 429 with a quota code. The status is read before the body, so a refusal is reported as itself even when its body is slow.

`timeout` bounds each attempt overall. `requests` alone only limits the gap between two reads, so an answer sent a byte at a time would never time out. One daemon thread (`classify-deadline`) cuts the connection of an attempt still running at `timeout` seconds.

A kept connection is reused only within 30 seconds of its last request. An older one is reopened before use, because a connection that died while idle (the PC slept, the network changed) only shows it after the request is written, and that failure cannot be resent. The caller's key is sent as explicit request authentication, so a netrc entry for the host never replaces it. Through a SOCKS proxy the router cannot tell whether a request went out, so nothing is resent there. Measured on 2026-12-22 with one 280 px image per call: median answer time 0.07 seconds at 16 or 32 calls in flight, 0.11 at 64, 0.20 at 128, so more than 32 in flight adds waiting at the provider and no speed.

### Image assets

Pass a nonempty `assets` map to send PNG or JPEG images through TypeSafe's preview image API. Each key is an opaque placeholder, preferably a UUID. TypeSafe replaces its occurrences inside string values in state, instructions or criteria with the image. The router validates the base64 envelope and adds `TypeSafe-Danger-Zone-Images: true` only for requests with assets. TypeSafe validates the image bytes and whether the chosen model and account support images. Text requests retain their existing request shape.

```python
import base64
from pathlib import Path
from uuid import uuid4

frame_id = str(uuid4())
result = classify(
    "jev-latest",
    {"frame": frame_id},
    {"hand": {"type": "noul", "instructions": "Does `frame` show a hand?"}},
    assets={frame_id: {
        "type": "image",
        "format": "jpg",
        "data_base64": base64.b64encode(Path("frame.jpg").read_bytes()).decode("ascii"),
    }},
)
```

Only `type`, `format` and `data_base64` are accepted per asset. Formats are `png`, `jpg` and `jpeg`; multipart assets, URLs and data URI prefixes are not supported. Callers resize images before encoding. `assets=None` omits the field; an empty map or invalid base64 fails before any request.

Box questions arrived in version 3.43.0:

```python
result = classify(
    "jev-latest",
    {"frame": frame_id},
    {"tip": {"type": "box", "instructions": "The tip of the pencil in `frame`, where the graphite meets the paper."}},
    assets={frame_id: {"type": "image", "format": "jpg", "data_base64": encoded}},
)
print(result.answers["tip"]["box"])  # {"top": 0.64, "bottom": 0.68, "left": 0.55, "right": 0.58}
```

The image transport is available in version 3.42.0. On November 4, 2026, Jev 1.13 and 1.14 each accepted a real-frame image request and correctly detected a visible hand. This verifies account access and one simple answer, not image-classification accuracy. From version 3.57.2 image requests report `cost` like text requests. TypeSafe's [image page](https://docs.typesafe.ai/images) says each image counts as input tokens billed at the text input price, with no separate image charge, and that `usage.input_tokens` includes every image. A 512x512 PNG added 1,448 input tokens on Jev 1.14 on December 12, 2026, about $0.00006. Images and box questions are still a preview on TypeSafe's side. [Smoke evidence](../docs/jev-images/2026-11-04-smoke.json).

### Models and responses

`jev` and `jev-1.13.0` resolve to the pinned version `jev-1.13.0`. `jev-1.14.0` (router 3.53.0 and later) pins Jev 1.14, the first version that answers box questions. `jev-1.16.0` (router 3.70.0 and later) pins Jev 1.16, which TypeSafe keeps until at least 2028-12-16. TypeSafe bills 1.16 at half price through 2026-12-31 (UTC); `cost` uses the standard price, so it reads too high until then. Check tuned confidence thresholds on your own data before you move to a newer version. `jev-latest` sends that alias to the provider and can change behavior when TypeSafe updates it; on 2026-12-29 it pointed to `jev-1.14.0`. Any other id raises `INVALID_MODEL` before a request is sent, so each new Jev version needs a router release that adds it to `CLASSIFICATION_MODEL_CONFIG`. `resolve_classification_alias()` exposes the selected model metadata, including `question_types`, which lists `box` only for `jev-1.14.0`, `jev-1.16.0` and `jev-latest`. The router does not enforce that list. Jev's current documented limits are 64,000 tokens for state plus all questions, and 32,000 for state plus the longest question. The provider enforces these limits with its own tokenizer.

Set `TYPESAFE_API_KEY` or supply `config={"typesafe_api_key": key}`. Supplying a config dictionary makes it the credential source; an absent or empty key in that dictionary does not fall back to the environment or 1Password. No key, state or raw provider error body appears in controlled error messages. HTTP redirects are disabled. Timeout applies to each attempt, with up to `max_attempts` attempts for retryable failures and the shared Retry-After policy. `max_attempts` is a positive integer, defaults to 3, and includes the first request. Set it to 1 when your application owns retries, cancellation and request accounting. Concurrent calls have independent retry policies. Authentication and invalid requests are not retried. Classification transport errors include a boolean `details["retryable"]`. Retryable errors with a valid numeric Retry-After of at most 120 seconds also include `details["retry_after_seconds"]`, so an application that owns retries can respect the provider cooldown. Raw headers and response bodies remain private.

| Response field | Meaning |
| --- | --- |
| `answers` | Native answer map, including probabilities and confidence when applicable |
| `model` | Provider-reported model identifier |
| `input_tokens`, `output_tokens` | Reported counts, or None if absent |
| `cost` | Estimated USD from the model's per-million input and output rates (Jev: $0.042 input, $0 output). Image tokens are part of `input_tokens` and bill at the same rate. None when a billed token count is unreported |
| `duration_seconds` | Wall-clock duration including retries |

Choice answers contain `choice`, `probabilities` and `confidence`. Score answers contain a probability-weighted `score`, `legend`, `probabilities` and `confidence`. Noul answers contain a value named `noul` between zero and one. Box answers contain `box` with `top`, `bottom`, `left` and `right` as fractions of the image from 0 to 1 measured from the top-left corner (the router checks that left is less than right and top less than bottom), plus `confidence`, which may be null. Confidence is not a guarantee of correctness. Malformed responses raise a controlled provider error instead of returning an invented label. Reported usage covers the successful response; failed attempts may incur additional provider charges.

Sources: [TypeSafe API](https://docs.typesafe.ai/api), [models and pricing](https://docs.typesafe.ai/models), [Jev limitations](https://docs.typesafe.ai/model-jaggedness/jev-1.13). Research and comparison evidence lives in [docs/jev-classification.md](../docs/jev-classification.md).

## Image Input (Vision)

The `images` parameter on `ask_ai()` lets you send images alongside a text prompt. It works with any vision-capable model across all providers.

### Supported Image Sources

Each item in the `images` list is a string. The router detects the type automatically:

| Format | Example | Behavior |
|--------|---------|----------|
| **Local file path** | `"photo.jpg"` | Read from disk, detect MIME type, base64-encode |
| **URL** | `"https://example.com/img.png"` | Passed through to the provider as-is |
| **Base64 data URI** | `"data:image/png;base64,iVBOR..."` | Passed through to the provider as-is |

### Usage

```python
from skell_e_router import ask_ai

# Single image from a local file
response = ask_ai(
    "gemini-3-pro-preview",
    "Describe what you see in this image",
    images=["path/to/photo.jpg"],
)

# Multiple images (file + URL)
response = ask_ai(
    "gpt-6.1-sol",
    "Compare these two images",
    images=["local.png", "https://example.com/remote.jpg"],
)

# With rich response for full metadata
response = ask_ai(
    "claude-opus-4-5",
    "What does this diagram show?",
    images=["diagram.png"],
    rich_response=True,
)
print(f"Tokens: {response.prompt_tokens} + {response.completion_tokens}")
```

### How It Works

When `images` is provided with a string `user_input`, the router constructs a multimodal message in OpenAI's content-parts format:

```python
# What the router builds internally:
{
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe this image"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
    ]
}
```

LiteLLM translates this to the correct provider-specific format for Gemini, OpenAI, Anthropic, etc.

### Constraints

- The `images` parameter only works when `user_input` is a **string**. If you're passing conversation history as a `list[dict]`, embed image content parts directly in your messages.
- If the file path doesn't exist, a `RouterError` with code `INVALID_INPUT` is raised.
- An empty list (`images=[]`) or `images=None` has no effect — the message is constructed as plain text.

---

## Audio Input

The `audio` parameter on `ask_ai()` lets you send audio clips alongside a text prompt. Use cases include audio classification, audio-content QA, and transcription-with-context (audio + reference text in one call).

### Supported Audio Sources

Each item in the `audio` list is a string:

| Format | Example | Behavior |
|--------|---------|----------|
| **Local file path** | `"interview.mp3"` | Read from disk, detect MIME from extension, base64-encode |
| **Base64 data URI** | `"data:audio/wav;base64,UklGR..."` | Parsed for MIME and data, sent inline |
| **URL** (`http://`, `https://`) | — | **Rejected.** Use `upload_file()` + `files=[ref]` for URL-hosted audio. |

URLs are rejected because OpenAI's `input_audio` content-part spec requires inline base64. Hidden GET requests inside `_construct_messages` would surprise callers; for URL-hosted audio the explicit Files API path is the right tool.

### Supported Formats

| MIME | Format suffix | Common extension | OpenAI accepts? |
|------|---------------|------------------|-----------------|
| `audio/mpeg` (also `audio/mp3`) | `mp3` | `.mp3` | ✓ |
| `audio/wav` (also `audio/x-wav`) | `wav` | `.wav` | ✓ |
| `audio/ogg` | `ogg` | `.ogg` | ✓ |
| `audio/mp4` | `mp4` | `.m4a` / `.mp4` | ✓ |
| `audio/webm` | `webm` | `.webm` | ✓ |
| `audio/flac` | `flac` | `.flac` | ✗ Gemini only |

Gemini accepts all listed formats. `flac` to an OpenAI model raises `RouterError("INVALID_INPUT")` before a request is sent. Only `wav` has been sent to OpenAI in a real call (2026-12-15); the other formats follow OpenAI's audio guide.

Files with unrecognized extensions or unsupported MIME types raise `RouterError("INVALID_INPUT")`.

### Usage

```python
from skell_e_router import ask_ai

# Local file
response = ask_ai(
    "gemini-3-pro-preview",
    "Transcribe and summarize this clip.",
    audio=["interview.mp3"],
)

# Combined with images and a system message
response = ask_ai(
    "gemini-3-pro-preview",
    "Compare what's said in the clip with what's shown in the photo.",
    system_message="Be concise.",
    audio=["clip.mp3"],
    images=["scene.jpg"],
)

# Pre-encoded data URI
response = ask_ai(
    "gemini-3-pro-preview",
    "What instrument is playing?",
    audio=["data:audio/wav;base64,UklGRi..."],
)
```

### How It Works

The router builds an OpenAI-canonical `input_audio` content part:

```python
# What the router builds internally:
{
    "role": "user",
    "content": [
        {"type": "text", "text": "Transcribe and summarize this clip."},
        {"type": "input_audio", "input_audio": {"data": "<base64>", "format": "mp3"}},
    ]
}
```

- **Gemini direct SDK**: parses the part and builds a native `Part.from_bytes(data, mime_type)`.
- **OpenAI**: only models registered with `supports_audio_input=True` take audio, today `gpt-6.3-astra`. Any other OpenAI model raises `RouterError(code="UNSUPPORTED_MODALITY")` before a request is sent, with the capable models in `details["audio_models"]`. For a capable model the router rewrites the part to the Responses API shape, `{"type": "input_audio", "audio_url": "data:audio/wav;base64,<base64>"}`. A part already in that shape, or one with an uploaded `file_id`, goes through unchanged.
- **Other LiteLLM-routed providers**: the canonical shape is forwarded as-is. Audio-capable models accept it; text-only models reject it (surfaces as `PROVIDER_ERROR`).
- **Anthropic direct SDK**: raises `RouterError(code="UNSUPPORTED_MODALITY")` immediately — Claude does not support audio inputs.

### Provider Behavior

| Provider | Audio support | What happens |
|----------|---------------|--------------|
| Gemini (2.5+ / 3.x) | Yes — all formats | Forwarded via `Part.from_bytes` |
| OpenAI (`gpt-6.3-astra`) | Yes, all formats but flac | Sent to the Responses API as an `input_audio` part with a base64 data URL |
| OpenAI (every other model) | No | Router raises `UNSUPPORTED_MODALITY`, nothing is sent |
| Anthropic | No | Router raises `UNSUPPORTED_MODALITY` |
| xAI / Groq / DeepInfra | Provider-dependent | Provider rejects → `PROVIDER_ERROR` |

### Constraints

- The `audio` parameter only works when `user_input` is a **string**. For `list[dict]` input, embed `input_audio` content parts directly in your messages.
- If the file path doesn't exist, the file extension is unrecognized, or the MIME type isn't in the supported set, `RouterError("INVALID_INPUT")` is raised.
- An empty list (`audio=[]`) or `audio=None` has no effect.
- For files larger than ~20 MB, use `upload_file()` to upload via Gemini's Files API and pass the resulting `GeminiFileRef` through `files=[ref]`.
- May be combined freely with `images`, `video` and `files` in the same call.

### OpenAI cost and limits

OpenAI bills audio as input tokens, about 1,200 per minute. A six-second, 576 KB WAV was 159 input tokens and $0.0019 on `gpt-6.3-astra` (2026-12-15).

The router raises `RouterError("INVALID_INPUT")` before sending if any of these checks fail.

- **Input.** Put audio in `audio=` or a list of content parts. Each `input_audio` part needs exactly one source, either an `input_audio` object with format and base64 data, an `audio_url` with a supported base64 audio data URL, or a nonempty `file_id`. Audio calls cannot override `messages` or `input` through `extra_body`.
- **Size.** One inline clip is at most 50 MiB after base64 encoding, and one request carries at most 64 MiB of decoded audio. These are OpenAI's limits. OpenAI also caps a recording at 20 minutes, which the router does not measure.
- **Unknown content parts.** LiteLLM's chat-to-Responses conversion turns a part type it does not know into text by writing out the whole part. The router refuses such a part unless it carries its own `text` string, and puts the type in `details["part_type"]`.
- **Audio leaves as audio.** The converted clips and file IDs must match the original inputs in order. Otherwise the call fails with "Audio input would not reach OpenAI as audio. Nothing was sent."

Until 3.59.0 the conversion wrote the audio part into a text part, base64 included. The same six-second WAV went out as 517,268 input tokens and billed $8.28.

---

## Video Input

The `video` parameter on `ask_ai()` sends video to a Gemini model alongside a text prompt. Added in 3.54.0.

### Supported Video Sources

Each item in the `video` list is one of:

| Source | Example | What happens |
|--------|---------|--------------|
| **Local file path** | `"take-3.mp4"` | Read, base64-encoded and sent inline. The MIME type comes from the extension (`.mp4`, `.m4v`, `.mov`, `.mpeg`, `.mpg`, `.avi`, `.flv`, `.webm`, `.wmv`, `.3gp`, then Python's `mimetypes`) and must be `video/*`. |
| **Base64 data URI** | `"data:video/mp4;base64,AAAA..."` | Sent inline as-is. |
| **`GeminiFileRef`** | `upload_file(f, "video/mp4")` | Gemini reads the file from its Files API. Nothing is sent inline. |
| **URL** (`http://`, `https://`) | — | **Rejected.** Download it, call `upload_file()`, pass the ref. |

Inline sources are limited to 100 MB of raw video (`skell_e_router.utils.MAX_INLINE_VIDEO_BYTES`). A larger file raises `RouterError("INVALID_INPUT")` with `details["size_bytes"]` and `details["max_inline_bytes"]`. Google's docs give both 20 MB and 100 MB as the inline limit; an 88 MB clip went through inline on 2026-11-25. Upload anything you send more than once: an inline clip is re-sent in full on every call.

### Usage

```python
from skell_e_router import ask_ai, upload_file

# Inline clip
response = ask_ai("gemini-4-neon", "Which numbers appear on screen?", video=["clip.mp4"])

# Uploaded file
with open("episode.mp4", "rb") as f:
    ref = upload_file(f, "video/mp4", display_name="episode.mp4")
response = ask_ai("gemini-4-neon", "Summarize this episode.", video=[ref])
```

### `upload_file()` and `files`

`upload_file(file, mime_type, display_name=None, config=None, wait_until_ready=True, ready_timeout=300.0)` uploads bytes or a binary file object to Gemini's Files API and returns a `GeminiFileRef`. Google keeps an upload for 48 hours.

Gemini processes an upload before a prompt may use it. A 65 KB clip took about 3 seconds. `upload_file()` polls once a second until the file is `ACTIVE`. It raises `RouterError("UPLOAD_ERROR")` if Gemini reports `FAILED`, the file is still processing after `ready_timeout` seconds, or the status check fails three times in a row. The upload itself succeeded in the last two cases, and `details["uri"]` carries its URI. With `wait_until_ready=False` it returns right after the upload. Gemini answered a prompt that referenced a still-processing clip, but its usage data had no prompt token count, so `AIResponse.prompt_tokens` and `AIResponse.cost` were `None`.

`files=[ref]` takes the same `GeminiFileRef` for any uploaded file type, such as audio or a PDF. For video, `video=[ref]` and `files=[ref]` build the same content part.

### How It Works

The router builds an OpenAI-style `file` content part after the text, images and audio:

```python
# inline path or data URI
{"type": "file", "file": {"file_data": "data:video/mp4;base64,<data>", "format": "video/mp4"}}
# GeminiFileRef
{"type": "file", "file": {"file_id": "https://generativelanguage.googleapis.com/v1beta/files/abc123", "format": "video/mp4"}}
```

- **Gemini direct SDK**: `file_data` becomes `Part.from_bytes(data, mime_type)`, `file_id` becomes `Part.from_uri(file_uri, mime_type)`. A `file_id` part without `format` needs a URI whose extension gives the MIME type.
- **Pictures a second**: Gemini looks at one picture a second. `"fps"` in the `file` object asks for more or fewer, above 0 and at most 24: `{"type": "file", "file": {"file_data": ..., "format": "video/mp4", "fps": 5}}`. Each picture costs about 71 tokens on `gemini-4-neon`. Added in 3.71.0, direct Gemini path only. Any other route raises `UNSUPPORTED_MODALITY` (3.71.1).
- **LiteLLM path** (`direct_sdk=False`): the part is forwarded unchanged and LiteLLM converts it.
- A video data URI inside an `image_url` part still works on both paths and keeps its own MIME type.

### Constraints

- `video` and `files` need a Gemini model. Any other model raises `RouterError("UNSUPPORTED_MODALITY")` before a request is sent.
- Both only work when `user_input` is a **string**. For `list[dict]` input, embed `file` content parts directly in your messages.
- A missing file, an unrecognized extension, a non-video MIME type or a malformed data URI raises `RouterError("INVALID_INPUT")`.
- Video is billed as prompt tokens. The 6-second, 320x240 test clip with audio added 528 prompt tokens on `gemini-3.5-flash-lite`, about 90 per second.

### Content parts the router cannot convert

On the direct Gemini and direct Anthropic paths, a content part the router cannot convert raises an error. It is never dropped.

| Path | Accepted part types | Anything else |
|------|--------------------|---------------|
| Gemini direct | `text`, `image_url`, `input_audio`, `file` | `INVALID_INPUT`, with `details["part_type"]` |
| Anthropic direct | `text`, `image_url` | `input_audio` and `file` raise `UNSUPPORTED_MODALITY`; other types raise `INVALID_INPUT` |

These also raise `INVALID_INPUT` on both paths: a non-dict entry in a content list, a part with a broken shape (an `image_url` without a URL, `input_audio` that is not base64), message content that is not a string, a list or `None`, and a system message with non-text parts. Gemini skips empty text parts because the API rejects them.

A system message may be a string or a list of `text` parts. Gemini receives the parts joined with newlines. Anthropic receives the same joined string, or the blocks themselves when any carries `cache_control`.

---

## Image Output (Generation)

The `nano-banana-3` model (alias: `gemini-3-pro-image`) can generate images. Generated images are returned on the `AIResponse.images` field when using `rich_response=True`.

### Usage

```python
import base64
from skell_e_router import ask_ai

response = ask_ai(
    "nano-banana-3",
    "Generate a charcoal drawing of a skull",
    rich_response=True,
)

# response.images is a list of image dicts (or None if no images)
if response.images:
    for i, img in enumerate(response.images):
        data_url = img["image_url"]["url"]  # "data:image/jpeg;base64,..."
        header, encoded = data_url.split(",", 1)
        with open(f"output_{i}.jpg", "wb") as f:
            f.write(base64.b64decode(encoded))
```

### Combined Input + Output

You can send a reference image and ask the model to generate a new image based on it:

```python
response = ask_ai(
    "nano-banana-3",
    "Read the text in this image and create an illustration of what it says",
    images=["reference.jpg"],
    rich_response=True,
)
```

### Image Response Format

Each item in `response.images` is a dict with this structure:

```python
{
    "image_url": {
        "url": "data:image/jpeg;base64,/9j/4AAQSkZ...",
        "detail": "auto"
    },
    "index": 0,
    "type": "image_url"
}
```

### How It Works

- The `nano-banana-3` model has `modalities` in its `supported_params`. The router auto-injects `modalities=["text", "image"]` to tell LiteLLM to request image output.
- You can override this by passing `modalities=["text"]` if you only want text from this model.
- When `rich_response=False` (the default), `ask_ai()` returns just the text content string. Images are only accessible via the `AIResponse` object with `rich_response=True`.
- The model aliases `"nano-banana-3"` and `"gemini-3-pro-image"` both point to `gemini/gemini-3-pro-image`.

---

## Image Generation (`generate_image`)

`generate_image()` is one call over three providers: OpenAI's GPT-Image models, ByteDance Seedream on DeepInfra, and Gemini's image models. It always hands back an `ImageResponse` with decoded bytes, usage, cost, and a `save()` helper.

OpenAI and DeepInfra both speak the OpenAI images API, so both go through the `openai` SDK (DeepInfra with `base_url` pointed at its OpenAI-compatible gateway). LiteLLM's image helper silently drops the newer GPT-Image parameters (`background`, `output_format`, `output_compression`), so this path bypasses it, for the same reason the direct Anthropic and Gemini paths exist. Gemini has no images endpoint at all — image output arrives inside a chat turn — so that provider delegates to `ask_ai(rich_response=True)` and unpacks the returned data URLs. Key resolution, retry/backoff, and error wrapping are shared with the rest of the router.

If you want text and images together in one response, call `nano-banana-3` through `ask_ai()` instead. See [Image Output (Generation)](#image-output-generation).

### Usage

```python
from skell_e_router import generate_image

resp = generate_image("gpt-image", "a simple red circle on white")
resp.save("circle.png")

print(resp.model, resp.input_tokens, resp.output_tokens, resp.cost)
```

Same call, different provider:

```python
resp = generate_image("seedream-4.5", "a simple red circle on white", size="2048x2048")
resp.save("circle.jpg")   # Seedream returns JPEG; resp.format says so
print(resp.cost)          # 0.04 — flat per image, no usage tokens reported

resp = generate_image("nano-banana-3", "a simple red circle on white")
print(resp.format, resp.cost, resp.output_tokens)   # jpeg 0.135 1208
```

Several images at once, written into a folder:

```python
resp = generate_image(
    "gpt-image-2.5-sunburst",
    "an anatomical study of a human hand, graphite",
    size="1024x1536",
    quality="high",
    n=3,
)
paths = resp.save("out/", stem="hand")  # ['out/hand_0.png', 'out/hand_1.png', 'out/hand_2.png']
```

Editing reference images (GPT-Image routes to `/v1/images/edits`; Gemini sends them as chat input):

```python
resp = generate_image(
    "gpt-image",
    "put the character on a beach at sunset",
    images=["character.png", "https://example.com/beach.jpg"],
    background="transparent",
)
resp.save("composite.png")
```

### Parameters

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `model_alias` | str | required | Alias from the models table below |
| `prompt` | str | required | What to draw, or how to change `images` |
| `size` | str | `"auto"` | A named size for the model, or a custom `"WIDTHxHEIGHT"` (see below) |
| `quality` | str | `"auto"` | GPT-Image only |
| `n` | int | `1` | 1–10 images per call. GPT-Image and Seedream only |
| `background` | str \| None | `None` | GPT-Image only. `"auto"`, `"transparent"`, `"opaque"`. Transparent needs PNG or WebP output |
| `output_format` | str | `"png"` | GPT-Image only. `"png"`, `"jpeg"`, `"webp"` |
| `output_compression` | int \| None | `None` | GPT-Image only. 0–100, JPEG and WebP |
| `images` | list \| None | `None` | Reference images. GPT-Image routes to the edits endpoint; Gemini passes them as chat input; Seedream rejects them. Each entry may be a local path, an http(s) URL, a `data:` URI, or raw `bytes` (`bytes` is GPT-Image only) |
| `verbosity` | str | `"none"` | `"none" \| "response" \| "info" \| "debug"` |
| `config` | dict \| None | `None` | e.g. `{"openai_api_key": "sk-..."}`, `{"deepinfra_api_key": "..."}`, `{"gemini_api_key": "..."}`. Overrides the env var |
| `**kwargs` | any | none | Forwarded verbatim to the provider call |

### Provider parameter rules

A provider that can't honor a parameter raises `RouterError("INVALID_PARAM")` rather than dropping it, so you never get back an image that quietly ignored what you asked for. Defaults always pass, which is what makes `generate_image(any_alias, prompt)` work everywhere.

| Parameter | OpenAI GPT-Image | DeepInfra Seedream | Gemini |
|---|---|---|---|
| `size` | named or custom `WxH` | custom `WxH` only | `"auto"` or `"1024x1024"`, never sent |
| `quality` | full tier list | must stay `"auto"` | must stay `"auto"` |
| `n` | 1–10 | 1–10 | must stay `1` |
| `background` | supported | must stay `None` | must stay `None` |
| `output_format` | supported | must stay `"png"` | must stay `"png"` |
| `output_compression` | supported | must stay `None` | must stay `None` |
| `images` | edits endpoint | rejected | chat input |

Because Seedream and Gemini pick the container themselves, the requested `output_format` is not what you get. `ImageResponse.format` is read from the returned bytes' magic numbers (falling back to the data URL's mime type on Gemini), so `resp.format` and `resp.extension` always describe the real file. Seedream returns JPEG.

**Sizes.** GPT-Image takes `"auto"` plus `1024x1024`, `1536x1024`, and `1024x1536`. Custom `"WIDTHxHEIGHT"` values are accepted when both edges are divisible by 16, the longest edge is ≤ 3840, total pixels land between 655,360 and 8,294,400, and the aspect ratio stays between 1:3 and 3:1. Seedream takes any `"WIDTHxHEIGHT"`; the shorthand `"2K"` / `"4K"` its model card mentions is rejected by DeepInfra's gateway, so the router rejects it up front too. `seedream-4.5` additionally refuses anything under 3,686,400 pixels, which the router checks locally — otherwise DeepInfra answers with a 500 that looks like an outage and burns all three retries. Gemini chooses its own resolution, so only `"auto"` and `"1024x1024"` are accepted and neither is sent. The router validates all of this before spending a request.

### Models

| Alias | Model | Provider | Key | Quality tiers | Price |
|---|---|---|---|---|---|
| `gpt-image`, `gpt-image-2.5` | `gpt-image-2.5-flare` | OpenAI | `OPENAI_API_KEY` | auto, low, medium, high, xhigh, max | $5.00 / $8.00 / $30.00 per 1M text-in / image-in / image-out tokens |
| `gpt-image-2.5-sunburst` | `gpt-image-2.5-sunburst` | OpenAI | `OPENAI_API_KEY` | auto, low, medium, high, xhigh, max | same as above |
| `gpt-image-2` | `gpt-image-2` | OpenAI | `OPENAI_API_KEY` | auto, low, medium, high | same as above |
| `seedream-4.5` | `ByteDance/Seedream-4.5` | DeepInfra | `DEEPINFRA_API_KEY` | — | $0.04 / image |
| `seedream-4` | `ByteDance/Seedream-4` | DeepInfra | `DEEPINFRA_API_KEY` | — | $0.04 / image |
| `seedream-5-pro` | `ByteDance/Seedream-5.0-Pro` | DeepInfra | `DEEPINFRA_API_KEY` | — | $0.0495 / image up to 2,359,296 px, $0.099 above |
| `nano-banana-3`, `gemini-3-pro-image`, `nano-banana-pro` | `gemini-3-pro-image` | Gemini | `GEMINI_API_KEY` | — | per-token, priced by the chat path |

`gpt-image-2.5-flare` is the fast variant and the target of the bare `gpt-image` alias. `gpt-image-2.5-sunburst` takes longer and follows detailed prompts more precisely. Text output tokens are not billed on GPT-Image, so cost is text input plus image input plus image output.

Default sizes differ: `"auto"` sends nothing on GPT-Image (OpenAI decides), resolves to `2048x2048` on `seedream-4.5`, and to `1024x1024` on `seedream-4` and `seedream-5-pro`. On Gemini, `"auto"` is never sent at all.

DeepInfra reports no usage on the images endpoint, so `input_tokens` / `output_tokens` / `total_tokens` come back `None` for Seedream and `cost` is the registry's per-image price times the number of images returned. Gemini's numbers come straight off the chat response.

### Response

`generate_image()` always returns an `ImageResponse`:

| Field | Type | Description |
|---|---|---|
| `images` | list[bytes] | One entry per image, already base64-decoded |
| `format` | str | `"png"`, `"jpeg"`, or `"webp"` — what the bytes actually are |
| `model` | str | Provider-reported model name |
| `size` | str | The size that went on the wire (`"auto"` resolved to a real size where the provider needs one) |
| `quality` | str | The quality that was requested |
| `input_tokens` | int \| None | Prompt plus reference-image tokens. `None` on DeepInfra |
| `output_tokens` | int \| None | Image output tokens. `None` on DeepInfra |
| `total_tokens` | int \| None | Provider-reported total. `None` on DeepInfra |
| `cost` | float \| None | USD. Tokens × registry prices on GPT-Image, per-image price × count on Seedream, the chat response's cost on Gemini. `None` when nothing is registered |
| `duration_seconds` | float \| None | Wall time of the provider call |
| `raw_response` | Any | The untouched SDK object, or the `AIResponse` on Gemini |

### `save()`

```python
resp.save(path_or_dir, stem="image") -> list[str]
```

- A directory (existing, or any path without a file extension) gets one file per image, named `<stem>_<i>.<ext>`. Missing directories are created.
- A file path with exactly one image is written verbatim.
- A file path with several images inserts the index before the extension: `shot_0.png`, `shot_1.png`.
- The extension follows `format`, with `jpeg` written as `.jpg`. `resp.extension` exposes it.

Returns the written paths in image order.

### Errors

All errors are `RouterError`:

| Code | Triggered by |
|---|---|
| `INVALID_MODEL` | unknown alias passed to `generate_image(model_alias=...)` |
| `MISSING_ENV` | the provider's key is in neither the environment nor `config` |
| `INVALID_INPUT` | empty prompt, `images` not a list, unreadable reference image, or reference images on a model that doesn't accept them |
| `INVALID_PARAM` | `size`, `quality`, `background`, `output_format`, `output_compression`, or `n` outside the model's allowed values, **or** a non-default value for a parameter the provider doesn't support |
| `PROVIDER_ERROR` | provider failure after retries, a response with no image data, or a malformed data URL from Gemini. Fixed safe message and category, no original provider exception attached |

Validation runs before the HTTP call, so a bad `quality` costs nothing. Retries follow the same policy as the rest of the router: 3 attempts on 429/5xx/timeout with `Retry-After` honored.

---

## Gemini Deep Research Agent

The Gemini Deep Research Agent autonomously plans, executes, and synthesizes multi-step research tasks. It navigates complex information landscapes using web search to produce detailed, cited reports.

**Key characteristics:**
- Research tasks take **several minutes** (up to 60 min max)
- Uses Google's Interactions API (not LiteLLM)
- Requires `GEMINI_API_KEY` (via `config`, environment variable or 1Password)

### Basic Usage

```python
from skell_e_router import ask_deep_research, DeepResearchError

try:
    result = ask_deep_research(
        "Research the history of Google TPUs",
        verbosity="info",      # Shows progress updates
        poll_interval=10.0,    # Check status every 10 seconds
        timeout=1800.0,        # 30 minute timeout
    )

    print(result.text)         # The research report (with resolved URLs)
    print(result.id)           # Interaction ID for follow-ups

    # Parsed citations with titles and permanent URLs
    for cit in result.parsed_citations:
        print(f"[{cit.number}] {cit.title}: {cit.url}")

    if result.usage:
        print(f"Tokens: {result.usage.total_tokens}")

except DeepResearchError as err:
    print(f"Error: {err.code} - {err.message}")
```

### Streaming with Progress Updates

```python
from skell_e_router import ask_deep_research

def on_progress(event_type: str, content: str):
    if event_type == "start":
        print(f"Research started: {content}")  # content is interaction_id
    elif event_type == "thought":
        print(f"[Thinking] {content}")
    elif event_type == "text":
        print(content, end="", flush=True)

result = ask_deep_research(
    "Compare AWS, Azure, and GCP for ML workloads",
    stream=True,
    on_progress=on_progress,
)
```

**Note:** The router automatically handles transient errors like `gateway_timeout` during streaming. If Google's API times out mid-research, the router reconnects and continues from where it left off - no action required from your code.

### Follow-up Questions

```python
from skell_e_router import ask_deep_research, deep_research_follow_up

# Initial research
result = ask_deep_research("Research quantum computing advances in 2024")

# Ask follow-up about the completed research
clarification = deep_research_follow_up(
    previous_interaction_id=result.id,
    query="Summarize the key challenges in 3 bullet points"
)
```

### Formatted Output

You can steer the agent's output by providing formatting instructions:

```python
prompt = """
Research the competitive landscape of EV batteries.

Format the output as a technical report with:
1. Executive Summary
2. Key Players (include a comparison table)
3. Technology Trends
4. Future Outlook
"""

result = ask_deep_research(prompt, verbosity="info")
```

### With File Search (Experimental)

Combine web search with your own data:

```python
result = ask_deep_research(
    "Compare our Q3 report against public market trends",
    tools=[{
        "type": "file_search",
        "file_search_store_names": ["fileSearchStores/my-store"]
    }]
)
```

### DeepResearchResult Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | str | Interaction ID (use for follow-ups) |
| `status` | str | "completed" or "failed" |
| `text` | str | The final research report (with resolved citation URLs) |
| `text_without_sources` | str | Report text without the Sources section |
| `parsed_citations` | list[ParsedCitation] | Structured citations with resolved URLs and titles |
| `citations` | list | Raw citations from the API |
| `usage` | DeepResearchUsage | Token counts (currently None - see note below) |
| `duration_seconds` | float | Total research time |
| `outputs` | list | All output objects from the API |
| `raw_interaction` | Any | Raw API response for advanced use |

> **Note:** The Deep Research Interactions API does not currently provide token usage data. The `usage` field will be `None`. This differs from the standard `generate_content` API. If Google adds usage tracking in the future, it will be automatically populated.

### Citation Processing

By default, `ask_deep_research()` automatically processes citations:
- Extracts citations from the Sources section
- Resolves temporary `vertexaisearch` redirect URLs to permanent URLs
- Fetches page titles for better context
- Rebuilds the Sources section with resolved links

```python
from skell_e_router import ask_deep_research

result = ask_deep_research("Research quantum computing advances")

# Access parsed citations
for cit in result.parsed_citations:
    print(f"[{cit.number}] {cit.title or cit.domain}")
    print(f"    URL: {cit.url}")

# Get report without sources (useful for custom formatting)
print(result.text_without_sources)
```

**ParsedCitation Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `number` | int | Citation number in the report |
| `domain` | str | Source domain (e.g., "wikipedia.org") |
| `url` | str | Resolved permanent URL |
| `title` | str | Page title (falls back to domain if unavailable) |
| `redirect_url` | str | Original vertexaisearch redirect URL |

**Disable citation resolution** if you want faster results (skips URL resolution):

```python
result = ask_deep_research("My query", resolve_citations=False)
```

### Converting Results to JSON

Use the `.to_dict()` method to serialize results for APIs or storage:

```python
from skell_e_router import ask_deep_research
import json

result = ask_deep_research("Research topic")
data = result.to_dict()
json_output = json.dumps(data, indent=2)
```

### Automatic Reconnection

The router automatically handles transient streaming errors (like `gateway_timeout`, `connection_reset`, `unavailable`). When these occur mid-research, it reconnects and continues from where it left off. This means your streaming code doesn't need special error handling for network interruptions.

### Error Handling

| Code | Description |
|------|-------------|
| `TIMEOUT` | Research exceeded timeout limit |
| `RESEARCH_FAILED` | The research task failed |
| `STREAM_FAILED` | Stream failed after exhausting reconnection attempts |
| `STREAM_ERROR` | Non-retryable streaming error |
| `PROVIDER_ERROR` | API error from Gemini (may be transient) |
| `MISSING_API_KEY` | GEMINI_API_KEY not found (in `config`, env or 1Password) |
| `MISSING_DEPENDENCY` | google-genai package not installed |

**Note:** `PROVIDER_ERROR` can occur occasionally due to transient API issues. Implement retry logic if needed:

```python
from skell_e_router import ask_deep_research, DeepResearchError
import time

def research_with_retry(query, max_retries=3):
    for attempt in range(max_retries):
        try:
            return ask_deep_research(query)
        except DeepResearchError as e:
            if e.code == "PROVIDER_ERROR" and attempt < max_retries - 1:
                print(f"Provider error, retrying ({attempt + 1}/{max_retries})...")
                time.sleep(5)
            else:
                raise
```

---

## Google Search Grounding (Gemini 2.0+)

For standard `ask_ai()` calls with Gemini models, you can enable Google Search Grounding to let the model search the web for real-time information. This is different from Deep Research - it's a quick, single-query search capability.

```python
from skell_e_router import ask_ai

response = ask_ai(
    "gemini-3-pro-preview",
    "What is the latest news on the James Webb Telescope?",
    verbosity="response",
    # Enable Google Search Grounding
    web_search_options={"search_context_size": "high"}  # Options: "low", "medium", "high"
)
```

**Key points:**
- Works with Gemini 2.0+ models (`gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-3-pro-preview`, etc.)
- Uses `web_search_options` parameter with `search_context_size` to control search depth
- Options for `search_context_size`: `"low"`, `"medium"`, `"high"`
- Returns grounding metadata with citations in the response
- This is a server-side capability, not client-side function calling
- Can be combined with `reasoning_effort` for thinking models

---

## Direct Gemini SDK (Low-Latency Mode)

For speed-critical Gemini models, the router can bypass LiteLLM and call the Google `google-genai` SDK directly. This eliminates 0.3–1.7s of overhead per call.

### How It Works

- All Gemini Flash models use the direct SDK path **by default**: `gemini-3-flash-preview`, `gemini-3.1-flash-lite-preview`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`
- `gemini-2.5-pro` aliases `gemini-3.8-flash`, and `gemini-2.5-flash` aliases `gemini-3.5-flash-lite`. Both use the direct SDK, successor reasoning levels and successor prices. Rich responses report the successor name. The `gemini/`-prefixed old names also resolve to the successors.
- `gemini-3.1-pro-preview` and other models without a direct SDK default use LiteLLM
- You can override this per-call with the `direct_sdk` parameter

### Usage

```python
from skell_e_router import ask_ai

# Flash Lite uses direct SDK automatically (fastest path)
response = ask_ai("gemini-3.1-flash-lite-preview", "Hello")

# Force any Gemini model to use the direct SDK
response = ask_ai("gemini-2.5-flash", "Hello", direct_sdk=True)

# Force back to LiteLLM path
response = ask_ai("gemini-3.1-flash-lite-preview", "Hello", direct_sdk=False)
```

### Behavior

| `direct_sdk` value | Effect |
|---|---|
| `None` (default) | Uses the model's built-in default (`True` for flash-lite, `False` for others) |
| `True` | Forces direct SDK path (only works with Gemini models) |
| `False` | Forces LiteLLM path |

### Streaming

The direct SDK path supports streaming. When `stream=True`, it returns a chunk iterator from `generate_content_stream()`:

```python
for chunk in ask_ai("gemini-2.5-flash", "Tell me a story", stream=True):
    print(chunk.text, end="", flush=True)
```

### Function Calling (Tools)

The direct SDK path converts OpenAI-format tool definitions to Google SDK format:

```python
tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
}}]

response = ask_ai(
    "gemini-2.5-flash", "What's the weather in NYC?",
    tools=tools, tool_choice="auto", rich_response=True
)

if response.tool_calls:
    for tc in response.tool_calls:
        print(f"{tc['function']['name']}({tc['function']['arguments']})")
```

Tool call ids are Gemini's own `function_call.id` when Gemini sends one; the router mints `call_<hex>` only when it is absent. Since v3.44.0, tool history is sent back in Gemini's native form: an assistant message's `tool_calls` become `functionCall` parts (with the call id) on the model turn, and consecutive `role: "tool"` messages become one user turn of `functionResponse` parts, each with the matching id, the call's function name, and `response={"output": <tool text>}`. A tool message whose `tool_call_id` matches no earlier call and has no `name` goes out as labeled user text, because Gemini rejects an unanswered `functionResponse`. Empty or whitespace-only text is never sent as a part; a conversation with nothing left raises `RouterError("INVALID_PARAM")`.

**tool_choice mapping:**

| OpenAI value | Google SDK mode |
|---|---|
| `"auto"` | `AUTO` |
| `"none"` | `NONE` |
| `"required"` | `ANY` |
| `{"type": "function", "function": {"name": "X"}}` | `ANY` with `allowed_function_names=["X"]` |

### Thinking / Reasoning on the Direct SDK Path

The direct SDK path handles thinking configuration differently depending on what the model supports:

- **Models with `budget_tokens`** (e.g., `gemini-2.5-flash-lite`): `budget_tokens` maps to `ThinkingConfig(thinking_budget=N)`. `reasoning_effort` also maps to `thinking_budget` (low=1024, medium=2048, high=4096). A model that declares neither parameter also gets a budget, never `thinking_level`, which Gemini 2.5 rejects.
- **Models with only `reasoning_effort`** (e.g., `gemini-3.1-flash-lite-preview`, `gemini-3-flash-preview`): `reasoning_effort` maps to `ThinkingConfig(thinking_level="LOW"/"MEDIUM"/"HIGH")`. `minimal`, and `budget_tokens=0` on a model that lists `minimal`, goes to Google as thinking level `MINIMAL` in the raw request body. The router never sends `thinking_budget=0` for it, which `gemini-3.5-flash-lite` rejects with a 400. `xhigh`, which only `gemini-helium`, `gemini-4-neon` and `gemini-4-hydrogen` accept, goes to Google as thinking level `XHIGH` in the raw request body, because some `google-genai` releases reject that value in `ThinkingConfig`. `budget_tokens` is converted to the appropriate thinking level (never `xhigh`). This avoids the `ThinkingConfig thinking_budget Extra inputs are not permitted` validation error that occurs when sending `thinking_budget` to models that don't support it.

### Limitations

- **Cost calculation** uses hardcoded pricing rather than LiteLLM's cost table

---

## Direct Anthropic SDK (Low-Latency Mode)

All Claude models bypass LiteLLM by default, calling the `anthropic` SDK directly. Same pattern as the Gemini direct path — eliminates 0.3–1.7s of overhead per call.

### How It Works

- All Claude models use the direct SDK path **by default**
- You can override this per-call with the `direct_sdk` parameter

### Usage

```python
from skell_e_router import ask_ai

# Uses direct SDK automatically
response = ask_ai("claude-sonnet-4-6", "Hello")

# Force back to LiteLLM path
response = ask_ai("claude-sonnet-4-6", "Hello", direct_sdk=False)
```

### Streaming

When `stream=True`, returns a stream context manager from `client.messages.stream()`:

```python
with ask_ai("claude-sonnet-4-6", "Tell me a story", stream=True) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

### Prompt Caching (`enable_caching`)

Anthropic prompt caching is **opt-in per call** — unlike OpenAI, Gemini, and xAI,
which cache repeated prompt prefixes automatically, Anthropic requires explicit
`cache_control` markers. Pass `enable_caching=True` to add them:

```python
response = ask_ai("claude-haiku-4-5", prompt, system_message, enable_caching=True)
```

- **Only affects Anthropic models.** For every other provider the flag is a no-op
  (their server-side caching is already automatic).
- Places two cache breakpoints: one on the system prompt, one on the last content
  block of the last message — so the system prompt and conversation prefix are
  served from cache on subsequent calls within Anthropic's 5-minute cache TTL.
- **Caller-placed breakpoints win (v3.22.0).** If your message content blocks
  already carry `cache_control` (e.g. skell-e-agent's CachePoint mapping, including
  `{"ttl": "1h"}`), both provider paths forward them to Anthropic as-is and the
  router skips its own last-message breakpoint; the system-prompt breakpoint is
  still added. Anthropic allows at most 4 breakpoints per request — with the
  system one that leaves 3 for caller placement.
- **TTL ordering enforced (v3.43.1, extends v3.22.1).** Anthropic requires
  breakpoint TTLs in non-increasing order (`tools` → `system` → `messages`) and
  rejects the request with HTTP 400 otherwise. The router walks every marker in
  request order and raises any marker ahead of a `{"ttl": "1h"}` marker to 1h,
  including its own system-prompt breakpoint. Raising keeps the caller's intent
  (the 1h marker already holds that whole prefix for an hour) where lowering
  would silently shorten their cache; a 1h cache write bills at 2x the input
  price instead of 1.25x. Caller marker dicts are never mutated in place. Since v3.43.2, the LiteLLM path copies the request before applying cache settings, so adjustments also leave the caller's saved messages and content blocks unchanged.
- **Tool results (v3.43.1).** A `role: tool` message may carry its content as a
  block list (text and `image_url` parts); the router converts the blocks into
  `tool_result` content instead of stringifying the list. Anthropic documents
  `cache_control` on the `tool_result` block itself, so a marker on the tool
  message (`msg["cache_control"]`, the skell-e-agent 0.8.8 contract) or inside
  any of its blocks is hoisted onto the `tool_result` block and counts as a
  caller-placed breakpoint.
- **Off by default** because the first (cache-write) request is billed at 1.25x
  the input price; cache reads are billed at 0.1x. It pays off from the second
  request on the same prefix — use it for multi-turn agent loops and repeated
  large system prompts, not one-shot calls.
- Works on both the direct SDK path and the LiteLLM fallback (`direct_sdk=False`).
- With caching active, `AIResponse.prompt_tokens` reports the full prompt size
  (uncached + cache-write + cache-read tokens) and `cost` applies the correct
  1.25x/0.1x rates to the cached portions.
- Caching is a **prefix match**: any change early in the prompt (timestamps,
  IDs, reordered content) invalidates everything after it. Keep volatile content
  at the end of the last message.

**OpenAI, GPT-5.6 and later.** OpenAI caches without `enable_caching`, but it saves the prefix at the end of the newest message only. If your requests end with text that the next request does not repeat (a reminder, the time), nothing behind the system prompt is ever read back. Put `cache_control` on the last block that does repeat, or on the tool message itself, and the router sends it as OpenAI's `prompt_cache_breakpoint`:

- Models with `supports_cache_breakpoints=True` in the registry, on the Responses route. For every other OpenAI model the marker is ignored, because GPT-5.4 and earlier answer it with a 400.
- User and tool messages only. The newest three markers are sent: OpenAI saves four prefixes per request and its automatic one takes a slot. A `prompt_cache_breakpoint` you write on such a message yourself counts as one of the three.
- A marker on audio or on an empty text moves back to the nearest text, picture or file block of the same message. With none there, it is dropped.
- A `ttl` is ignored. OpenAI keeps a prefix for at least 30 minutes.

### Function Calling (Tools)

The direct SDK path converts OpenAI-format tool definitions to Anthropic format (`parameters` → `input_schema`):

```python
tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
}}]

response = ask_ai(
    "claude-sonnet-4-6", "What's the weather in NYC?",
    tools=tools, tool_choice="auto", rich_response=True
)

if response.tool_calls:
    for tc in response.tool_calls:
        print(f"{tc['function']['name']}({tc['function']['arguments']})")
```

Tool call ids are Gemini's own `function_call.id` when Gemini sends one; the router mints `call_<hex>` only when it is absent. Since v3.44.0, tool history is sent back in Gemini's native form: an assistant message's `tool_calls` become `functionCall` parts (with the call id) on the model turn, and consecutive `role: "tool"` messages become one user turn of `functionResponse` parts, each with the matching id, the call's function name, and `response={"output": <tool text>}`. A tool message whose `tool_call_id` matches no earlier call and has no `name` goes out as labeled user text, because Gemini rejects an unanswered `functionResponse`. Empty or whitespace-only text is never sent as a part; a conversation with nothing left raises `RouterError("INVALID_PARAM")`.

**tool_choice mapping:**

| OpenAI value | Anthropic format |
|---|---|
| `"auto"` | `{"type": "auto"}` |
| `"none"` | `{"type": "none"}` |
| `"required"` | `{"type": "any"}` |
| `{"type": "function", "function": {"name": "X"}}` | `{"type": "tool", "name": "X"}` |

### Extended Thinking

Claude models support extended thinking via `budget_tokens`, `thinking`, or `reasoning_effort`:

```python
# budget_tokens — explicit control
response = ask_ai("claude-sonnet-4-6", "Solve this", budget_tokens=4096)

# reasoning_effort — maps to thinking automatically
# On models with native reasoning_effort (opus-4-6, sonnet-4-6): uses adaptive thinking
# On other models: maps to budget (low=1024, medium=2048, high=4096)
response = ask_ai("claude-opus-4-6", "Analyze this", reasoning_effort="high")

# thinking dict — full control (passed through as-is)
response = ask_ai("claude-sonnet-4-6", "Complex task", thinking={"type": "enabled", "budget_tokens": 2048})
```

**Anthropic constraint:** When thinking is enabled or adaptive, the router automatically forces `temperature=1` and drops `top_p` below 0.95.

### Temperature and Anthropic's API version

Only `claude-haiku-4-5`, `claude-sonnet-4-6`, `claude-opus-4-5` and `claude-opus-4-6` take a `temperature`. For every other Claude model the router leaves it out, and the call runs at Anthropic's default of 1.0.

Direct Claude calls name Anthropic's API version 2023-06-01 (`anthropic_direct.ANTHROPIC_API_VERSION`), whatever version the installed SDK defaults to. A caller cannot change it: the router's value beats an `anthropic-version` in the SDK's `ANTHROPIC_CUSTOM_HEADERS` variable, and the router keeps one client per API key. `betas` works as before. The newer version, 2026-10-21, answers 400 to `temperature`, `top_p` and `top_k` on every model and has no replacement for them. To move to it, first take `temperature` out of the four models' `supported_params`. They then sample at 1.0, and `temperature=0` no longer gives steadier answers.

### Betas

Pass beta feature flags via the `betas` parameter, which maps to the `anthropic-beta` header:

```python
response = ask_ai(
    "claude-sonnet-4-6", "Write a long essay",
    betas=["context-management-2025-06-27"]
)
```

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

### Pricing

Cost is computed from hardcoded per-1M-token rates:

| Model | Input | Output |
|---|---|---|
| claude-opus-4-6 | $5.00 | $25.00 |
| claude-sonnet-4-6 | $3.00 | $15.00 |
| claude-opus-4-5 | $5.00 | $25.00 |
| claude-haiku-4-5 | $1.00 | $5.00 |

### Limitations

- **Cost calculation** uses hardcoded pricing rather than LiteLLM's cost table

---

## Request timeout

```python
response = ask_ai("gemini-3.5-flash-lite", "Classify this message.", timeout=10)

# A hard ceiling: one attempt of at most 2.5 seconds, then RouterError.
response = ask_ai("gemini-3.5-flash-lite", "Classify this message.", timeout=2.5, max_attempts=1)
```

`ask_ai(..., timeout=N)` limits each HTTP attempt to N seconds on every provider. Use a finite positive number. `None` or leaving it out keeps the provider SDK's own limit. Any other value raises `INVALID_PARAM` before a request goes out. A call that runs out of time raises `RouterError` with `details["category"] == "timeout"`.

The limit applies to one attempt, and the router retries a timeout like any other transient failure (see Retry Policy below). The Anthropic SDK also retries inside each attempt. With `timeout=0.05` on December 12, 2026, the whole call failed after 2.5 to 11 seconds depending on the provider. For a ceiling on the whole call, add `max_attempts=1` (see Retry Policy below). On December 12, 2026, a call that could not finish inside `timeout=1` gave up after 1.05 to 1.08 seconds with `max_attempts=1` on Gemini, Claude, OpenAI and xAI. With `max_attempts` left out the same call took 9.1 seconds on Gemini, 15.5 on OpenAI and 19.4 on Claude.

On a Gemini stream the limit covers the whole stream. Once the stream has kept you waiting N seconds in total, it ends with a timeout error. Time your code spends between chunks does not count. On other providers the limit covers the wait for each chunk, so a stream that keeps sending can run longer than N.

Any positive N works on Gemini. Google rejects a request deadline under 10 seconds, so for a shorter timeout the router sends Google a 10 second deadline and its own HTTP client gives up after N. On December 12, 2026, a Gemini call that could not finish inside `timeout=1` failed after 9.1 seconds: three 1 second attempts plus waits of 2 and 4 seconds.

Before 3.57.2 `ask_ai` dropped `timeout` on every path. On 3.57.2 a Gemini call with a timeout under 10 failed with a 400; 3.57.3 fixed it.

## Retry Policy

The router has an internal retry up to 3 times before sending the response.

- Retries: only on network/timeout errors, HTTP 500/502/503/504, and 429 without quota/billing exhaustion.
- No retry: bad params (4xx), auth/permission errors, not found, quota/billing 429, policy blocks.
- Backoff: exponential with jitter; if `Retry-After` is present on 429/503, it is honored up to a maximum of 120 seconds. If `Retry-After` exceeds 120 seconds, no retry is attempted and the error is returned.

### `max_attempts`

```python
response = ask_ai("claude-haiku-4-5", "Classify this message.", max_attempts=1)
```

`ask_ai(..., max_attempts=N)` sets the total number of HTTP requests one call may send for retryable failures, the first request included. `1` turns retries off. It is keyword-only and works on every provider. Use a whole number of 1 or more. Any other value raises `INVALID_PARAM` before a request goes out. It means the same as in `get_embedding` and `classify`.

`None` or leaving it out keeps the retries above, and the hidden ones inside the provider libraries. The Anthropic SDK and the OpenAI SDK each send up to 3 requests inside one router try, so a failing call to Claude, an OpenAI model, DeepInfra, Meta or Moonshot sends up to 9. With `max_attempts` set, the router takes those inner retries over for that call and the number counts every request. `max_attempts=3` on Claude therefore sends 3 requests, not 9.

The waits between attempts stay the same, so `max_attempts=2` with `timeout=1` can take 1 + 2 + 1 seconds on Gemini. On Gemini a malformed answer the router would resend counts as an attempt too.

A Gemini stream sends one request whatever the limit. The router does not retry a failed Gemini stream request, with or without `max_attempts`.

`max_attempts` does not shorten a stream that has started. Pair it with `timeout` and read the stream note under Request timeout.

### `cancel_event`

```python
stop = threading.Event()
response = ask_ai("gemini-3.5-flash-lite", "Classify this message.", cancel_event=stop)
```

Set the `threading.Event` from another thread and the router sends nothing more for this call: no retry, no resend of a malformed answer, and a wait between two attempts ends at once. The request under way is not called off. Its answer is returned, or its error raised, as without the event. The router reads the event right before each request goes out. When it is set before the first one, the call raises `CANCELLED` and sends nothing.

It works on the direct Gemini path. On every other route it raises `INVALID_PARAM` before anything is sent, because the retries there sit inside the providers' SDKs. Use `max_attempts=1` there and retry in your own code.

---

## Verbosity Settings

- **none**: No output
- **response**: Response content
- **info**: Response content + response info/stats (Model, Finish Reason, Cost, Speed, Prompt Tokens, Completion Tokens, Reasoning Tokens, Total Tokens, Tool Calls, Function Call, Provider Specific Fields, Safety ratings if applicable)
- **debug** prints option names, messages, response content and statistics. The router leaves option values and raw provider responses out of the log.

---

## Groq Models

Two OpenAI open-weight models run on Groq's inference servers. They are registered with `provider="groq"` and `groq/` upstream names, so they need `GROQ_API_KEY` (or `groq_api_key` in `config`).

| Alias | Model | Thinking | Notes |
|---|---|---|---|
| `gpt-oss-120b` | `groq/openai/gpt-oss-120b` | Yes | Accepts `reasoning_effort`, tools, streaming |
| `gpt-oss-20b` | `groq/openai/gpt-oss-20b` | Yes | Smaller sibling, same parameters |

---

## Setting Default Python Encoding to UTF-8 on Windows

This project requires Python to use UTF-8 as its default file encoding. If you encounter `UnicodeDecodeError` errors when running Python scripts (especially related to reading configuration or data files), follow these steps:

1.  **Open PowerShell as Administrator:**
    *   Search for "PowerShell" in the Start menu.
    *   Right-click "Windows PowerShell" and select "Run as administrator".

2.  **Run the following command:**
    This command tells Windows to set the `PYTHONUTF8` environment variable to `1` for your user account, making Python default to UTF-8.

    ```powershell
    [System.Environment]::SetEnvironmentVariable('PYTHONUTF8', '1', 'User')
    ```

3.  **Restart Your Terminal/Computer:**
    *   Close and reopen any open PowerShell or Command Prompt windows.
    *   For the change to be fully recognized by all applications, it's sometimes necessary to log out and log back in, or even restart your computer.

After completing these steps, Python should correctly interpret files using UTF-8 encoding by default.
