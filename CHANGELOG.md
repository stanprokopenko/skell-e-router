# Changelog

## 3.72.0 - 2026-12-30

**Fixed:** a direct Gemini call that fails after one or more malformed answers says what they cost. Google bills those answers, and until now their usage went away with the error, up to three full requests. `RouterError.details` carries `discarded_attempts`, one record each as on a successful answer, and `cost`, their sum in USD, or None when none could be priced. It is there whatever ended the call, so also when a 503 followed the malformed answer. A caller that books costs has to read it from the error.

**Fixed:** `cost` on the direct Gemini path was None when Gemini left out the output count, which it does when it wrote nothing, for example when thinking used up `max_tokens`. The input and the thinking tokens are billed all the same and are priced now. What earlier malformed answers cost stays in `cost` also when the last answer reports no usage.

**Added:** `ask_ai(..., cancel_event=event)` on the direct Gemini path. Once the `threading.Event` is set, the router sends nothing more: no retry, no resend of a malformed answer, and the wait between two tries ends at once. The request under way is not called off, and its answer or error comes back as always. The event is read right before each request goes out, so also after Google's client has started. A call that has sent nothing yet raises `CANCELLED`. On any other route it raises `INVALID_PARAM`, because the retries there sit inside the providers' SDKs. A call without it is the same as before.

## 3.71.2 - 2026-12-29

**Fixed:** the refusal of 3.71.1 finds `fps` wherever messages can stand: in `extra_body` and nested inside another part too. In `extra_body` it is refused on the direct Gemini route as well, which does not read it there. A request without `fps` is the same as before.

## 3.71.1 - 2026-12-29

**Fixed:** `fps` on a video part raises `UNSUPPORTED_MODALITY` on every route but the direct Gemini one, before anything is sent. LiteLLM left it out without a word, so the caller got one picture a second and did not know. A video without `fps` goes the same way as before.

## 3.71.0 - 2026-12-29

**Added:** `"fps"` in the `file` object of a video content part says how many pictures a second Gemini looks at, above 0 and at most 24 ([Google's page](https://ai.google.dev/gemini-api/docs/video-understanding)). Without it Gemini takes one a second, too few for a gesture or a cut. On a live call to `gemini-4-neon`, a 6-second clip without sound cost 426 prompt tokens at one picture a second and 2,250 at five. Another value, or `fps` on something else than a video, raises `INVALID_INPUT` before anything is sent. A request without it is the same as before. Direct Gemini path only.

## 3.70.0 - 2026-12-29

**Added:** `classify()` accepts `jev-1.16.0`, with the standard price, limits and question types of `jev-1.14.0` ([TypeSafe's model table](https://docs.typesafe.ai/models)). `jev` still resolves to `jev-1.13.0`, and `jev-latest` is still sent as the alias, which TypeSafe points to `jev-1.14.0`. TypeSafe bills 1.16 at half price, $0.021 per 1M input tokens, through 2026-12-31 (UTC). `cost` uses the standard $0.042, so it reads too high until then.

## 3.69.0 - 2026-12-27

**Added:** `gpt-6.2-sol`, with the limits, efforts and prices of `gpt-6.1-sol`. OpenAI's [model page](https://developers.openai.com/api/docs/models/gpt-6.2-sol) names `none` as the refused effort and does not list the accepted ones. `low` to `max` each answered a live call. Adding a tool in the middle of a conversation worked too, with 5,043 of 5,173 input tokens read from the cache.

**Added:** `grok-4.7`, with the context, efforts and prices of `grok-4.6` ([model page](https://docs.x.ai/docs/models/grok-4.7)). LiteLLM prices it and counts xAI's thinking tokens. On a live call its cost was the one xAI reported. The registry's own rates are the fallback for a LiteLLM whose list is older than the model.

## 3.68.0 - 2026-12-26

**Added:** the router names a request the provider refused because the input is longer than the model takes: `RouterError.details["context_overflow"]` is True, still without any provider text. The same request would fail again, so the caller can shorten the conversation instead of showing "Provider rejected the request." It covers the refusals of OpenAI, Anthropic, Google and xAI, LiteLLM's `ContextWindowExceededError`, and Anthropic's 413 for a request that is too large. A 400 about a `max_tokens` that is too large does not get it. Streams name the refusal too. Nothing else about an error changes.

## 3.67.0 - 2026-12-26

**Added:** a `{"role": "tool_changes", "add": [...], "remove": [...]}` message changes the tools in the middle of a conversation, and everything in front of it is still read from the cache. On Claude it becomes a `system` message with `tool_addition` and `tool_removal` blocks and its beta header, on OpenAI an `additional_tools` item (OpenAI cannot withdraw a tool). `AIModel.supports_late_tools` names the models: Claude Opus 4.8 and later, Fable 5 and later, Sonnet 5.5 and later, Haiku 5.5, and the GPT-6 models. Any other model, `direct_sdk=False` on Claude and a wrong place raise `INVALID_INPUT` before anything is sent. A request without such a message is the same as before.

## 3.66.0 - 2026-12-25

**Added:** newer Claude models sign each thinking block over the system prompt, the tools and every message in front of it. When one of those changed, `claude-fable-5-2` and `claude-opus-5-6` answer 400, and Anthropic does not promise that the 5.5 models never will. The router now names that refusal: `RouterError.details["thinking_prefix_mismatch"]` is True, still without any provider text. `ask_ai(..., drop_mismatched_thinking=True)` asks Anthropic to leave out the blocks that no longer fit (`prefix_mismatch_behavior: "drop_block"`, with its beta header). It applies to adaptive thinking on the direct Anthropic path and changes nothing with thinking off or on a manual budget. It never switches thinking on: without a thinking parameter only the models that think by default get it (`AIModel.thinks_by_default`). Streams name the refusal too. Without it every request is the same as before.

## 3.65.1 - 2026-12-25

**Fixed:** on Anthropic SDK 1.0 and later, `claude-haiku-4-5`, `claude-sonnet-4-6`, `claude-opus-4-5` and `claude-opus-4-6` failed with `PROVIDER_ERROR` "Provider request failed" on every call that set `temperature`, and on every call with thinking (`reasoning_effort`, `budget_tokens` or `thinking`), where the router sets the temperature to 1 itself. Nothing was sent. SDK 1.0 removed `temperature`, `top_p` and `top_k` from its methods, and SDK 2.0 moved to Anthropic's API version 2026-10-21, which refuses all three on every model. The router now sends them in a form every SDK takes, and names API version 2023-06-01 (`anthropic_direct.ANTHROPIC_API_VERSION`) on every direct Claude call, where these four models still accept them. A caller gets the temperature it asks for, as before. Other Claude models never took one, and the router still leaves it out for them.

**Later:** every direct Claude call names 2023-06-01, so before Anthropic retires it, a router release has to move all Claude models to the newer version. Models that take no `temperature` lose nothing by that. The four above will then answer at the default temperature of 1.0, because the newer version has no replacement, so a call that uses `temperature=0` for steadier answers loses that. That release also has to take the setting out of their `supported_params`, or their calls fail.

**Note:** a caller cannot choose the API version. The router's value also beats an `anthropic-version` in `ANTHROPIC_CUSTOM_HEADERS`.

**Changed:** the router requires `anthropic>=0.77.0,<3` (was `>=0.39.0`). The old minimum could not send `reasoning_effort` to a model with adaptive thinking, because `output_config` arrived in 0.77.0. SDK majors 1 and 2 each broke calls, so a new major now waits until the suite passes on it. The limit works when pip resolves dependencies. An install with `--no-deps` ignores it.

**Tests:** GitHub also runs the suite on Anthropic SDK 0.77.0, 1.5.0 and 2.25.0. New tests send every setting the router takes, for every Claude model, through the real SDK to a local server. The old ones replaced the SDK and passed on the versions that failed.

## 3.65.0 - 2026-12-25

**Removed:** `o1`, `o3`, `gpt-5`, `gpt-5-mini` and `gpt-5-nano`. OpenAI has shut all five down and answers every call to them with 404. The names, with or without `openai/`, now raise the unknown-model error. OpenAI's replacements are `gpt-5.6-sol` for `o1`, `o3` and `gpt-5`, `gpt-5.6-terra` for `gpt-5-mini`, and `gpt-5.6-luna` for `gpt-5-nano`. These accept `reasoning_effort` `none` to `xhigh` but not `minimal`, which the `gpt-5` models took. `AIModel.is_openai_o_series` is gone too, since no registered model matched it and no project used it.

**Fixed:** a reply OpenAI cut off was reported as a normal finish unless the cause was the token cap or the content filter. `finish_reason` now carries OpenAI's own reason, such as `max_messages`, or `incomplete` when OpenAI gives none. `length` and `content_filter` are unchanged.

**Added:** a caller's `cache_control` marker on a user or tool message now reaches OpenAI as `prompt_cache_breakpoint` on GPT-5.6 and later (`AIModel.supports_cache_breakpoints`). Before, it was dropped. From GPT-5.6 on, OpenAI saves the prefix at the end of the newest message only, so an agent that ends each request with a throwaway reminder paid for its whole conversation again every time. Requests without a marker, and requests to models without the flag, are unchanged. A marker on audio or empty text moves back to the nearest text, picture or file block of its message, and a `prompt_cache_breakpoint` the caller wrote counts toward the three that are sent.

**Fixed:** `AIResponse.cost` was too low for the GPT-6 family. Tokens OpenAI saves to its cache cost 1.25x the input rate and were counted at 1x. The new pricing key `cache_write` holds that rate. `gpt-6-astra`, `gpt-6-sol` and `gpt-6-luna` also had no surcharge above 272,000 input tokens (2x input and cache, 1.5x output). The GPT-5.6 models are priced by LiteLLM, which already counted both.

## 3.64.0 - 2026-12-22

This is the first release from `main` since 3.63.0. It includes everything listed under 3.63.1, which only went out inside Solar Sailer's `3.63.1+solar1` to `+solar3` wheels. Those wheels have none of the changes in this section.

**Changed:** the router now requires Python 3.11 (`requires-python = ">=3.11"`, was 3.10). LiteLLM 1.100.1, the oldest version the router accepts, does not import on 3.10, so the old minimum promised an install that could not load. Every project that uses the router already runs 3.11 or later. On 3.10, pip now refuses to install it.

**Changed:** the router requires LiteLLM 1.100.1 or later and refuses 1.107.0. PyPI releases 1.82.7, 1.82.8 and 1.107.0 were compromised ([MAL-2026-2144](https://osv.dev/vulnerability/MAL-2026-2144)). The old minimum, 1.43.0, allowed all three.

**Removed:** `gpt-4.1` and `gpt-4o`, ahead of OpenAI shutting both down on 2027-01-14. The names, and `openai/gpt-4.1` and `openai/gpt-4o`, now raise the unknown-model error. OpenAI names `gpt-6-luna` as the replacement. It thinks at medium effort by default and its `max_tokens` cap includes thinking, so pass `reasoning_effort="none"` for one-shot calls that need no thinking.

**Fixed:** audio sent to `gpt-6.3-astra` was refused with `INVALID_INPUT` "Audio input would not reach OpenAI as audio" on LiteLLM 1.106.0 and later whenever LiteLLM used the model list inside its package: with `LITELLM_LOCAL_MODEL_COST_MAP=True`, after a failed download of the current list, and on LiteLLM 1.114 in the first moments of a process. LiteLLM removes audio for a model its list does not mark audio capable, and the packaged list does not know `gpt-6.3-astra`. The router now passes the capability to LiteLLM for the one request and changes nothing in LiteLLM's model list. A model the registry says cannot take audio is still refused before anything is sent.

**Fixed:** every OpenAI Responses call failed on LiteLLM 1.106.0 and later with `PROVIDER_ERROR` "Provider request failed", before any request left. LiteLLM began passing `drop_params`, and later `target_trims_breakpoints`, to an internal function the router overrides. The override now accepts and forwards them.

**Fixed:** a malformed content part on that route is refused as `INVALID_INPUT` on every supported LiteLLM. LiteLLM 1.114 used to raise on it first, which was reported as `PROVIDER_ERROR`.

**Fixed:** Gemini clients now name Google's `v1beta` API. google-genai 3.0 changed its default to `v1`, where preview models do not exist, so `gemini-3-flash-preview` answered 404 on a fresh install.

**Tests:** GitHub runs the suite on every push and pull request, on LiteLLM 1.100.1, 1.106.6 and 1.114.2, each with google-genai 2.23.0 and 3.12.0, and each on both of LiteLLM's model lists. `scripts/test_litellm_versions.py` runs the same matrix on a PC.

## 3.63.1 - 2026-12-22

**Fixed:** `classify()` opened a new connection for every call, and every new connection reread the CA certificate list from disk. On Stan's PC that read takes about 0.2 seconds and runs one at a time across threads. A caller with 64 threads sent about 7 requests a second, each waiting about 8 seconds with its socket already open, and TypeSafe closed the ones that had not started TLS within 15 seconds. 44 of 720 calls failed at 64 threads and 1,217 of 1,440 at 128. `classify()` now keeps its connections open, shares them between threads, and reads the CA list once per process. The same 720 calls at 64 threads finish in 4.3 seconds with no failures, and 1,440 calls at 128 threads in 5.1 seconds.

**Changed:** `classify()` sends a request again only when TypeSafe cannot have acted on it. TypeSafe has no idempotency key and bills an answered request. Before, a read timeout was retried, so an answer that arrived late was paid for and then asked for again.

- Retried, up to `max_attempts`: a connection that never opened (refused, a TLS handshake that was cut or timed out), and an answer of 429 without a quota code, 500, 502, 503, 504 or 529. A handshake the provider cut used to be `category: "provider_error"`, `retryable: False`, so one drop ended a caller's whole batch. It is now `category: "connection"`, `retryable: True`.
- Never retried, with `details["request_sent"] is True`: a read timeout, a connection dropped after the request was written, an answer still arriving at the deadline. The category stays `timeout` or `connection`. Callers that treated every `timeout` or `connection` error as safe to resend must check `retryable`.
- Never retried: a 200 that is not a usable answer. It is now `category: "malformed_response"` (was `provider_error`) and carries the `input_tokens` and `output_tokens` the body reported.
- Never retried: a secure connection that cannot be set up or verified (certificate, hostname, protocol version, cipher). New `category: "tls"`, message "Provider secure connection could not be set up or verified." (was `provider_error`).
- A refusal is read from the status line before the body, so a 403 whose body is slow is reported as a 403 at once. Only a 429's body is read, for its quota code.

**Changed:** `timeout` now bounds each attempt overall. `requests` only limits the gap between two reads, so an answer sent a byte at a time held its caller for as long as the sender liked. One daemon thread, `classify-deadline`, cuts the connection of an attempt still running at `timeout` seconds.

**Fixed:** a forked child no longer inherits the transport lock, session and TLS context of its parent. A child forked while another thread held the lock would have blocked on its first call.

**Fixed:** the caller's key is sent as explicit request authentication. A netrc entry for the host used to replace the `Authorization` header of every call.

**Fixed:** a token count that is negative, not an integer or above 1,000,000,000 makes the answer `category: "malformed_response"` and is left out of the reported counts. A 321-digit count in a 200 used to overflow the caller's arithmetic.

**Fixed:** an error the caller was already handling no longer changes the category. `classify()` called inside `except TimeoutError:` used to report a certificate failure as a timeout, because Python chains the caller's error onto anything raised below it.

What changes for callers of `classify()`:

- Up to 64 idle connections to `api.typesafe.ai` stay open for the life of the process. There is nothing to close: they end with the process, and a forked child builds its own. More than 64 threads still work; the extra connections close after their request.
- A kept connection is reused only within 30 seconds of its last request. An older one is reopened before use, which costs one TLS handshake. TypeSafe kept an idle connection usable for at least 330 seconds in a live test, but a connection that died while idle only shows it after the request is written, and that failure cannot be resent.
- The key still travels with each request. The shared connections hold no credential and refuse cookies.
- Trust is unchanged: the same CA list `requests` uses by default, still verified, with the hostname checked. `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` are still honoured, and connections made under them load that bundle per connection as before.
- Through a SOCKS proxy the router cannot tell whether a request went out, so no connection failure is resent there.

Verified without the provider: `tests/test_classification_connections.py` runs `classify()` against local HTTP and TLS servers on 127.0.0.1 and counts what the server received. It covers a 200 and a 403 whose body arrives after the timeout (one request each), a connection closed or reset after the request, a handshake that is cut (retried) and one that is refused for its protocol version or certificate (not retried), a malformed 200 with usage, an answer trickled a byte at a time, the 30 second reuse window, a CONNECT proxy, a netrc entry, the fork reset, and reuse across calls and threads with one CA load. Verified with real calls on 2026-12-22 before these retry changes (`jev-1.14.0`, one 280 px image per call): 720 of 720 at 64 threads, 1,440 of 1,440 at 128 threads, one CA load in each run, median answer time 0.07 seconds at 16 and 32 threads.

## 3.63.0 - 2026-12-21

Add `claude-opus-5-6` and `claude-sonnet-5-6` (released 2026-12-21). Direct Anthropic SDK, 1M context, 128k max output, effort `low` through `max` with `medium` as Anthropic's default on both. Adaptive thinking is always on and cannot be turned off; Sonnet 5.6 rejects the `between_tools` setting Sonnet 5.5 accepts. No sampling parameters, thinking budgets or prefill; forced tool choices are coerced to `auto`. Opus 5.6 is $4/$20 per 1M tokens with $0.20 cache reads, Sonnet 5.6 $2/$10 with $0.10 cache reads, both unchanged from 5.5.

**Fixed:** reported cache-read cost for `claude-sonnet-5-5` was twice the real charge. Anthropic bills its cache reads at $0.10 per 1M tokens (0.05x of input), not the standard 0.1x.

## 3.62.0 - 2026-12-19

**Removed:** `gemini-4-argon`. Google retired it on 2026-12-15 and answers it with `gemini-4-carbon` at Carbon's price, and new Google projects cannot call it. The alias now raises the unknown-model error. Use `gemini-4-carbon`.

## 3.61.1 - 2026-12-19

**Fixed:** threads that made their first call at the same moment each built their own provider client, one after another. With 48 threads on the direct Gemini path, every call waited about 26 seconds before its request left. The Gemini, Anthropic and image clients are now built once per key behind a lock, and the same 48 calls start in about 3 seconds, most of that the 1Password key lookup.

## 3.61.0 - 2026-12-19

Add `gemini-helium` (released 2026-12-18), Google's successor to `gemini-4-hydrogen` at the same price. Google's documented id has no "4"; `gemini-4-helium` is registered as an alias because Google's API answers that name with the same model. Direct Gemini SDK, 1M context, 65,536 max output, $1.50/$7.50/$0.075 per 1M tokens, flat, with a free tier. It accepts thinking level `minimal`/`low`/`medium`/`high`/`xhigh` and defaults to `high`. `minimal` is near-off: most calls report no thinking tokens, and a few report several dozen.

**Fixed:** reported cost for `gemini-4-carbon` and `gemini-4-argon` was half the real charge since Google doubled their prices on 2026-12-01. Both now use $4/$20/$0.20 per 1M tokens. `gemini-4-argon` is deprecated: since 2026-12-15 Google answers it with `gemini-4-carbon` at Carbon prices.

## 3.60.3 - 2026-12-18

Vault lookups discard queued and in-flight results after a session change, even when the same token signs back in. Applications can call `clear_vault_cache()` on sign-out and use `vault_retry_at(name)` to avoid restarting the retry window after a failed vault search.

## 3.60.2 - 2026-12-18

The router no longer contains a vault name.

- 1Password lookups now read the one vault the service account can read. The router finds it with `op vault list` and reads each item by vault id. The vault name is gone from the code, the README and the packaged documentation, and `utils.OP_VAULT` is removed.
- **Changed:** a service account that can read several vaults gets no 1Password lookup until `SKELL_E_ROUTER_OP_VAULT` holds the name or id of the vault to use. With the variable set, the router skips the search. A value that cannot be a vault name turns the 1Password step off, so a typo shows up as a missing key and never as a read from another vault. That covers a value of only spaces, one longer than 100 characters, and one with a `/` or a control character in it. An empty value counts as not set.
- The router searches for the vault once per process and service account token, however many keys or threads ask. It retries a failed search after 60 seconds, the same wait as a failed read, and a failed search does not count as a failed read for any key. Changing the token or `SKELL_E_ROUTER_OP_VAULT`, or forking, starts a fresh cache.
- The first key read now takes about 2.5 seconds on Stan's PC, one second more than in 3.60.1. Later keys take about 1.5 seconds each, as before.

Verified without network calls: 85 new tests in `tests/test_secret_resolver.py` cover the vault search, its cache and retry, and the override. One of them fails if any file in the package or the README names the old vault. 1,960 tests under `tests/` pass. The 2 that fail are the `test_luna_limit_reaches_chat_http[True-*]` tests already listed in [tasks](docs/TASKS.md).

Verified with real reads on 2026-12-18, from a child process with `GROQ_API_KEY` and `XAI_API_KEY` removed: both keys came back from 1Password, read by vault id. A well-formed name of a vault that does not exist returned nothing. The value `a/b` returned nothing and never started `op`. A wheel built from this version has no file that names the old vault.

## 3.60.1 - 2026-12-17

Security review of 3.60.0 for internal tools.

- A project could put its own `op` ahead of 1Password in an absolute folder on `PATH`. The router now checks only installed CLI folders. Custom installations outside those folders need to move or use config or environment keys. Stan's WinGet install works as before.
- A process that changed service accounts could reuse the previous account's keys or failed lookups. Changing the token or forking starts a fresh cache. The first lookup after a change takes another CLI read.
- A failed key check could expose other keys in a traceback with locals. The check now collects only yes or no. Image client setup errors now use the same safe messages as request errors. Debug logs omit option values and raw provider responses. Printing a Deep Research result skips raw provider data. Callers can still access those fields directly.
- A failed test could print an inherited key. Pytest now strips credentials and disables dotenv before importing the router. The live Gemini grounding check moved to `scripts/check_grounding.py`. Run it separately for a pass or fail result, without raw diagnostics.

## 3.60.0 - 2026-12-17

The router can read its keys from 1Password, so a script keeps working after the Windows variable is removed.

- **New:** every key lookup goes through one function, `resolve_secret(name, config=None)`. It tries the `config` dictionary, then the environment variable, then `op read "op://Stan Dev Secrets/<NAME>/credential"`. `ask_ai`, `upload_file`, `get_embedding`, `generate_image`, Deep Research, `classify` and `check_environment_variables` all use it. The package exports it for scripts that need a key the router does not use itself.
- **New:** the 1Password step runs only where `OP_SERVICE_ACCOUNT_TOKEN` is set and the `op` CLI is on `PATH`. Cloud Run and machines without the agent sign-in never start `op`, so nothing changes there. The router looks for `op` in absolute `PATH` folders only, never the current folder, starts it without a window and gives it 10 seconds. A value read from 1Password is kept until the process exits. A failed read is tried again after 60 seconds.
- **Changed:** the router always hands the key to the provider. Until now it passed no key for most providers and LiteLLM read the environment variable by itself, which cannot see 1Password. Deep Research now builds its Google client with the key the router found, where it used to let the SDK read the environment.
- **Changed:** a key that is present in `config` but empty no longer counts as supplied. The lookup moves on to the environment and 1Password. `classify()` keeps its rule: when a `config` dictionary is passed, it is the only source.
- **Changed:** `MISSING_ENV` messages now say the key was not found in config, the environment or 1Password. Codes and `details` are the same.
- **Tests:** `tests/conftest.py` removes real provider keys from the test process before any test runs and hides `op`. A failing assertion printed a live key during this work, which is why.

The first call for each key costs about 1.5 seconds once the variable is gone, measured on Stan's PC. `META_API_KEY` has no vault item, so Meta models raise `MISSING_ENV` when that variable is removed.

Verified without network calls: 61 new tests in `tests/test_secret_resolver.py` cover the order, the cache, the `op` command line, and each key reader with the variables gone. 1,869 tests under `tests/` pass. The 2 that fail are the `test_luna_limit_reaches_chat_http[True-*]` tests already listed in [tasks](docs/TASKS.md).

Verified with real calls on 2026-12-17, from a child process with every provider variable removed: OpenAI, Gemini and Claude on both routes, Groq, xAI, DeepInfra, OpenRouter, Moonshot, three embeddings, a Gemini upload, the Deep Research client and a Jev classify. All 16 succeeded with keys read from 1Password, and Meta raised `MISSING_ENV` as expected. Under one cent. The installed 3.59.1 failed the same script at the first call. Evidence: `.agent-scratch/2026-12-17-secret-resolver/live-repo.json`.

## 3.59.1 - 2026-12-15

Use 3.59.1 for OpenAI audio. In 3.59.0 a malformed message with a single audio object in place of the content list could still send the recording as text.

- The Responses route now refuses that message shape, including in tool results. It checks the converted clips against the originals in order. OpenAI calls also refuse audio supplied through `extra_body.messages` or `extra_body.input`.
- Inline audio URLs and chat audio parts now get the same format and base64 checks. The router rejects empty file IDs and conflicting sources before sending. Padding no longer counts toward the decoded size limit.
- Local MP4 and WebM clips passed in `audio=` use audio MIME types even on systems that label those extensions as video. Claude calls with `direct_sdk=False` now refuse audio before sending, as the direct route already did.
- GPT-5 reasoning summaries now reach Responses with `xhigh` effort and with either top-level summary alias. A null `extra_body.store` no longer removes the default storage opt-out. Plain OpenAI chat no longer imports the optional Responses adapter to check for audio.

All 1,807 tests under `tests/` passed on LiteLLM 1.100.1 with the `o200k_base` tokenizer preloaded and external connections blocked. The new tests capture outgoing requests, including streamed calls. No paid calls.

## 3.59.0 - 2026-12-15

Audio reaches OpenAI as audio, and the router refuses to send it any other way.

- **Fixed:** `ask_ai("gpt-6.3-astra", ..., audio=[...])` sent the clip as text. LiteLLM's chat-to-Responses conversion does not know the `input_audio` part, so it wrote the whole part into a text part, base64 included. A six-second, 576 KB WAV went out as 517,268 input tokens and billed $8.28, and the model answered that it heard nothing. The router now converts the part itself to the shape the Responses API takes, `{"type": "input_audio", "audio_url": "data:audio/wav;base64,..."}`. The same clip is now 159 input tokens and $0.0019, and the model transcribes it.
- **Changed:** audio to any OpenAI model other than `gpt-6.3-astra` raises `UNSUPPORTED_MODALITY` before a request is sent, whether it comes from `audio=` or from an `input_audio` part in list-form messages. `details["audio_models"]` lists the models that take it. Until now those calls went to OpenAI and came back as a provider error, or went out as text. The registry marks capable models with `AIModel(supports_audio_input=True)`.
- **Changed:** on OpenAI, `mp3`, `wav`, `ogg`, `m4a/mp4` and `webm` are accepted. `flac` and a web link in `audio_url` raise `INVALID_INPUT` before a request.
- **New:** three checks run before an OpenAI Responses request leaves, each raising `INVALID_INPUT` without sending. Inline audio over OpenAI's limits (50 MiB per clip after base64, 64 MiB decoded per request). A content part type the conversion does not know and would write out as text, named in `details["part_type"]`. And a built request whose audio parts do not match the audio parts in the messages, which catches a future LiteLLM change that bypasses the router's conversion.
- **Fixed:** errors the router raises while building an OpenAI request keep their own code. They used to come back as `PROVIDER_ERROR`.
- **Fixed:** on LiteLLM 1.100.1 the router failed to recognise OpenAI calls that LiteLLM moves to the Responses API by itself, such as `gpt-5.6-sol` with tools plus `reasoning_effort`, or any call with a reasoning summary. It imported a LiteLLM helper from a module that does not have it in that release, and a blanket `except` hid the error. Those calls went out without `store: false`, so OpenAI kept them for 30 days, and without reasoning replay between turns. Models registered with `use_responses_api=True` were not affected. The lookup now lives in the router, and a failed route check logs a warning. This has been wrong on that LiteLLM since 3.44.4.

Verified without network calls: 77 new tests in `tests/test_openai_audio.py` capture the outgoing request and cover the conversion, every OpenAI alias refusing audio with zero requests sent, the size limits, unknown parts, and the pre-send check with the router's conversion switched off. 16 of the 18 OpenAI Responses tests that failed on LiteLLM 1.100.1 now pass. The 2 left are `test_luna_limit_reaches_chat_http[True-*]`, a streaming chat test that reaches for the network on this LiteLLM, not caused by this release ([tasks](docs/TASKS.md)).

Verified with one real call on 2026-12-15: the six-second WAV from the bug report, on `gpt-6.3-astra` with `reasoning_effort="low"`. 159 input tokens, 15 output tokens, $0.0019, 2.7 seconds, answer "Okay, and then there's two hands going on here." Evidence: `.agent-scratch/2026-12-15-openai-audio/live-audio-result.json`. Only `wav` was sent for real; the other formats follow OpenAI's audio guide.

## 3.58.0 - 2026-12-12

A retry limit for `ask_ai`.

- **New:** `ask_ai(..., max_attempts=None)`, keyword-only. It is the total number of HTTP requests one call may send for retryable failures, counting the first, and must be an integer of at least 1; `1` turns retries off. Invalid values raise `INVALID_PARAM` before any request. It means the same as in `get_embedding` and `classify`. With `timeout=N, max_attempts=1` a call that cannot finish gives up after about N seconds.
- With `max_attempts` set, the router also takes over the retries hidden inside the provider libraries for that call. The Anthropic SDK and the OpenAI SDK inside LiteLLM each send up to 3 requests per router try, so a failing call to Claude, an OpenAI model, DeepInfra, Meta or Moonshot sent up to 9. Now the number counts every request. On Gemini, resends of a malformed answer count as attempts.
- Left at `None`, a call behaves as before on every path: 3 router tries, and the inner retries stay on.
- A Gemini stream sends one request whatever the limit. The router has never retried a failed Gemini stream request, and `max_attempts` caps requests without adding retries there ([tasks](docs/TASKS.md)).

Verified without network calls on two sets of libraries: LiteLLM 1.100.1, anthropic 1.5.0, openai 2.54.0 and google-genai 2.23.0, and a fresh install with LiteLLM 1.113.3, anthropic 2.20.0, openai 3.68.0 and google-genai 3.9.0. The new tests run the real libraries against a local server that answers 503 and count the requests that arrive. `max_attempts` of 1, 2 and 4 sends 1, 2 and 4 requests on direct Gemini, direct Claude (chat and stream), OpenAI chat, the OpenAI Responses bridge, xAI, DeepInfra, Groq, OpenRouter, a model with its own `api_base` (Meta), and Claude and Gemini through LiteLLM. Neither `max_attempts` nor `max_retries` appears in a request body. Left out, a call sends 3 requests on Gemini and xAI and 9 on Claude, OpenAI, DeepInfra and Meta, as before. The same tests failed on 3.57.3. A test fails when a provider is registered without a route in that file, because LiteLLM treats `max_retries` differently per provider: it dropped it for DeepInfra until the router named it in `allowed_openai_params`, and naming it for Claude through LiteLLM put it in the request body.

Verified with real calls on 2026-12-12 to Gemini, Claude, OpenAI, xAI, DeepInfra, Groq, OpenRouter and Moonshot. A one-word prompt with `max_attempts=1` answered on every route. A 1,500 word story with `timeout=1, max_attempts=1` failed as a timeout after 1.00 to 1.11 seconds on every non-streaming route and on the Gemini stream. With `max_attempts` left out, the same call took 9.1 seconds on Gemini, 15.5 on OpenAI and 19.4 on Claude. A Claude stream with `timeout=1` ran to the end in 23 seconds, because outside Gemini the timeout covers the wait for each chunk and that stream kept sending. Meta was not called, there is no key for it in the vault.

## 3.57.3 - 2026-12-12

`ask_ai(..., timeout=N)` works on Gemini for N under 10 seconds.

- **Fixed:** since 3.57.2 every direct Gemini call with a timeout under 10 failed with `PROVIDER_ERROR`, category `invalid_request`. The google-genai SDK sends the timeout to Google as the request deadline, and Google answers 400 `Manually set deadline 3s is too short. Minimum allowed deadline is 10s.` For N under 10 the router now sends a 10 second deadline and leaves N to its own HTTP client, which gives up after N seconds. Timeouts of 10 and above go out as before.
- **Changed:** a Gemini stream with a timeout ends with a timeout error once it has kept the caller waiting N seconds in total. The HTTP timeout only limits the gap between two chunks, so without this a stream with `timeout=1` ran until Google's 10 second deadline. Google already cut streams this way at 10 and above. Time the caller spends between chunks does not count.

The router still tries a timed-out call three times, so a call that cannot finish takes 3N plus 6 seconds of waits to fail. A `max_attempts` option for `ask_ai` is the planned fix ([tasks](docs/TASKS.md)).

Reproduced and verified with real calls to `gemini-3.5-flash-lite` on 2026-12-12. On 3.57.2, chat and stream calls with `timeout=2.5` and `timeout=9` failed in under a second, and `timeout=10` answered. On the fixed source, chat and stream answered at 2.5, 9, 10 and 30, and so did a 2.5 second call with a system message and `minimal` effort, the shape skell-e-web's routing classifier sends. A 1,500 word story as a stream stopped with a timeout after 1.08 seconds at `timeout=1` and 3.04 seconds at `timeout=3`; with no timeout it took 9.85 seconds. The same story without streaming at `timeout=1` failed as a timeout after 9.12 seconds, three attempts. One test sends a request through the installed google-genai (2.23.0) to a fake transport and checks the deadline header and the HTTP timeout, because the fix depends on the SDK keeping a deadline header it is given.

## 3.57.2 - 2026-12-12

Three fixes reported from skell-e-web.

- **Fixed:** `ask_ai(..., timeout=N)` now limits each HTTP attempt to N seconds. The router used to drop the argument on every path: the direct Gemini and Anthropic builders ignored it and the LiteLLM path filtered it out. A value that is not a finite positive number raises `INVALID_PARAM` before any request; `None` means not set. The router still retries a timeout up to three attempts, so the whole call can outlast N.
- **Fixed:** `reasoning_effort="minimal"` works on `gemini-3.5-flash-lite`. The direct Gemini path sent `thinking_budget=0`, which that model rejects with a 400. It now sends thinking level `MINIMAL` for every Gemini model that lists `minimal`. `budget_tokens=0` takes the same route. The model list was right; the request was wrong.
- **Fixed:** `classify()` reports `cost` for calls with image assets. It returned `None` while TypeSafe had no published image price. TypeSafe's [image page](https://docs.typesafe.ai/images) now says image tokens are part of `usage.input_tokens` and bill at the text input price.

Verified with real calls on 2026-12-12 against the fixed source. A 50 ms timeout failed as a timeout on direct Gemini (chat and stream), Gemini through LiteLLM, direct Anthropic, OpenAI chat and the OpenAI Responses bridge, and a 60 second timeout succeeded on all of them. `minimal` answered on `gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.6-flash`, `gemini-3-flash-preview` and `gemini-3.1-flash-lite` with no thinking tokens; a direct probe showed Google accepts thinking level `MINIMAL` on all five and rejects it on every other registered Gemini model, as the registry already says. A Jev 1.14 call with one 512x512 PNG reported 1,734 input tokens and a cost of $0.0000728, against 286 tokens without the image.

## 3.57.1 - 2026-12-12

Setting `max_attempts` now caps HTTP attempts on OpenAI and Gemini literal text embeddings. The SDK previously retried each attempt twice after a 503, so a limit of one could send three requests. Leaving the option unset preserves the existing retry behavior.

## 3.57.0 - 2026-12-12

A time limit and a retry limit for embeddings.

- **New:** `get_embedding(..., timeout=None, max_attempts=None)`, both keyword-only. `timeout` is seconds per HTTP attempt and must be a finite positive number. `max_attempts` is the total number of tries for retryable errors, counting the first, and must be an integer of at least 1; `1` turns retries off. Invalid values raise `INVALID_PARAM` before any request. With both left at `None` a call behaves as before: LiteLLM's own timeout and 3 tries with Retry-After waits of up to 120 seconds each, so one hung request could hold the caller for many minutes.
- **Fixed:** on native Gemini embedding calls (media and the default text path) LiteLLM never hands a timeout to its HTTP client and waits 300 seconds per try. When `timeout` is set, the router now gives LiteLLM an HTTP client that carries it. OpenAI models and Gemini `literal_text` calls take `timeout` directly.

Verified without network calls on LiteLLM 1.100.1: tests intercept the outgoing HTTP request and check its timeout on OpenAI, native Gemini and Gemini literal text. Verified with live calls on LiteLLM 1.106.6: a 1 ms timeout fails as a timeout in under 2 seconds on native Gemini (image) and Gemini literal text, and a 15 second timeout succeeds on both. The tests' HTTP interception does not catch the native Gemini route on 1.106.6, so two tests in `tests/test_embedding_literal_text.py` fail there, one of them older than this change.

## 3.56.0 - 2026-12-11

GPT-6.3 Astra and GPT-6.2 Astra.

- **New:** `gpt-6.3-astra`, OpenAI's flagship reasoning model, released December 11, 2026. It routes through the Responses API bridge like the earlier Astra. 1,050,000-token context (922,000 max input), 128,000 max output. `reasoning_effort` takes `low`, `medium`, `high`, `xhigh` or `max`; `none` is rejected. Price per 1M tokens is $8 input, $0.40 cache reads and $40 output. Above 272,000 input tokens the whole request bills at 2x input and cache reads and 1.5x output ([OpenAI pricing](https://developers.openai.com/api/docs/pricing)). Cache writes ($10 per 1M) are not in `AIResponse.cost`.
- **New:** `gpt-6.2-astra`, released November 17, 2026 and not registered until now. Same route, limits, efforts and prices as `gpt-6.3-astra`.
- **Not included:** OpenAI's beta persistent reasoning for GPT-6.3 Astra (`reasoning.experimental.persistent`).

Verified with real calls on 2026-12-11. Both models answered one short prompt at `low`, `medium`, `high`, `xhigh` and `max`; reasoning tokens rose from 0 at `low` to 33 at `max` on 6.3 and 45 on 6.2. Both returned a function call through the Responses bridge and streamed a reply. The reported cost matched $8 and $40 per 1M on the returned token counts.

## 3.55.0 - 2026-12-09

Muse Ember 1.1, and a fix for reasoning effort that never reached Meta or Moonshot.

- **New:** `muse-ember-1.1`, Meta's small low-cost reasoning model, released December 8, 2026. It uses the same Meta Model API route and `META_API_KEY` as the Muse Spark models. 1,048,576-token context, 524,288 max output. `reasoning_effort` takes `minimal`, `low`, `medium`, `high`, `xhigh` or `max`; Meta's default is `max` and `none` is rejected. Meta rejects `stop` and any `tool_choice` other than `auto`. Price per 1M tokens is $0.07 input, $0.002 cache reads and $0.35 output, with no long-context tier ([Meta pricing](https://dev.meta.ai/docs/pricing-rate-limits)). Meta serves it free through December 15, 2026, 11:59pm Pacific; `AIResponse.cost` reports the list price during that week.
- **Fixed:** `reasoning_effort` on Meta models (`muse-spark-*`) and Moonshot models (`kimi-k3`, `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`) was dropped from the request with no error, so every call ran at the provider's default effort (`max` on Kimi). LiteLLM has no entry for these models behind its generic `openai/` provider and strips the parameter. The router now sends it in the request body through `extra_body`. Callers that pass a lower effort to Kimi will see fewer reasoning tokens and lower cost than before.

Verified on 2026-12-09. A local capture server showed the request body without `reasoning_effort` before the fix and with it after, on LiteLLM 1.81.8 and 1.100.1. Real calls through the router on one prompt: `muse-ember-1.1` used 419 reasoning tokens at `minimal` and 1,961 at `max`; `kimi-k3.1-pro` used 157 at `low`, 267 at `high` and 751 at `max`. Meta's API returned 400 for `reasoning_effort: none`, `stop` and `tool_choice` `none`, `required` and named functions.

## 3.54.1 - 2026-12-01

- **Fixed:** declare `brotli>=1.2.0` as a dependency. With Brotli 1.0.9 installed, any Claude reply the Anthropic API sent brotli-compressed failed as `RouterError PROVIDER_ERROR` (raw cause `TypeError: process() takes no keyword arguments`), because the HTTP client in anthropic 1.5.0 passes a keyword argument that only Brotli 1.2.0 and later accept. Only non-streaming calls are affected: those with `max_tokens` at or below 21,333. Larger caps stream, and the API does not compress streamed replies.

Verified with a real call on 2026-12-01: `ask_ai("claude-haiku-5-5", ..., direct_sdk=True, max_tokens=4000)` came back `Content-Encoding: br` and decoded with Brotli 1.2.1.

## 3.54.0 - 2026-11-25

Video input for Gemini, and a fix for uploaded files that never reached the model.

- **Fixed:** `ask_ai(..., files=[GeminiFileRef])` on the direct Gemini SDK path, the default for every current Gemini model, dropped the file with no error. The converter had no branch for `file` content parts, so the model answered from the text alone. The file now reaches Gemini as a `file_data` part. The LiteLLM path (`direct_sdk=False`) was not affected.
- **New:** `ask_ai(..., video=[...])`. Each item is a local file path, a `data:video/...;base64,` URI, or a `GeminiFileRef` from `upload_file()`. A path or data URI is sent inline, up to 100 MB (`MAX_INLINE_VIDEO_BYTES`); larger sources raise `INVALID_INPUT` naming `upload_file()`. Raw URLs raise `INVALID_INPUT`. `video` is declared after `enable_caching`, so pass it by keyword.
- **Changed:** `video` or `files` with a non-Gemini model raises `RouterError("UNSUPPORTED_MODALITY")` before any request is sent.
- **Changed:** a content part the direct Gemini or direct Anthropic path cannot convert raises instead of being dropped. On Gemini, a part type other than `text`, `image_url`, `input_audio` or `file`, a non-dict entry in a content list, or a malformed data URI raises `INVALID_INPUT`. On Anthropic, a `file` part raises `UNSUPPORTED_MODALITY` and any other unknown type or non-dict entry raises `INVALID_INPUT`. The error carries `details["part_type"]`. Empty text parts are still skipped on Gemini, which rejects them. A part with the right type and a broken shape, such as an `image_url` with no URL or `input_audio` that is not base64, raises `INVALID_INPUT` where it used to raise a bare `KeyError` or `TypeError`. Message content that is not a string, a list or `None` raises `INVALID_INPUT`.
- **Fixed:** three more places on the direct paths lost content with no error. A system message given as a list of text parts was ignored on Gemini and Anthropic; its text now becomes the system prompt, and Anthropic keeps caller `cache_control` markers on it. An Anthropic assistant turn with `tool_calls` and list-form content lost its text. A system message with non-text parts raises `INVALID_INPUT`.
- **Changed:** `upload_file()` waits until Gemini has finished processing the upload, up to `ready_timeout` seconds (default 300), and raises `UPLOAD_ERROR` if processing fails, times out, or the status check fails three times in a row; `details["uri"]` carries the uploaded file's URI. A 65 KB clip took about 3 seconds. Gemini answered a prompt that referenced a still-processing clip but reported no prompt token count, so `AIResponse.cost` came back `None`. Pass `wait_until_ready=False` for the old behavior.
- **Fixed:** an `image_url` part holding an http(s) URL was always labeled `image/jpeg` on the direct Gemini path. The type now comes from the URL's extension (`.png`, `.webp`, `.heic` and so on), with JPEG as the fallback.

Verified with real calls on 2026-11-25: the same clip and prompt returned `NO VIDEO` on 3.53.0 and both on-screen numbers on 3.54.0, through `files=` and `video=`, on the direct and LiteLLM paths, on `gemini-3.5-flash-lite` and `gemini-4-neon`. A `.mov` clip (`video/quicktime`) and inline clips of 32, 70 and 88 MB also went through.

## 3.53.0 - 2026-11-21

`classify()` accepts the versioned id `jev-1.14.0`, so callers can pin Jev 1.14 instead of following `jev-latest`. `jev` and `jev-1.13.0` still resolve to `jev-1.13.0`, and `jev-latest` still goes to TypeSafe as the alias. Price and token limits match 1.13 per [TypeSafe's model table](https://docs.typesafe.ai/models). Other Jev ids, such as `jev-1.14` or `jev-preview`, are still rejected with `INVALID_MODEL` before any request is sent; a new Jev version needs its own entry in `CLASSIFICATION_MODEL_CONFIG`.

`resolve_classification_alias(...).question_types` now follows TypeSafe's table: `box` is listed for `jev-1.14.0` and `jev-latest` only. It used to be listed for `jev` and `jev-1.13.0` as well, which reject box questions. The field is descriptive and the router does not enforce it, so request behavior is unchanged.

## 3.52.0 - 2026-11-18

Add `gemini-4-neon` (released 2026-11-18), the Gemini 4 model Google places between `gemini-4-hydrogen` and `gemini-4-carbon`. Paid tier only. Direct Gemini SDK, 1M context, 65,536 max output, $3/$15/$0.15 per 1M tokens, flat, with no introductory price. It accepts thinking level `low`/`medium`/`high`/`xhigh` and defaults to `high`; `minimal` is rejected. Google ignores `temperature`, `top_p` and `top_k` for this model.

## 3.51.0 - 2026-11-17

Three follow-ups to 3.50.1 on the direct Gemini path.

- Finish reason `MALFORMED_FUNCTION_CALL` ("The function call generated by the model is invalid") now gets the same handling as `MALFORMED_RESPONSE`: resend up to 3 attempts, restart a stream that has delivered nothing, otherwise raise `RouterError("PROVIDER_ERROR")` with `details["category"] == "malformed_response"` and the finish reason in `details["finish_reason"]`. Callers no longer receive `finish_reason == "MALFORMED_FUNCTION_CALL"` with empty content.
- `AIResponse.cost` now includes attempts the router discarded for a malformed finish reason, priced from the usage Gemini reported for them. Token counts still describe the returned answer only. Each discarded attempt is listed under `provider_specific_fields["discarded_attempts"]` with its finish reason, token counts and cost. Streams return raw SDK chunks, so a restarted stream's discarded usage is not reported.
- `reasoning_effort="xhigh"` with `direct_sdk=False` on a Gemini model raises `INVALID_PARAM` naming the cause. LiteLLM cannot send that level and used to fail with "Provider connection failed".

## 3.50.1 - 2026-11-17

Handle Gemini finish reason `MALFORMED_RESPONSE` ("Finished due to malformed response" in Google's API reference), first seen on `gemini-4-hydrogen`. The direct Gemini path used to return whatever text arrived as a normal answer.

- Non-streaming calls resend the request, sharing the existing limit of 3 attempts with transient errors. If the last attempt is still malformed, `ask_ai` raises `RouterError("PROVIDER_ERROR")` with `details["category"] == "malformed_response"`, plus `finish_reason`, `attempts` and `partial_output`.
- Streaming calls restart the stream when Gemini reports the fault before any text or tool call reached the caller. After output has been delivered, iteration ends with the same error and `partial_output` set to `True`, so the caller knows the text is incomplete. The malformed chunk is never yielded.
- Usage and cost on the returned response cover the final attempt only. Google may bill the discarded attempts.

## 3.50.0 - 2026-11-17

Add `gemini-4-hydrogen` (released 2026-11-12), the fast Gemini 4 model and Google's upgrade path from `gemini-3.8-flash`. Direct Gemini SDK, 1M context, 65,536 max output, $1.50/$7.50/$0.075 per 1M tokens with no launch discount. It accepts thinking level `low`/`medium`/`high`/`xhigh` and defaults to `high`; `minimal` is rejected.

Gemini models that declare `xhigh` now send it to Google as thinking level `XHIGH`. Before this release the Gemini path turned thinking off for any effort other than `low`, `medium` or `high`. A declared effort with no Gemini thinking level now raises `INVALID_PARAM`.

## 3.49.0 - 2026-11-10

Add `gemini-4-carbon`, Google's strongest Gemini 4 reasoning model, now stable on the paid tier. Same API surface and launch pricing as `gemini-4-argon`: direct Gemini SDK, thinking level `low`/`medium`/`high`, 1M context, 65,536 max output, $2/$10/$0.10 per 1M tokens through 2026-11-30, doubling on 2026-12-01.

## 3.48.0 - 2026-11-09

Add `claude-fable-5-2` (released 2026-11-09). Same API surface as Fable 5.1: adaptive thinking always on, effort `low` through `max`, no sampling parameters, forced tool use coerced to `auto`. 1M context, 128k max output. Priced at $8/$40 per 1M tokens with $0.20 cache reads, 20% below Fable 5.1.

## 3.46.0 - 2026-11-07

Add public `classify(..., max_attempts=3)` control. Callers that manage retries can select one HTTP attempt; other callers retain the existing three-attempt policy. Concurrent calls have independent retry policies.

Earlier releases are described in the version notes in [README.md](README.md).

## 3.47.0 - 2026-11-07

Route `gemini-2.5-pro` to `gemini-3.8-flash` and `gemini-2.5-flash` to `gemini-3.5-flash-lite`, including provider-prefixed aliases. Existing callers now use the successors' parameter rules, direct SDK, response model names and prices ahead of Google's December 1 redirect. `gemini-2.5-flash-lite` stays unchanged.

## 3.45.1 - 2026-11-06

Preserve every OpenAI reasoning item when a Responses result contains several items before assistant text. The router now calls `litellm.responses` for OpenAI Responses routes and captures reasoning before chat normalization; the old chat bridge could retain only the last item. Collected streams use the same capture path. The adapter also preserves cutoff and refusal metadata and handles system-only and JSON-mode input. Only the OpenAI transport can create OpenAI-tagged reasoning state. Anthropic signed blocks and Gemini tool signatures keep their existing paths. Review and verification are recorded in skell-e-agent's `docs/reasoning-state-review-2026-11-06.md`.

## 3.45.0 - 2026-11-06

Reasoning-state channel (audit findings R3 and A2). `AIResponse.reasoning_state` carries the provider-opaque reasoning a model expects back on its next turn, in the order it was returned: Claude's signed `thinking` and `redacted_thinking` blocks from the direct Anthropic path, and OpenAI's `reasoning` items (id, `encrypted_content`, summary) from LiteLLM's Responses bridge. Put the list back on the assistant message as `"reasoning_state"` and each converter replays only its own provider's entries: the Anthropic converter emits the blocks first in the assistant content, before text and `tool_use`; the LiteLLM path turns OpenAI entries into LiteLLM `reasoning_items`, which its bridge places right before the turn's `function_call` items, and strips the key on plain chat/completions and for other providers. Every OpenAI request that reaches `/v1/responses` now also asks for `include: ["reasoning.encrypted_content"]` next to `store: false`, since that blob is the only way to resume reasoning without stored state. Gemini's per-call `thought_signature` stays on `tool_calls` as before. Live: Anthropic and OpenAI both accept the replay (200); Opus 4.6 stops re-thinking after each tool result, Haiku 4.5 is unchanged because that model strips prior thinking itself. Tests: `tests/test_reasoning_state.py`. Transcripts that keep the state grow by a few KB per step.

## 3.44.4 - 2026-11-06

Apply the `store: false` default when current LiteLLM routes a reasoning-summary request to OpenAI Responses without tools. Route detection now forwards both summary aliases to LiteLLM's own check when supported, while retaining compatibility with older versions. Explicit caller storage settings still win.

## 3.44.3 - 2026-11-06

Send `store: false` on every OpenAI request that reaches the Responses API: the GPT-6 aliases, and gpt-5.4+ calls with tools plus a reasoning effort, which LiteLLM bridges there on its own. OpenAI's Responses API defaults to `store: true` and keeps each request and response for 30 days, and the router never reuses them through `previous_response_id`, so nothing was gained by storing them (audit finding R3). LiteLLM 1.83 drops a top-level `store` before building the request, so the router sends it through `extra_body`. A caller's own `store=True`, top-level or in `extra_body`, still wins. Chat Completions requests and other providers are unchanged.

## 3.44.2 - 2026-11-06

Install LiteLLM's MCP extra. LiteLLM 1.108.2 imports its MCP catalog during ordinary completion calls, so the base package alone fails before reaching the provider. Preserve native refusal text from newer LiteLLM and keep caller-requested Gemini image/caption embeddings grouped when its newer adapter expects nested input. Fresh-install tests cover both SDK generations, including valid field aliases and Responses text joining.

## 3.44.1 - 2026-11-06

Review fixes for 3.44.0:

- Keep alternative completion candidates separate, so tool calls from different answers cannot execute together. Merge all text and tool calls only for LiteLLM's Responses API output.
- Forward Anthropic cache-write token counts on the LiteLLM route as well as the direct route.
- Preserve Gemini prompt-level safety blocks when there are no candidates, so the agent stops instead of retrying the blocked request.

## 3.44.0

Fixes from the 2026-11-06 provider-integration audit.

- G1, G10: direct Gemini sends assistant `tool_calls` as `functionCall` parts with their ids, and consecutive tool messages as one user turn of `functionResponse` parts (`{"output": text}`, matching id and name). Empty text is never sent as a part, and an all-empty conversation raises `INVALID_PARAM`.
- G2: direct Gemini keeps Gemini's own `function_call.id` and mints `call_<hex>` only when it is missing.
- G3: direct Gemini returns each function call's `thoughtSignature` as base64 `tool_calls[i]["thought_signature"]` and replays it as bytes on the same `functionCall` part. A model turn whose first call has none gets `skip_thought_signature_validator`, so Gemini 3 tool loops no longer 400 on request 2. The Anthropic and LiteLLM paths ignore the key.
- G4 (router half): direct Gemini `finish_reason` is the bare value (`"MAX_TOKENS"`, `"SAFETY"`), not `"FinishReason.MAX_TOKENS"`.
- G9 / P5: `gemini-2.5-flash` maps `reasoning_effort` to `thinking_budget`. A Gemini model that declares neither `reasoning_effort` nor `budget_tokens` never gets `thinking_level`.
- R1: on the LiteLLM path, tool calls in a later `choices` entry (LiteLLM's Responses API bridge splits text and calls) are merged into the response instead of dropped.
- E1: Retry-After is read from `httpx.Headers`, so the LiteLLM path honors it and skips retries when it exceeds 120 seconds.
- E3: Anthropic 529 `OverloadedError` retries like a 500.
- E10: `AIResponse.cache_read_tokens` and `AIResponse.cache_write_tokens` are filled on the Anthropic, Gemini and LiteLLM paths (write is Anthropic only).
- E11: Anthropic 1-hour cache writes cost 2x input and 5-minute writes 1.25x, from `usage.cache_creation`. Without that breakdown all writes cost 1.25x.
- E12: `claude-haiku-5-5` costs $0.50/$2.50 per million tokens for the whole request when the prompt exceeds 100k tokens.
- A3 / P8: Anthropic budget-thinking requests with a forced `tool_choice` fall back to `auto` with a logged warning instead of returning HTTP 400.
