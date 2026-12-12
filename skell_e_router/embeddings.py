"""Embedding-model support for skell-e-router. Pure LiteLLM under the hood."""

import math
import os
import time
import mimetypes
from typing import Any, Literal, overload

import litellm
from tenacity import retry, retry_if_exception, stop_after_attempt

from .model_config import EmbeddingModel, resolve_embedding_alias
from .response import EmbeddingResponse, GeminiFileRef
from .utils import (
    RouterError,
    _check_provider_key,
    _resolve_api_key,
    provider_error,
    _encode_to_data_uri,
    _is_retryable_exception,
    _retry_after_wait,
)


Modality = Literal["text", "image", "audio", "video", "pdf"]


class _NoSDKRetries(int):
    """LiteLLM 1.106.6 selects max_retries or DEFAULT_MAX_RETRIES.

    Keep zero through that truth check. The OpenAI SDK counts retries
    numerically. This avoids changing global defaults for concurrent calls.
    """

    def __bool__(self) -> bool:
        return True


def _modality_from_mime(mime: str | None) -> Modality:
    """Map a MIME type string to a Modality. Unknown / None → 'text'."""
    if not mime:
        return "text"
    mime = mime.lower()
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("audio/"):
        return "audio"
    if mime.startswith("video/"):
        return "video"
    if mime == "application/pdf":
        return "pdf"
    return "text"


def _classify_input_part(part: str) -> Modality:
    """Classify a single string part by its inferred modality.

    Rules:
        - data:image/* | data:audio/* | data:video/* | data:application/pdf -> that modality
        - http(s):// or gs:// with a known media extension -> modality from extension
        - local file that exists on disk -> modality from mimetypes.guess_type
        - everything else (including non-existent paths) -> text
    """
    # 1. data: URIs
    if part.startswith("data:"):
        mime = part.removeprefix("data:").split(";", 1)[0]
        return _modality_from_mime(mime)

    # 2. URLs and gs:// — guess_type only inspects the trailing extension,
    # so it works equally for gs:// despite stdlib not documenting that.
    if part.startswith(("http://", "https://", "gs://")):
        guessed, _ = mimetypes.guess_type(part)
        return _modality_from_mime(guessed)

    # 3. Existing local file
    if os.path.isfile(part):
        guessed, _ = mimetypes.guess_type(part)
        return _modality_from_mime(guessed)

    # 4. Anything else — including path-like strings that don't exist
    return "text"


def _convert_part(part) -> tuple[str | dict, Modality]:
    """Convert a single part to its LiteLLM representation and infer its modality.

    Returns:
        (normalized_value, modality) where normalized_value is either a string
        (plain text, data URI, or http/gs URL) or a dict (for GeminiFileRef).
    """
    if isinstance(part, GeminiFileRef):
        modality = _modality_from_mime(part.mime_type)
        return (
            {"file_data": {"file_uri": part.uri, "mime_type": part.mime_type}},
            modality,
        )

    if isinstance(part, str):
        # If it's a real file path, encode to data URI and use the encoded form
        # for both downstream transport AND modality classification.
        if os.path.isfile(part):
            data_uri = _encode_to_data_uri(part)
            return data_uri, _classify_input_part(data_uri)
        # Otherwise pass through as-is; modality classification handles
        # data URIs / URLs / plain text.
        return part, _classify_input_part(part)

    raise RouterError(
        code="INVALID_INPUT",
        message=f"Embedding input part must be str or GeminiFileRef, got {type(part).__name__}",
    )


def _normalize_input(
    input,
    model: EmbeddingModel,
    *,
    literal_text: bool = False,
) -> tuple[list, bool]:
    """Normalize the user's `input` argument to the LiteLLM-expected list shape.

    Returns:
        (normalized, was_str) — `normalized` is a list[str | dict] ready for
        litellm.embedding(input=...). `was_str` is True iff the caller passed
        a single string (used for unwrapping the return type).

    Older LiteLLM Gemini handlers route flat lists to two endpoints based on
    content: all-text → batchEmbedContents (N embeddings); any media element
    → embedContent (one fused embedding). Nested lists are NOT supported by
    either path, so an aggregation request like ``[["caption", "img"]]`` is
    flattened here into a flat multimodal list ``["caption", "data:image..."]``
    here. get_embedding restores the group for newer nested-input adapters.

    Raises:
        RouterError("INVALID_INPUT") for: wrong top-level type, invalid part
        type, modality not supported by the model, aggregation on a non-
        aggregating model, or shapes LiteLLM cannot handle in one call
        (mixing aggregation with batch, multiple aggregates in one call).
    """
    was_str = isinstance(input, str)
    if was_str:
        items = [input]
    elif isinstance(input, list):
        items = input
    else:
        raise RouterError(
            code="INVALID_INPUT",
            message=(
                f"Embedding `input` must be a string or a list, "
                f"got {type(input).__name__}"
            ),
        )

    # Untrusted text must never reach file detection or media classification.
    if literal_text:
        if not items or not all(isinstance(item, str) for item in items):
            raise RouterError(
                code="INVALID_INPUT",
                message="literal_text requires a string or a non-empty flat list of strings",
            )
        return list(items), was_str

    aggregate_count = sum(1 for item in items if isinstance(item, list))
    has_aggregation = aggregate_count > 0

    # LiteLLM can't combine aggregation with batch, or do multiple aggregates,
    # in a single call. Reject early with a clear message.
    if has_aggregation and len(items) > 1:
        raise RouterError(
            code="INVALID_INPUT",
            message=(
                "Cannot mix aggregation with batch in one call. "
                "Pass a single nested list for one aggregated embedding, "
                "or a flat list of strings for batch."
            ),
        )

    seen_modalities: set[str] = set()
    normalized: list = []

    if has_aggregation:
        # Single nested list → flatten its parts to top level so LiteLLM's
        # multimodal detector picks up the data URIs.
        for part in items[0]:
            value, modality = _convert_part(part)
            seen_modalities.add(modality)
            normalized.append(value)
    else:
        for item in items:
            value, modality = _convert_part(item)
            seen_modalities.add(modality)
            normalized.append(value)

    # Capability check: every observed modality must be in supported_inputs.
    unsupported = seen_modalities - model.supported_inputs
    if unsupported:
        bad = sorted(unsupported)
        raise RouterError(
            code="INVALID_INPUT",
            message=(
                f"Model '{model.name}' does not support {bad} inputs "
                f"(supports: {sorted(model.supported_inputs)})"
            ),
        )

    # Aggregation requires explicit model support.
    if has_aggregation and not model.supports_aggregation:
        raise RouterError(
            code="INVALID_INPUT",
            message=(
                f"Model '{model.name}' does not support aggregation; "
                f"flatten the list for batch embeddings"
            ),
        )

    return normalized, was_str


@retry(
    retry=retry_if_exception(_is_retryable_exception),
    wait=_retry_after_wait,
    stop=stop_after_attempt(3),
    reraise=True,
)
def _perform_embedding(
    model_name: str,
    input: list,
    api_key: str | None = None,
    **kwargs,
):
    """Call litellm.embedding() with retry + Retry-After backoff."""
    embedding_kwargs = dict(model=model_name, input=input, **kwargs)
    if api_key:
        embedding_kwargs["api_key"] = api_key
    request_start = time.perf_counter()
    response = litellm.embedding(**embedding_kwargs)
    request_duration = time.perf_counter() - request_start
    return response, request_duration


def _build_embedding_response(
    response,
    embedding_model: EmbeddingModel,
    request_duration_s: float | None,
    total_duration_s: float | None,
) -> EmbeddingResponse:
    """Convert a LiteLLM embedding response into our EmbeddingResponse dataclass."""
    # Sort by `index` defensively — providers should return in order, but
    # protect against any reordering.
    def response_index(entry):
        position, datum = entry
        index = datum.get("index") if isinstance(datum, dict) else datum.index
        # Google's OpenAI-compatible endpoint omits the zero index. Keep the
        # provider's position for unindexed results; honor explicit indices.
        return position if index is None else index

    data = [datum for _, datum in sorted(enumerate(response.data), key=response_index)]
    embeddings = [
        d["embedding"] if isinstance(d, dict) else d.embedding
        for d in data
    ]

    usage = getattr(response, "usage", None)
    try:
        cost = litellm.completion_cost(completion_response=response)
    except Exception:
        cost = None

    model_name = getattr(response, "model", None) or embedding_model.name
    dimensions = len(embeddings[0]) if embeddings else 0

    return EmbeddingResponse(
        embeddings=embeddings,
        model=model_name,
        dimensions=dimensions,
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        total_tokens=getattr(usage, "total_tokens", None),
        cost=cost,
        duration_seconds=request_duration_s,
        total_duration_seconds=total_duration_s,
        raw_response=response,
    )


def _validate_dimensions(dimensions: int | None, model: EmbeddingModel) -> None:
    if dimensions is None:
        return
    # Reject bools too — bool is a subclass of int but `dimensions=True` is nonsense.
    if not isinstance(dimensions, int) or isinstance(dimensions, bool):
        raise RouterError(
            code="INVALID_PARAM",
            message=f"`dimensions` must be int or None, got {type(dimensions).__name__}",
        )
    if dimensions < 1 or dimensions > model.max_dimensions:
        raise RouterError(
            code="INVALID_PARAM",
            message=(
                f"`dimensions={dimensions}` out of range for '{model.name}'. "
                f"Allowed: 1..{model.max_dimensions}. "
                f"Recommended: {list(model.recommended_dimensions)}"
            ),
        )


@overload
def get_embedding(
    model: str,
    input: str,
    *,
    literal_text: bool = False,
    dimensions: int | None = None,
    config: dict | None = None,
    rich_response: Literal[False] = False,
    verbosity: str = "none",
    timeout: float | None = None,
    max_attempts: int | None = None,
) -> list[float]: ...


@overload
def get_embedding(
    model: str,
    input: list,
    *,
    literal_text: bool = False,
    dimensions: int | None = None,
    config: dict | None = None,
    rich_response: Literal[False] = False,
    verbosity: str = "none",
    timeout: float | None = None,
    max_attempts: int | None = None,
) -> list[list[float]]: ...


@overload
def get_embedding(
    model: str,
    input,
    *,
    literal_text: bool = False,
    dimensions: int | None = None,
    config: dict | None = None,
    rich_response: Literal[True],
    verbosity: str = "none",
    timeout: float | None = None,
    max_attempts: int | None = None,
) -> EmbeddingResponse: ...


def get_embedding(
    model: str,
    input,
    *,
    literal_text: bool = False,
    dimensions: int | None = None,
    config: dict | None = None,
    rich_response: bool = False,
    verbosity: str = "none",
    timeout: float | None = None,
    max_attempts: int | None = None,
):
    """Compute embeddings via LiteLLM.

    Args:
        model: Alias from EMBEDDING_MODEL_CONFIG (e.g., "openai-embedding-3-large",
            "openai-embedding-3-small", "gemini-embedding-2") or a full LiteLLM
            model name.
        input: One of:
            - ``str`` — single text. Returns one embedding as ``list[float]``.
            - ``list[str]`` — flat batch. Returns ``list[list[float]]`` with one
              embedding per element.
            - ``[[part, part, ...]]`` — single nested list = aggregation. All
              inner parts are fused into one embedding (Gemini only). Each
              part may be a text string, a ``data:`` URI, an http(s) URL, a
              ``gs://`` URI, a local file path (encoded to a data URI), or a
              ``GeminiFileRef``. Returns ``list[list[float]]`` of length 1.

            Mixing aggregation with batch (``[["a","b"], "c"]``) or doing
            multiple aggregations in one call (``[["a","b"], ["c","d"]]``) is
            not supported and raises ``RouterError("INVALID_INPUT")``. To embed
            multiple multimodal items, call this function once per item.
        literal_text: Treat a string or flat string batch as exact text, without
            filesystem probes or URL/media interpretation. Use for untrusted
            search queries and transcripts. Gemini uses Google's OpenAI-compatible
            text endpoint through LiteLLM; explicit media inputs use the default path.
        dimensions: Optional output dimension count, ``1 ≤ dimensions ≤
            model.max_dimensions``. The provider truncates and (for Gemini and
            OpenAI text-embedding-3) renormalizes.
        config: Optional dict of API keys (overrides env vars), e.g.
            ``{"openai_api_key": "sk-..."}``.
        rich_response: If True, return the full ``EmbeddingResponse`` (model,
            dimensions, token usage, cost, timing, raw response).
        verbosity: ``"none" | "response" | "info" | "debug"``.
        timeout: Seconds LiteLLM waits for each HTTP attempt, a positive
            finite number. ``None`` keeps LiteLLM's default: 600 seconds,
            or 300 on the native Gemini route.
            Retries can make the whole call take longer than this.
        max_attempts: Total tries, including the first, for retryable errors
            (429 without quota exhaustion, 5xx, timeouts, connection errors).
            ``None`` keeps three router tries plus any SDK retries.
            ``1`` means no retry. Waits
            between tries follow Retry-After, up to 120 seconds each.

    Returns:
        - ``rich_response=True`` → ``EmbeddingResponse``.
        - input was ``str`` → ``list[float]`` (flat).
        - input was list → ``list[list[float]]`` (one embedding per top-level
          element; aggregation collapses to length 1).

    Raises:
        RouterError: codes ``INVALID_MODEL``, ``MISSING_ENV``, ``INVALID_INPUT``,
        ``INVALID_PARAM``, or ``PROVIDER_ERROR``.
    """
    verbosity = (verbosity or "none").lower()
    if verbosity not in ("none", "response", "info", "debug"):
        print(f"WARNING: Invalid verbosity '{verbosity}'. Must be 'none', 'response', 'info', or 'debug'.\nSetting to 'response'.")
        verbosity = "response"

    embedding_model = resolve_embedding_alias(model)
    _check_provider_key(embedding_model, config, verbosity)

    if not isinstance(literal_text, bool):
        raise RouterError(code="INVALID_PARAM", message="literal_text must be a bool")
    if timeout is not None and (type(timeout) not in (int, float)
                                or not math.isfinite(timeout) or timeout <= 0):
        raise RouterError(code="INVALID_PARAM", message="timeout must be a finite positive number or None")
    if max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1):
        raise RouterError(code="INVALID_PARAM", message="max_attempts must be a positive integer or None")
    normalized, was_str = _normalize_input(input, embedding_model, literal_text=literal_text)
    _validate_dimensions(dimensions, embedding_model)

    if (embedding_model.provider == "gemini" and not literal_text
            and isinstance(input, list) and input and isinstance(input[0], list)):
        # New LiteLLM's GeminiEmbeddingInput parser treats flat media as a
        # batch and nested media as one combined embedding. Older adapters
        # require the flattened input produced by our normalizer.
        from litellm.llms.vertex_ai.gemini_embeddings import batch_embed_content_transformation
        if hasattr(batch_embed_content_transformation, "GeminiEmbeddingInput"):
            normalized = [normalized]

    api_key = _resolve_api_key(embedding_model, config)

    extra_kwargs = {}
    transport_model = embedding_model.name
    if literal_text and embedding_model.provider == "gemini":
        # LiteLLM's native Gemini adapter reinterprets data:, gs:// and files/
        # strings as media and fuses the batch. Google's OpenAI-compatible text
        # endpoint preserves strings and cardinality, without adapter overrides.
        transport_model = "openai/" + embedding_model.name.split("/", 1)[1]
        extra_kwargs["api_base"] = "https://generativelanguage.googleapis.com/v1beta/openai/"
        # Do not let the OpenAI adapter fall back to an OpenAI credential.
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RouterError(code="MISSING_ENV", message="Gemini API key is required for literal text embeddings")
        extra_kwargs["allowed_openai_params"] = ["dimensions"]
    if dimensions is not None:
        extra_kwargs["dimensions"] = dimensions
    gemini_client = None
    if timeout is not None:
        extra_kwargs["timeout"] = timeout
        if embedding_model.provider == "gemini" and not literal_text:
            # LiteLLM's native Gemini embedding route does not pass `timeout`
            # on to its HTTP client and waits 300 seconds per try. Hand it a
            # client that carries our timeout instead.
            import httpx
            from litellm.llms.custom_httpx.http_handler import HTTPHandler
            gemini_client = HTTPHandler(timeout=httpx.Timeout(timeout))
            extra_kwargs["client"] = gemini_client

    perform = _perform_embedding
    if max_attempts is not None:
        if embedding_model.provider == "openai" or (embedding_model.provider == "gemini" and literal_text):
            extra_kwargs["max_retries"] = _NoSDKRetries(0)
        # Same retry predicate, wait and reraise as the decorator; only the
        # attempt count changes, and only for this call.
        perform = _perform_embedding.retry_with(stop=stop_after_attempt(max_attempts))

    if verbosity != "none":
        n = len(normalized)
        print(f"\nEMBEDDING ({embedding_model.name}) — {n} input(s)...\n")
    if verbosity == "debug":
        print(f"INPUT: {normalized}")
        print(f"KWARGS: {extra_kwargs}")

    try:
        start_time = time.perf_counter()
        response, request_duration_s = perform(
            model_name=transport_model,
            input=normalized,
            api_key=api_key,
            **extra_kwargs,
        )
        total_duration_s = time.perf_counter() - start_time
    except Exception as e:
        error = provider_error(e, RouterError, details={
            "provider": embedding_model.provider, "model": embedding_model.name})
    else:
        error = None
    finally:
        if gemini_client is not None:
            gemini_client.close()
    if error is not None:
        if verbosity != "none":
            print(f"ERROR calling {embedding_model.name}: {error.message}")
        raise error from None

    embedding_response = _build_embedding_response(
        response=response,
        embedding_model=embedding_model,
        request_duration_s=request_duration_s,
        total_duration_s=total_duration_s,
    )

    if verbosity in ("info", "debug"):
        print(
            f"  model={embedding_response.model} "
            f"dim={embedding_response.dimensions} "
            f"prompt_tokens={embedding_response.prompt_tokens} "
            f"cost={embedding_response.cost} "
            f"duration={total_duration_s:.3f}s"
        )

    if rich_response:
        return embedding_response

    if was_str:
        return embedding_response.embeddings[0]
    return embedding_response.embeddings
