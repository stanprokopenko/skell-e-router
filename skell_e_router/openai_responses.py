"""OpenAI Responses transport retaining reasoning before chat normalization."""

import base64
import inspect
import threading
from copy import deepcopy
from types import SimpleNamespace

import litellm
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.responses.utils import ResponseAPILoggingUtils

from .model_config import MODEL_CONFIG
from .utils import RouterError, audio_parts, _AUDIO_MIME_TO_FORMAT


# OpenAI's limits for audio in a Responses request: one inline data URL
# (prefix and base64 included), and the decoded audio of the whole request.
MAX_INLINE_AUDIO_URL_BYTES = 50 * 1024 * 1024
MAX_REQUEST_AUDIO_BYTES = 64 * 1024 * 1024

# Chat-completions `input_audio.format` to the media type of the data URL the
# Responses API takes. flac is absent: OpenAI does not list it.
_AUDIO_FORMAT_TO_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "mp4": "audio/mp4",
    "webm": "audio/webm",
    "ogg": "audio/ogg",
}

# Content part types LiteLLM's chat-to-Responses conversion handles itself.
# It turns every other type into text by calling str() on the whole part.
_BRIDGE_PART_TYPES = frozenset({
    "text", "image_url", "image", "file", "tool_reference", "input_text", "input_image",
    "output_text", "refusal", "input_file", "computer_screenshot", "summary_text",
})


def responses_audio_part(part: dict) -> dict:
    """Responses API audio part for a chat-completions ``input_audio`` part.

    Chat completions nests base64 and a short format name under ``input_audio``;
    Responses takes ``{"type": "input_audio", "audio_url": "data:<mime>;base64,..."}``.
    A part that already has ``audio_url`` or ``file_id`` is returned unchanged.
    """
    if sum(key in part for key in ("audio_url", "file_id", "input_audio")) != 1:
        raise RouterError(code="INVALID_INPUT", message="Supply exactly one audio source per input_audio part.")
    if "file_id" in part:
        if not isinstance(part["file_id"], str) or not part["file_id"].strip():
            raise RouterError(code="INVALID_INPUT", message="Audio file_id must be a nonempty string.")
        return part
    if "audio_url" in part:
        url = part["audio_url"]
        comma = url.find(",") if isinstance(url, str) else -1
        header = url[:comma] if comma > 0 else ""
        mime = header.removeprefix("data:").split(";", 1)[0].lower()
        if (not header.startswith("data:") or not header.lower().endswith(";base64")
                or _AUDIO_MIME_TO_FORMAT.get(mime) not in _AUDIO_FORMAT_TO_MIME
                or comma + 1 == len(url)):
            raise RouterError(
                code="INVALID_INPUT",
                message="Use a base64 audio data URL in a supported OpenAI format or an uploaded file_id.",
                details={"part_type": "input_audio"},
            )
        return part
    inner = part.get("input_audio")
    data = inner.get("data") if isinstance(inner, dict) else None
    audio_format = inner.get("format") if isinstance(inner, dict) else None
    if not isinstance(data, str) or not data:
        raise RouterError(
            code="INVALID_INPUT",
            message="An 'input_audio' content part needs base64 audio in input_audio.data.",
            details={"part_type": "input_audio"},
        )
    mime = _AUDIO_FORMAT_TO_MIME.get(audio_format) if isinstance(audio_format, str) else None
    if mime is None:
        raise RouterError(
            code="INVALID_INPUT",
            message=(f"OpenAI does not take {audio_format!r} audio. "
                     f"Supported: {sorted(_AUDIO_FORMAT_TO_MIME)}."),
            details={"part_type": "input_audio", "format": audio_format},
        )
    return {"type": "input_audio", "audio_url": f"data:{mime};base64,{data}"}


def check_audio_size(parts: list[dict]) -> None:
    """Raise before sending when inline audio is over OpenAI's limits."""
    total = 0
    for part in parts:
        url = responses_audio_part(part).get("audio_url")
        if not isinstance(url, str):
            continue  # an uploaded file_id carries no bytes in the request
        if len(url) <= MAX_INLINE_AUDIO_URL_BYTES:
            try:
                decoded = len(base64.b64decode(url.partition(",")[2], validate=True))
            except ValueError:
                raise RouterError(code="INVALID_INPUT", message="Audio data is not valid base64.") from None
        else:
            # Don't allocate another copy of an oversized clip to report its size.
            decoded = (len(url) - url.index(",") - 1) * 3 // 4
        total += decoded
        if len(url) > MAX_INLINE_AUDIO_URL_BYTES or total > MAX_REQUEST_AUDIO_BYTES:
            raise RouterError(
                code="INVALID_INPUT",
                message=("Audio is over OpenAI's limit: 50 MiB per inline clip after base64 "
                         "encoding, 64 MiB of decoded audio per request. Send a shorter or "
                         "compressed clip."),
                details={"clip_bytes": decoded, "request_audio_bytes": total},
            )


def _check_part_shape(item) -> None:
    """Refuse a content part neither LiteLLM nor OpenAI can read."""
    if isinstance(item, dict):
        part_type = item.get("type")
        if part_type is not None and not isinstance(part_type, str):
            raise RouterError(code="INVALID_INPUT", message="Content part type must be a string.")
    elif not isinstance(item, str):
        raise RouterError(code="INVALID_INPUT", message="Expected text or a content part dictionary.")


class _ResponsesHandler(LiteLLMResponsesTransformationHandler):
    """LiteLLM's conversion, minus its fallback of sending unknown parts as text.

    An override of a LiteLLM method takes ``*args, **kwargs`` and passes both
    to ``super()``. LiteLLM adds parameters to these between releases
    (``drop_params`` in 1.106.0, ``target_trims_breakpoints`` later) and
    passes them on every call.
    """

    def _convert_content_to_responses_format(self, content, role, *args, **kwargs):
        if not isinstance(content, list):
            return super()._convert_content_to_responses_format(content, role, *args, **kwargs)
        result = []
        for item in content:
            _check_part_shape(item)
            if isinstance(item, dict):
                part_type = item.get("type")
                if part_type == "input_audio":
                    result.append(responses_audio_part(item))
                    continue
                # A part with its own text is sent as that text. Any other
                # unknown part would go out as the repr of the whole dict,
                # base64 payload included, billed as text.
                if part_type not in _BRIDGE_PART_TYPES and not isinstance(item.get("text"), str):
                    raise RouterError(
                        code="INVALID_INPUT",
                        message=(f"Content part type {part_type!r} cannot be sent through "
                                 "OpenAI's Responses API."),
                        details={"part_type": part_type},
                    )
            result.extend(super()._convert_content_to_responses_format([item], role, *args, **kwargs))
        return result


# Held from the write to LiteLLM's model list until the request built on it is checked.
_audio_listing_lock = threading.Lock()


def _litellm_lists_audio(name: str) -> bool:
    try:
        return bool(litellm.supports_audio_input(model=name, custom_llm_provider="openai"))
    except Exception:
        return False


# LiteLLM writes a registration to the model's row and to the rows of its aliases.
# More rows than this changing at once means LiteLLM loaded another list meanwhile.
_MAX_ROWS_PER_WRITE = 16


def _model_list_rows() -> dict[str, dict]:
    """A copy of each row in LiteLLM's model list. Rows are flat, and LiteLLM replaces their fields."""
    return {key: dict(row) for key, row in list(litellm.model_cost.items()) if isinstance(row, dict)}


def _restore_rows(before: dict[str, dict], keys: list[str]) -> None:
    for key in keys:
        row = litellm.model_cost.get(key)
        if key not in before:
            litellm.model_cost.pop(key, None)
        elif isinstance(row, dict):
            # In place: LiteLLM can hold one row under several keys.
            row.clear()
            row.update(before[key])
        else:
            litellm.model_cost[key] = dict(before[key])
    # LiteLLM caches lookups by name. Its own register_model clears them the same way.
    clear_caches = getattr(litellm.utils, "_invalidate_model_cost_lowercase_map", None)
    if clear_caches is not None:
        clear_caches()


def _list_audio_model_in_litellm(model: str):
    """Mark a model the registry says takes audio as audio capable in LiteLLM's model list.

    LiteLLM 1.106.0 and later removes audio from a Responses request unless
    its model list marks the model audio capable. The list inside the package
    trails new models. LiteLLM is on it when ``LITELLM_LOCAL_MODEL_COST_MAP``
    is set, when the download of the current list fails, and on 1.114 until
    that download lands. The registry decides which models take audio, so
    this passes its answer on.

    Call with ``_audio_listing_lock`` held. Returns a function that undoes the
    change, or None when the registry does not mark the model, LiteLLM still
    says no afterwards, or the write reached a row OpenAI does not own. In the
    last two cases the list is put back first.

    LiteLLM's list is shared by every provider in the process, and another
    provider's deployment can carry the same name. Only OpenAI's row is
    written: the one LiteLLM reads for this model, else a new one under the
    bare name, else under ``openai/<name>`` when another provider owns the
    bare name. If the write still reaches a row OpenAI does not own, it is
    undone. A row LiteLLM has keeps its prices and limits. A new row has no
    prices, which is why the registry price of an audio model is
    authoritative. The write is not replayed over a list LiteLLM loads later:
    the next audio request checks again.
    """
    name = model.rpartition("/")[2]
    ai_model = MODEL_CONFIG.get(f"openai/{name}")
    if ai_model is None or not (ai_model.is_openai and ai_model.supports_audio_input):
        return None
    if _litellm_lists_audio(name):
        return lambda: None
    ours = (name.lower(), f"openai/{name}".lower())
    before = _model_list_rows()
    owners = {key.lower(): row.get("litellm_provider") for key, row in before.items() if key.lower() in ours}
    try:
        read = litellm.get_model_info(model=name, custom_llm_provider="openai").get("key")
    except Exception:
        read = None
    entry = {"supports_audio_input": True}
    if isinstance(read, str) and owners.get(read.lower()) == "openai":
        key = read
    else:
        key = next((key for key in (name, f"openai/{name}") if key.lower() not in owners), None)
        if key is None:
            return None
        entry["litellm_provider"] = "openai"
    options = {"persist_across_reloads": False}
    if "custom_llm_provider" in inspect.signature(litellm.register_model).parameters:
        # Keeps LiteLLM from merging the entry into another provider's row of the same name.
        options["custom_llm_provider"] = "openai"
    litellm.register_model({key: entry}, **options)
    # LiteLLM chooses the rows a registration lands on. Find them by what the
    # write changes, the audio flag, since LiteLLM also fills in other rows'
    # fields as it reads them.
    after = _model_list_rows()
    written = [key for key, row in after.items() if key not in before
               or row.get("supports_audio_input") != before[key].get("supports_audio_input")]
    if len(written) > _MAX_ROWS_PER_WRITE or len(before.keys() - after.keys()) > _MAX_ROWS_PER_WRITE:
        # Another list arrived during the write. Its rows cannot be told from this
        # write's, so nothing is put back, now or by the caller.
        return (lambda: None) if _litellm_lists_audio(name) else None
    only_openai = all(after[key].get("litellm_provider") == "openai"
                      and before.get(key, after[key]).get("litellm_provider") == "openai" for key in written)
    if not (only_openai and _litellm_lists_audio(name)):
        _restore_rows(before, written)
        return None
    return lambda: _restore_rows(before, written)


def _responses_request(handler, model: str, messages: list[dict], options: dict) -> dict:
    """LiteLLM's Responses request for chat messages, with every audio part still audio."""
    given = audio_parts(messages)

    def audio_unchanged(request: dict) -> bool:
        sent = audio_parts(request.get("input"))
        return len(sent) == len(given) and all(
            responses_audio_part(source) == actual for source, actual in zip(given, sent))

    def build() -> dict:
        return handler.transform_request(
            model=model, messages=messages,
            optional_params=deepcopy(options), litellm_params={"custom_llm_provider": "openai"},
            headers={}, litellm_logging_obj=SimpleNamespace(),
        )

    request = build()
    if not audio_unchanged(request):
        # LiteLLM removes audio for a model its list does not mark audio capable,
        # and the list can change while a request is converted. Make sure it
        # marks a registry audio model, then convert once more. A request that
        # still loses its audio leaves the list as it was.
        with _audio_listing_lock:
            undo = _list_audio_model_in_litellm(model)
            if undo is not None:
                request = build()
                if not audio_unchanged(request):
                    undo()
    # Audio must leave as audio. If a LiteLLM change ever bypasses the handler
    # or drops the clip another way, it could go out as text at hundreds of
    # thousands of tokens, or not at all.
    if not audio_unchanged(request):
        raise RouterError(
            code="INVALID_INPUT",
            message="Audio input would not reach OpenAI as audio. Nothing was sent.",
            details={"audio_parts": len(given),
                     "audio_parts_in_request": len(audio_parts(request.get("input")))},
        )
    return request


def complete_openai_responses(model, messages, **kwargs):
    """Return a normal ModelResponse with an explicit, lossless reasoning list.

    LiteLLM's chat bridge has a single pending reasoning slot. Read raw output
    here before using that bridge's conversion for the ordinary response fields.
    """
    handler = _ResponsesHandler()
    options = dict(kwargs)
    transport = {key: options.pop(key) for key in (
        "api_key", "api_base", "timeout", "max_retries", "client", "extra_headers",
    ) if key in options}
    options = deepcopy(options)
    summary = None
    for source in (options, options.get("extra_body") or {}):
        for key in ("reasoningSummary", "reasoning_summary"):
            value = source.pop(key, None)
            if summary is None:
                summary = value
    # Check before conversion. Tool results and ordinary messages have separate
    # str(content) fallbacks in LiteLLM, either of which can stringify a clip.
    # LiteLLM also reads every part before converting any, and a part it cannot
    # read raises there as a provider error.
    for message in messages:
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise RouterError(code="INVALID_INPUT", message="Message content must be text or a list of parts.")
        for item in content if isinstance(content, list) else ():
            _check_part_shape(item)
    request = _responses_request(handler, model.replace("/responses/", "/", 1), messages, options)
    # The real Responses call creates its own logger and receives the caller's
    # transport objects without copying them.
    request.pop("litellm_logging_obj", None)
    request.update(transport)
    if summary is not None:
        request["reasoning"] = {**(request.get("reasoning") or {}), "summary": summary}
    # Older LiteLLM lacks the system-only and JSON-mode input handling.
    instructions = request.get("instructions")
    json_mode = (request.get("text") or {}).get("format", {}).get("type") == "json_object"
    if instructions and (not request["input"] or json_mode):
        request["input"] = [{"type": "message", "role": "system", "content": [
            {"type": "input_text", "text": request.pop("instructions")},
        ]}, *request["input"]]
    raw = litellm.responses(**request)
    if kwargs.get("stream"):
        terminal = None
        for event in raw:
            if getattr(event, "type", None) in (
                "response.completed", "response.incomplete", "response.failed",
            ):
                terminal = event.response
        if terminal is None:
            raise ValueError("OpenAI Responses stream ended without a terminal response")
        raw = terminal
    if raw.error is not None:
        raise ValueError(f"Error in response: {raw.error}")
    choices = handler._convert_response_output_to_choices(
        raw.output, handle_raw_dict_callback=handler._handle_raw_dict_response_item,
    )
    reason = getattr(getattr(raw, "incomplete_details", None), "reason", None)
    if not choices:
        choices = [litellm.Choices(message=litellm.Message(role="assistant", content=""))]
    refusals = [
        getattr(part, "refusal", "")
        for item in raw.output for part in (getattr(item, "content", None) or [])
        if getattr(part, "type", None) == "refusal" and getattr(part, "refusal", None)
    ]
    if refusals:
        choices[0].message.refusal = "\n".join(refusals)
    if reason in ("max_output_tokens", "content_filter"):
        for choice in choices:
            choice.finish_reason = "length" if reason == "max_output_tokens" else "content_filter"
    response = litellm.ModelResponse(
        id=raw.id, model=raw.model, choices=choices,
        usage=ResponseAPILoggingUtils._transform_response_api_usage_to_chat_usage(raw.usage),
    )
    response._hidden_params.update(getattr(raw, "_hidden_params", {}) or {})
    # This explicit field belongs to the adapter, not provider telemetry. Only
    # this OpenAI transport may populate it, including for collected streams.
    response.router_openai_reasoning_items = [
        item.model_dump() if hasattr(item, "model_dump") else dict(item)
        for item in raw.output
        if (item.get("type") if isinstance(item, dict) else getattr(item, "type", None)) == "reasoning"
    ]
    return response
