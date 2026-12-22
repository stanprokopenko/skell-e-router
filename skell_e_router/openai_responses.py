"""OpenAI Responses transport retaining reasoning before chat normalization."""

import base64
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


_audio_listing_lock = threading.Lock()


def _litellm_lists_audio(name: str) -> bool:
    try:
        return bool(litellm.supports_audio_input(model=name, custom_llm_provider="openai"))
    except Exception:
        return False


def _list_audio_model_in_litellm(model: str) -> bool:
    """Mark a model the registry says takes audio as audio capable in LiteLLM's model list.

    LiteLLM 1.106.0 and later removes audio from a Responses request unless
    its model list marks the model audio capable. The list inside the package
    trails new models, and it is the only list when
    ``LITELLM_LOCAL_MODEL_COST_MAP`` is set or the download of the current one
    fails. The registry decides which models take audio, so this passes its
    answer on.

    Returns True when LiteLLM's list marks the model audio capable afterwards.
    A model LiteLLM already lists gains the one flag and keeps every other
    field. A model it does not list gets an entry without prices, which is why
    the registry price of an audio model is authoritative.
    """
    name = model.rpartition("/")[2]
    ai_model = MODEL_CONFIG.get(f"openai/{name}")
    if ai_model is None or not (ai_model.is_openai and ai_model.supports_audio_input):
        return False
    # register_model is not atomic, and a second caller must find the first one's entry.
    with _audio_listing_lock:
        if _litellm_lists_audio(name):
            return True
        listed = next((key for key in (name, f"openai/{name}") if key in litellm.model_cost), None)
        entry = {"supports_audio_input": True}
        if listed is None:
            entry["litellm_provider"] = "openai"
        litellm.register_model({listed or name: entry})
        return _litellm_lists_audio(name)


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

    # LiteLLM removes audio for a model its list does not mark audio capable.
    # Only then is its list changed, and only for a registry audio model. Read
    # the list before converting: another request may add the model meanwhile.
    unlisted = bool(given) and not _litellm_lists_audio(model.rpartition("/")[2])
    request = build()
    if unlisted and not audio_unchanged(request) and _list_audio_model_in_litellm(model):
        request = build()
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
