"""OpenAI Responses transport retaining reasoning before chat normalization."""

import base64
from copy import deepcopy
from types import SimpleNamespace

import litellm
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.responses.utils import ResponseAPILoggingUtils

from .model_config import MODEL_CONFIG
from .utils import RouterError, audio_parts, without_cache_control, _AUDIO_MIME_TO_FORMAT


# OpenAI's limits for audio in a Responses request: one inline data URL
# (prefix and base64 included), and the decoded audio of the whole request.
MAX_INLINE_AUDIO_URL_BYTES = 50 * 1024 * 1024
MAX_REQUEST_AUDIO_BYTES = 64 * 1024 * 1024

# OpenAI saves at most four prefixes per request. Its automatic breakpoint, at
# the end of the newest message, takes one of the four.
MAX_CACHE_BREAKPOINTS = 3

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


_BREAKPOINT = "prompt_cache_breakpoint"
_TEXT_BLOCK_TYPES = {"text", "input_text"}
_BREAKPOINT_BLOCK_TYPES = _TEXT_BLOCK_TYPES | {"image_url", "input_image", "file", "input_file"}


def _takes_breakpoint(block) -> bool:
    """Text that is not empty, a picture or a file. Audio takes no breakpoint."""
    if not isinstance(block, dict) or block.get("type") not in _BREAKPOINT_BLOCK_TYPES:
        return False
    return block["type"] not in _TEXT_BLOCK_TYPES or bool(block.get("text"))


def _mark_cache_breakpoints(messages: list[dict]) -> list[dict]:
    """Move callers' ``cache_control`` markers onto OpenAI's own block key.

    A marker sits on a content block, or on the message itself for a tool
    result with plain text (the skell-e-agent CachePoint contract). The router
    marks user and tool messages only. A marker on a block that takes no
    breakpoint (audio, empty text) moves back to the nearest block of the same
    message that does, and is dropped when there is none. A
    ``prompt_cache_breakpoint`` the caller wrote on such a message counts as a
    marker. The newest ``MAX_CACHE_BREAKPOINTS`` are kept. OpenAI has no
    one-hour lifetime, so a ``ttl`` is ignored and its default of 30 minutes
    applies. Every other marker is taken off: LiteLLM 1.114 turns each one it
    finds into a breakpoint, without a limit. The caller's messages are never
    changed.
    """
    out = without_cache_control(messages)
    left = MAX_CACHE_BREAKPOINTS
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") not in ("user", "tool"):
            continue
        content = message.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) and content else content
        if not isinstance(blocks, list) or not blocks:
            continue
        asked = {i for i, block in enumerate(blocks)
                 if isinstance(block, dict) and (block.get("cache_control") or _BREAKPOINT in block)}
        if message.get("cache_control"):
            asked.add(len(blocks) - 1)
        landed = {}
        for i in sorted(asked):
            target = next((j for j in range(i, -1, -1) if _takes_breakpoint(blocks[j])), None)
            if target is not None:
                own = blocks[i].get(_BREAKPOINT) if target == i else None
                landed[target] = own if isinstance(own, dict) else {"mode": "explicit"}
        kept = sorted(landed)[-left:] if left else []
        left -= len(kept)
        if not kept and not any(isinstance(block, dict) and _BREAKPOINT in block for block in blocks):
            continue
        clean = out[index]["content"] if isinstance(content, list) else blocks
        marked = []
        for i, block in enumerate(clean):
            if isinstance(block, dict):
                block = {key: value for key, value in block.items() if key != _BREAKPOINT}
                if i in kept:
                    block[_BREAKPOINT] = landed[i]
            marked.append(block)
        out[index] = {**out[index], "content": marked}
    return out


class _ResponsesHandler(LiteLLMResponsesTransformationHandler):
    """LiteLLM's conversion, minus its fallback of sending unknown parts as text.

    An override of a LiteLLM method takes ``*args, **kwargs`` and passes both
    to ``super()``. LiteLLM adds parameters to these between releases
    (``drop_params`` in 1.106.0, ``target_trims_breakpoints`` later) and
    passes them on every call.

    ``cache_breakpoints`` is for models that take ``prompt_cache_breakpoint``.
    LiteLLM 1.100.1 drops the key from the blocks it converts.
    """

    cache_breakpoints = False

    def convert_chat_completion_messages_to_responses_api(self, messages, *args, **kwargs):
        """LiteLLM does not know ``tool_changes``. The messages in front of one and
        behind it are converted on their own, and OpenAI's ``additional_tools``
        item goes between them. OpenAI has no way to withdraw a tool there: one
        named in ``remove`` can still be called."""
        places = [i for i, message in enumerate(messages) if message.get("role") == "tool_changes"]
        if not places:
            return super().convert_chat_completion_messages_to_responses_api(messages, *args, **kwargs)
        items, instructions, start = [], [], 0
        for end in [*places, len(messages)]:
            converted, text = super().convert_chat_completion_messages_to_responses_api(
                messages[start:end], *args, **kwargs)
            items.extend(converted)
            instructions.append(text)
            added = messages[end].get("add") if end < len(messages) else None
            if added:
                items.append({"type": "additional_tools", "role": "developer",
                              "tools": self._convert_tools_to_responses_format(added)})
            start = end + 1
        return items, " ".join(filter(None, instructions)) or None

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
            breakpoint_ = None
            if self.cache_breakpoints and isinstance(item, dict):
                breakpoint_ = item.get("prompt_cache_breakpoint")
                item = {key: value for key, value in item.items() if key != "prompt_cache_breakpoint"}
            converted = super()._convert_content_to_responses_format([item], role, *args, **kwargs)
            if breakpoint_ and converted and role != "assistant":  # input blocks only
                converted[-1] = {**converted[-1], "prompt_cache_breakpoint": breakpoint_}
            result.extend(converted)
        return result


def _litellm_audio_model() -> str | None:
    """An OpenAI model that LiteLLM's own model list marks audio capable, if it has one."""
    names = sorted(name for name, row in list(litellm.model_cost.items())
                   if isinstance(name, str) and isinstance(row, dict)
                   and row.get("litellm_provider") == "openai" and row.get("supports_audio_input") is True)
    for name in names:
        try:
            if litellm.supports_audio_input(model=name, custom_llm_provider="openai"):
                return name
        except Exception:
            continue
    return None


def _responses_request(handler, model: str, messages: list[dict], options: dict) -> dict:
    """LiteLLM's Responses request for chat messages, with every audio part still audio.

    LiteLLM 1.106.0 and later removes audio from a Responses request unless
    its model list marks the model audio capable. The list inside the package
    trails new models. LiteLLM is on it when ``LITELLM_LOCAL_MODEL_COST_MAP``
    is set, when the download of the current list fails, and on 1.114 until
    that download lands. The registry decides which models take audio.

    LiteLLM's list is shared by every provider and thread in the process, so
    it is only read here. LiteLLM also keeps the audio when the ``base_model``
    of the one call is audio capable. A request that lost its audio is
    converted once more with ``base_model`` naming an OpenAI audio model the
    list already has. That name stays out of the request that is sent.
    """
    given = audio_parts(messages)

    def audio_unchanged(request: dict) -> bool:
        sent = audio_parts(request.get("input"))
        return len(sent) == len(given) and all(
            responses_audio_part(source) == actual for source, actual in zip(given, sent))

    def build(**capability) -> dict:
        request = handler.transform_request(
            model=model, messages=messages, optional_params=deepcopy(options),
            litellm_params={"custom_llm_provider": "openai", **capability},
            headers={}, litellm_logging_obj=SimpleNamespace(),
        )
        # LiteLLM copies its parameters into the request. Sent on, base_model
        # would also pick the model LiteLLM prices and logs the call under.
        for name in capability:
            request.pop(name, None)
        return request

    request = build()
    if not audio_unchanged(request):
        ai_model = MODEL_CONFIG.get(f"openai/{model.rpartition('/')[2]}")
        if ai_model is not None and ai_model.is_openai and ai_model.supports_audio_input:
            audio_model = _litellm_audio_model()
            if audio_model is not None:
                request = build(base_model=audio_model)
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
    ai_model = MODEL_CONFIG.get(f"openai/{model.rpartition('/')[2]}")
    cache_breakpoints = ai_model is not None and ai_model.supports_cache_breakpoints
    handler = _ResponsesHandler()
    handler.cache_breakpoints = cache_breakpoints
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
    if cache_breakpoints:
        messages = _mark_cache_breakpoints(messages)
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
    # The SDK leaves the details as a plain dict when it does not know the reason.
    details = getattr(raw, "incomplete_details", None)
    reason = details.get("reason") if isinstance(details, dict) else getattr(details, "reason", None)
    if not choices:
        choices = [litellm.Choices(message=litellm.Message(role="assistant", content=""))]
    refusals = [
        getattr(part, "refusal", "")
        for item in raw.output for part in (getattr(item, "content", None) or [])
        if getattr(part, "type", None) == "refusal" and getattr(part, "refusal", None)
    ]
    if refusals:
        choices[0].message.refusal = "\n".join(refusals)
    if reason or raw.status == "incomplete":
        # OpenAI cut the reply off. A reason with no chat equivalent, such as
        # "max_messages", keeps OpenAI's own name. It must never read as "stop".
        for choice in choices:
            choice.finish_reason = "length" if reason == "max_output_tokens" else reason or "incomplete"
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
