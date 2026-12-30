import litellm
import hashlib
from pathlib import Path
import os
import io
import json
import math
import inspect
import logging
import time
import base64
import mimetypes
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from collections.abc import Mapping
from typing import overload, Literal, BinaryIO
from tenacity import retry, wait_random_exponential, stop_after_attempt, retry_if_exception
from .model_config import AIModel, MODEL_CONFIG, CLASSIFICATION_MODEL_CONFIG
from .response import AIResponse, GeminiFileRef
from .errors import provider_error, safe_iterator, SafeStream, _redact_keys
from .gemini_direct import (
    _convert_messages_to_contents,
    _get_gemini_client,
    _build_generate_config,
    _call_gemini_direct,
    _call_gemini_direct_stream,
    _discarded_attempts_details,
    _build_response as _build_gemini_response,
    _print_response as _print_gemini_response,
    _sanitize_openai_tools_for_gemini,
    _RAW_THINKING_LEVELS as _GEMINI_DIRECT_ONLY_EFFORTS,
)
from .anthropic_direct import (
    _convert_messages_for_anthropic,
    _apply_cache_control,
    _raise_ttls_before_1h,
    _build_create_params,
    _call_anthropic_direct,
    _call_anthropic_direct_stream,
    _build_response as _build_anthropic_response,
    _print_response as _print_anthropic_response,
)

# SETUP
#--------

# Enable debug logging for more detailed output
#litellm._turn_on_debug()

# Drop unsupported parameters automatically
litellm.drop_params = True

# Silence LiteLLM's "Provider List: ..." stdout prints, emitted whenever a model
# is missing from its registry (e.g. new OpenRouter model ids) during cost lookups
litellm.suppress_debug_info = True

# ERRORS
#--------

class RouterError(Exception):
    def __init__(self, code: str, message: str, details: dict | None = None):
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(f"{code}: {message}")


# CONSTANTS
#-----------

REQUIRED_ENV_KEYS = ["OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "XAI_API_KEY", "DEEPINFRA_API_KEY"]
FALLBACK_WAIT = wait_random_exponential(min=1, max=10)


class _NoSDKRetries(int):
    """A zero for LiteLLM's ``max_retries`` that survives its truth check.

    LiteLLM 1.106.6 selects ``max_retries or DEFAULT_MAX_RETRIES``, which turns
    a plain 0 back into the default. The OpenAI SDK counts retries numerically.
    This avoids changing global defaults for concurrent calls.
    """

    def __bool__(self) -> bool:
        return True


# Providers where LiteLLM drops max_retries as an unsupported model parameter
# unless allowed_openai_params names it. Naming it for every provider is wrong:
# on Anthropic through LiteLLM it then lands in the request body. Checked per
# provider by tests/test_ask_ai_max_attempts.py on LiteLLM 1.100.1 and 1.113.3.
_MAX_RETRIES_NEEDS_ALLOWING = frozenset({"deepinfra"})

# Maps model provider names to their corresponding environment variable key names.
# Config dict keys use the lowercase form (e.g., "openai_api_key").
PROVIDER_ENV_KEY = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
    "xai": "XAI_API_KEY",
    "deepinfra": "DEEPINFRA_API_KEY",
    "meta": "META_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


# SECRETS
#---------

# 1Password is the last lookup step, one item per variable name. The router
# names no vault. It reads the one vault the service account can read, or the
# vault this variable names when the account can read several.
_OP_VAULT_ENV = "SKELL_E_ROUTER_OP_VAULT"
_OP_VAULT_ID = re.compile(r"[a-z0-9]{26}\Z")
_OP_TIMEOUT_SECONDS = 10
# A failed read or vault search is retried after this long, so one network blip
# does not hide a key for the rest of a long-running process. A success is kept.
_OP_MISS_TTL_SECONDS = 60
_SECRET_NAME = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_op_hits: dict[str, str] = {}
_op_misses: dict[str, float] = {}
_op_name_locks: dict[str, threading.Lock] = {}
_op_guard = threading.Lock()
_op_scope: bytes | None = None
_op_generation = 0
# The vault found for `_op_scope`, or when the search for it last failed.
_op_vault_id: str | None = None
_op_vault_missed_at: float | None = None
_op_vault_lock = threading.Lock()


class _NoVault(Exception):
    """There is no vault to read, which says nothing about any one item."""


def _op_install_dirs() -> set[Path]:
    """Project tools can prepend absolute, project-controlled folders to PATH."""
    if sys.platform != "win32":
        return {Path(p) for p in ("/usr/bin", "/usr/local/bin", "/opt/homebrew/bin",
                                  "/home/linuxbrew/.linuxbrew/bin", "/snap/bin")}
    return {
        Path(root) / subdir
        for variable, subdir in (
            ("LOCALAPPDATA", "Microsoft/WinGet/Links"),
            ("LOCALAPPDATA", "1Password/app/8"),
            ("ProgramFiles", "1Password CLI"),
            ("ProgramFiles", "1Password"),
            ("ProgramFiles", "WinGet/Links"),
        )
        if (root := os.environ.get(variable)) and Path(root).is_absolute()
    }


def _find_op() -> str | None:
    """Only look in installed CLI directories on PATH, never a project folder."""
    filename = "op.exe" if sys.platform == "win32" else "op"
    trusted = _op_install_dirs()
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        directory = Path(folder.strip('"'))
        if directory not in trusted:
            continue
        candidate = directory / filename
        if candidate.is_file():
            return str(candidate)
    return None


def _op_scope_of(token: str | None, vault: str | None) -> bytes | None:
    """One cache per service account token and vault choice. None when signed out."""
    if not token:
        return None
    account = hashlib.sha256(token.encode(errors="surrogatepass")).digest()
    return hashlib.sha256(account + (vault or "").encode(errors="surrogatepass")).digest()


def _op_scope_in(env: Mapping[str, str]) -> bytes | None:
    return _op_scope_of(env.get("OP_SERVICE_ACCOUNT_TOKEN"), env.get(_OP_VAULT_ENV))


def _op_vault_name_ok(value: str) -> bool:
    """A vault name may hold spaces. It is one segment of an `op://` reference."""
    return 0 < len(value) <= 100 and value.isprintable() and "/" not in value and bool(value.strip())


def _op_run(args: list[str], env: dict[str, str]) -> bytes | None:
    """What one `op` command printed, or None when it failed or could not run."""
    try:
        result = subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True, timeout=_OP_TIMEOUT_SECONDS, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _op_list_only_vault(op_path: str, env: dict[str, str]) -> str | None:
    """The id of the vault this service account can read, when there is exactly one."""
    output = _op_run([op_path, "vault", "list", "--format", "json"], env)
    if output is None:
        return None
    try:
        vaults = json.loads(output)
    except (ValueError, RecursionError):
        return None
    if not isinstance(vaults, list) or len(vaults) != 1 or not isinstance(vaults[0], dict):
        return None
    vault_id = vaults[0].get("id")
    if not isinstance(vault_id, str) or not _OP_VAULT_ID.fullmatch(vault_id):
        return None
    return vault_id


def _op_only_vault(op_path: str, env: dict[str, str], generation: int) -> str:
    """Search once per scope, however many names wait for the answer, or raise `_NoVault`."""
    global _op_vault_id, _op_vault_missed_at
    scope = _op_scope_in(env)
    with _op_vault_lock:
        with _op_guard:
            if generation != _op_generation or scope is None or scope != _op_scope or scope != _op_scope_in(os.environ):
                raise _NoVault
            if _op_vault_id is not None:
                return _op_vault_id
            missed_at = _op_vault_missed_at
        if missed_at is not None and time.monotonic() - missed_at < _OP_MISS_TTL_SECONDS:
            raise _NoVault
        vault_id = _op_list_only_vault(op_path, env)
        with _op_guard:
            # An answer for a sign-in that has since changed is not recorded.
            if generation != _op_generation or scope != _op_scope or scope != _op_scope_in(os.environ):
                raise _NoVault
            if vault_id is None:
                _op_vault_missed_at = time.monotonic()
                raise _NoVault
            _op_vault_id = vault_id
            _op_vault_missed_at = None
        return vault_id


def _op_read_uncached(name: str, env: dict[str, str], generation: int) -> str | None:
    """Read one item. Raises `_NoVault` when there is no vault to read it from."""
    # Only a service account signs in without a prompt. Without its token the
    # CLI could open a 1Password sign-in window, so the read is skipped.
    if not _SECRET_NAME.fullmatch(name) or not env.get("OP_SERVICE_ACCOUNT_TOKEN"):
        return None
    # A vault name that cannot be right stops here. Falling back to the search
    # would hide the typo behind a read of some other vault.
    vault = env.get(_OP_VAULT_ENV)
    if vault and not _op_vault_name_ok(vault):
        raise _NoVault
    op_path = _find_op()
    if op_path is None:
        return None
    if not vault:
        vault = _op_only_vault(op_path, env, generation)
    output = _op_run([op_path, "read", "--no-newline", f"op://{vault}/{name}/credential"], env)
    if output is None:
        return None
    return output.decode("utf-8", errors="replace").strip() or None


def _op_forget() -> None:
    global _op_generation, _op_vault_id, _op_vault_missed_at
    _op_generation += 1
    _op_hits.clear()
    _op_misses.clear()
    _op_vault_id = None
    _op_vault_missed_at = None


def clear_vault_cache() -> None:
    """Forget cached vault lookups and retire in-flight reads, even on same-token sign-in."""
    global _op_scope
    with _op_guard:
        _op_scope = None
        _op_forget()


def _reset_op_cache() -> None:
    # A fork inherits both the parent's keys and locks held by vanished threads.
    global _op_guard, _op_vault_lock, _op_scope
    _op_guard = threading.Lock()
    _op_vault_lock = threading.Lock()
    _op_scope = None
    _op_forget()
    _op_name_locks.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_op_cache)


def _op_read(name: str) -> str | None:
    """Share reads only within one process, one service account session and one vault choice."""
    global _op_scope
    if not _SECRET_NAME.fullmatch(name):
        return None
    token = os.environ.get("OP_SERVICE_ACCOUNT_TOKEN")
    vault = os.environ.get(_OP_VAULT_ENV)
    scope = _op_scope_of(token, vault)
    with _op_guard:
        if scope != _op_scope:
            _op_forget()
            _op_scope = scope
        if not token:
            return None
        generation = _op_generation
        name_lock = _op_name_locks.setdefault(name, threading.Lock())
    with name_lock:
        with _op_guard:
            # A waiting caller can be the first to notice a sign-out or a
            # different vault. Check before returning even a cached value.
            if generation != _op_generation or scope != _op_scope or scope != _op_scope_in(os.environ):
                return None
            if name in _op_hits:
                return _op_hits[name]
            missed_at = _op_misses.get(name)
        if missed_at is not None and time.monotonic() - missed_at < _OP_MISS_TTL_SECONDS:
            return None
        # Keep the CLI sign-in and the vault consistent with the cache even if
        # the parent changes its environment while another thread is waiting.
        env = os.environ.copy()
        env["OP_SERVICE_ACCOUNT_TOKEN"] = token
        if vault:
            env[_OP_VAULT_ENV] = vault
        else:
            env.pop(_OP_VAULT_ENV, None)
        try:
            value = _op_read_uncached(name, env, generation)
        except _NoVault:
            # Not a miss for this name: the vault search has its own retry clock.
            return None
        with _op_guard:
            if generation != _op_generation or scope != _op_scope or scope != _op_scope_in(os.environ):
                return None
            if value:
                _op_hits[name] = value
                _op_misses.pop(name, None)
            else:
                _op_misses[name] = time.monotonic()
        return value


def vault_retry_at(name: str) -> float | None:
    """Monotonic deadline for a cached item or discovery miss, without starting a lookup."""
    with _op_guard:
        if _op_scope is None or _op_scope != _op_scope_in(os.environ):
            return None
        missed_at = max((t for t in (_op_misses.get(name), _op_vault_missed_at) if t is not None), default=None)
        return None if missed_at is None else missed_at + _OP_MISS_TTL_SECONDS


def resolve_secret(name: str, config: dict | None = None) -> str | None:
    """Find a secret by its variable name, e.g. "OPENAI_API_KEY".

    Tries, in order: `config[name.lower()]`, the process environment, then the
    1Password item of the same name. Returns None when none of them has it.
    """
    if config:
        value = config.get(name.lower())
        if value:
            return value
    value = os.environ.get(name)
    if value:
        return value
    return _op_read(name)


# HELPER FUNCTIONS
#-----------------

def _encode_to_data_uri(source: str) -> str:
    """Convert a string source (URL, data URI, or file path) to a data-URI / URL string.

    Returns:
        - the input unchanged if it is already an http(s) URL or data URI
        - a `data:<mime>;base64,<...>` string if `source` is an existing file path
    Raises RouterError("INVALID_INPUT") if a path-like string is not an existing file.
    """
    if source.startswith(("http://", "https://", "data:")):
        return source
    if not os.path.isfile(source):
        raise RouterError(
            code="INVALID_INPUT",
            message=f"File not found: {source}",
        )
    mime_type, _ = mimetypes.guess_type(source)
    if mime_type is None:
        mime_type = "application/octet-stream"
    with open(source, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def _encode_image(source: str) -> dict:
    """Convert an image source to an OpenAI chat-completion `image_url` content part."""
    return {"type": "image_url", "image_url": {"url": _encode_to_data_uri(source)}}


# OpenAI's `input_audio` content-part spec uses a short format suffix instead of
# a MIME type. We accept any of the listed MIME variants and map to the canonical
# format string OpenAI's API expects.
_AUDIO_MIME_TO_FORMAT = {
    "audio/mpeg": "mp3",
    "audio/mp3":  "mp3",   # tolerant
    "audio/wav":  "wav",
    "audio/x-wav":"wav",   # tolerant
    "audio/flac": "flac",
    "audio/ogg":  "ogg",
    "audio/mp4":  "mp4",   # m4a containers
    "audio/webm": "webm",
}

# System MIME tables often label audio-only containers as video, or omit them.
_AUDIO_FILE_MIMES = {
    ".mp4": "audio/mp4", ".m4a": "audio/mp4", ".webm": "audio/webm",
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".flac": "audio/flac",
}


def _encode_audio(source: str) -> dict:
    """Convert an audio source to an OpenAI chat-completion `input_audio` content part.

    Accepts a local file path or a `data:audio/<mime>;base64,<data>` URI. Raw
    http(s) URLs are rejected — for URL-hosted audio, upload via Gemini Files
    API (`upload_file()`) and pass the result through `files=[ref]`.

    Returns: `{"type": "input_audio", "input_audio": {"data": <b64>, "format": <fmt>}}`.
    Raises RouterError("INVALID_INPUT") on URL inputs, missing files, malformed
    data URIs, or unsupported MIME types.
    """
    if source.startswith(("http://", "https://")):
        raise RouterError(
            code="INVALID_INPUT",
            message=(
                "audio sources must be a file path or a data: URI. "
                "URL-hosted audio requires the Gemini Files API — "
                "upload via `upload_file()` and pass through `files=[...]`."
            ),
        )

    if source.startswith("data:"):
        try:
            header, b64_data = source.split(",", 1)
            if not header.lower().endswith(";base64"):
                raise ValueError("Missing base64 encoding")
            mime = header.removeprefix("data:").split(";", 1)[0]
        except ValueError as e:
            raise RouterError(
                code="INVALID_INPUT",
                message="Expected a base64 audio data URI.",
            ) from e
    else:
        if not os.path.isfile(source):
            raise RouterError(
                code="INVALID_INPUT",
                message=f"Audio file not found: {source}",
            )
        mime = _AUDIO_FILE_MIMES.get(os.path.splitext(source)[1].lower())
        if mime is None:
            mime, _ = mimetypes.guess_type(source)
        if mime is None:
            raise RouterError(
                code="INVALID_INPUT",
                message=f"Cannot determine audio MIME type from extension: {source}",
            )
        with open(source, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")

    audio_format = _AUDIO_MIME_TO_FORMAT.get(mime.lower())
    if audio_format is None:
        raise RouterError(
            code="INVALID_INPUT",
            message=(
                f"Unsupported audio MIME type: {mime}. "
                f"Supported: {sorted(set(_AUDIO_MIME_TO_FORMAT.values()))}"
            ),
        )
    return {"type": "input_audio", "input_audio": {"data": b64_data, "format": audio_format}}


# Largest video the router sends inline, in raw bytes. Google's docs give both
# 20 MB and 100 MB for inline video; an 88 MB clip went through on 2026-11-25.
MAX_INLINE_VIDEO_BYTES = 100 * 1024 * 1024

# Extensions of the video formats Gemini documents, with the MIME type it
# expects. Checked before `mimetypes`, whose table varies by Python version
# and, on Windows, by registry.
_VIDEO_EXTENSION_TO_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".avi": "video/avi",
    ".flv": "video/x-flv",
    ".webm": "video/webm",
    ".wmv": "video/wmv",
    ".3gp": "video/3gpp",
}


def _file_ref_part(ref: GeminiFileRef) -> dict:
    """OpenAI chat-completion `file` content part for a Gemini Files API upload."""
    if not isinstance(ref, GeminiFileRef):
        raise RouterError(
            code="INVALID_INPUT",
            message=f"'files' items must be GeminiFileRef (from upload_file()), got {type(ref).__name__}.",
        )
    return {"type": "file", "file": {"file_id": ref.uri, "format": ref.mime_type}}


def _encode_video(source: "str | GeminiFileRef") -> dict:
    """Convert a video source to an OpenAI chat-completion `file` content part.

    Accepts a `GeminiFileRef` from `upload_file()`, a local file path, or a
    `data:video/<mime>;base64,<data>` URI. A path or data URI is sent inline and
    must be at most `MAX_INLINE_VIDEO_BYTES`; upload anything larger. Raw
    http(s) URLs are rejected, the same as for audio.

    Returns `{"type": "file", "file": {"file_id": ..., "format": <mime>}}` for a
    ref, or `{"type": "file", "file": {"file_data": <data URI>, "format": <mime>}}`.
    Raises RouterError("INVALID_INPUT") on anything else.
    """
    if isinstance(source, GeminiFileRef):
        return _file_ref_part(source)
    if not isinstance(source, str):
        raise RouterError(
            code="INVALID_INPUT",
            message=f"'video' items must be a file path, a data: URI or a GeminiFileRef, got {type(source).__name__}.",
        )
    if source.startswith(("http://", "https://")):
        raise RouterError(
            code="INVALID_INPUT",
            message=(
                "video sources must be a file path, a data: URI or a GeminiFileRef. "
                "For URL-hosted video, download it, upload via `upload_file()` and "
                "pass the result through `video=[ref]`."
            ),
        )

    if source.startswith("data:"):
        header, sep, b64_data = source.partition(",")
        mime = header.removeprefix("data:").split(";", 1)[0]
        if not sep or not header.endswith(";base64") or not b64_data:
            raise RouterError(
                code="INVALID_INPUT",
                message=f"Malformed video data URI: {source[:60]}...",
            )
        size = len(b64_data) * 3 // 4 - (len(b64_data) - len(b64_data.rstrip("=")))
    else:
        if not os.path.isfile(source):
            raise RouterError(
                code="INVALID_INPUT",
                message=f"Video file not found: {source[:200]}",
            )
        extension = os.path.splitext(source)[1].lower()
        mime = _VIDEO_EXTENSION_TO_MIME.get(extension) or mimetypes.guess_type(source)[0]
        if mime is None:
            raise RouterError(
                code="INVALID_INPUT",
                message=f"Cannot determine video MIME type from extension: {source[:200]}",
            )
        size = os.path.getsize(source)

    if not mime.lower().startswith("video/"):
        raise RouterError(
            code="INVALID_INPUT",
            message=f"'video' sources must have a video/* MIME type, got {mime or 'none'}.",
        )
    if size > MAX_INLINE_VIDEO_BYTES:
        raise RouterError(
            code="INVALID_INPUT",
            message=(
                f"Video is {size / 1024 / 1024:.1f} MB, over the "
                f"{MAX_INLINE_VIDEO_BYTES // 1024 // 1024} MB inline limit. "
                "Upload it via `upload_file()` and pass the result through `video=[ref]`."
            ),
            details={"size_bytes": size, "max_inline_bytes": MAX_INLINE_VIDEO_BYTES},
        )

    if source.startswith("data:"):
        data_uri = source
    else:
        with open(source, "rb") as f:
            data_uri = f"data:{mime};base64,{base64.b64encode(f.read()).decode('utf-8')}"
    return {"type": "file", "file": {"file_data": data_uri, "format": mime}}


def _wait_for_gemini_file(uri: str, api_key: str, timeout: float, poll_interval: float = 1.0) -> None:
    """Block until an uploaded Gemini file is ACTIVE.

    Gemini processes an upload before a prompt may reference it (a few seconds
    for a short video). Raises RouterError("UPLOAD_ERROR") if processing fails,
    outlasts ``timeout`` seconds, or the status check fails three times in a
    row. ``details["uri"]`` carries the uploaded file's URI.
    """
    if not isinstance(uri, str):
        return
    if "/files/" in uri:
        name = "files/" + uri.rstrip("/").rsplit("/files/", 1)[1]
    elif uri.startswith("files/"):
        name = uri
    else:
        return  # not a Files API name; nothing to poll
    details = {"file": name, "uri": uri}
    deadline = time.monotonic() + timeout
    failures = 0
    while True:
        state_name = ""
        try:
            state = _get_gemini_client(api_key).files.get(name=name).state
        except Exception as e:
            failures += 1
            check_error = provider_error(e, RouterError, code="UPLOAD_ERROR", details=details)
        else:
            failures = 0
            check_error = None
            state_name = getattr(state, "name", None) or (str(state) if state else "")
        if state_name == "ACTIVE":
            return
        if state_name == "FAILED":
            raise RouterError(
                code="UPLOAD_ERROR",
                message=f"Gemini could not process the uploaded file {name}.",
                details={**details, "state": state_name},
            )
        timed_out = time.monotonic() >= deadline
        if check_error is not None and (failures >= 3 or timed_out):
            raise check_error from None
        if timed_out:
            raise RouterError(
                code="UPLOAD_ERROR",
                message=(f"Uploaded file {name} was still processing after {timeout:g} s. "
                         "Raise `ready_timeout`, or pass `wait_until_ready=False` and wait yourself."),
                details={**details, "state": state_name or "unknown"},
            )
        time.sleep(poll_interval)


def upload_file(
    file: bytes | BinaryIO,
    mime_type: str,
    display_name: str | None = None,
    config: dict | None = None,
    wait_until_ready: bool = True,
    ready_timeout: float = 300.0,
) -> GeminiFileRef:
    """Upload a file to Gemini's Files API and return a GeminiFileRef.

    Uses litellm.create_file under the hood.  The returned ref can be passed
    to ask_ai via the ``video`` or ``files`` parameter.

    Gemini processes an upload before a prompt may use it. By default this
    call returns once the file is ready, waiting up to ``ready_timeout``
    seconds. ``wait_until_ready=False`` returns right after the upload.
    """
    api_key = resolve_secret("GEMINI_API_KEY", config)
    if not api_key:
        raise RouterError(
            code="MISSING_ENV",
            message="GEMINI_API_KEY is required for file uploads.",
            details={"required": "GEMINI_API_KEY"},
        )

    # Read bytes from BinaryIO if needed
    file_content = file if isinstance(file, bytes) else file.read()

    filename = display_name or "upload"
    try:
        result = litellm.create_file(
            file=(filename, file_content, mime_type),
            purpose="assistants",
            custom_llm_provider="gemini",
            api_key=api_key,
        )
    except Exception as e:
        error = provider_error(e, RouterError, code="UPLOAD_ERROR",
                               details={"mime_type": mime_type})
    else:
        error = None
    if error is not None:
        raise error from None
    ref = GeminiFileRef(uri=result.id, mime_type=mime_type, display_name=display_name)
    if wait_until_ready:
        _wait_for_gemini_file(ref.uri, api_key, ready_timeout)
    return ref



# Constructs the messages list for the AI call.
def _construct_messages(user_input: str | list[dict], system_message: str = None, images: list[str] | None = None, audio: list[str] | None = None, files: list[GeminiFileRef] | None = None, video: list[str | GeminiFileRef] | None = None):
    messages = []

    if images and not isinstance(user_input, str):
        raise RouterError(
            code="INVALID_INPUT",
            message="'images' parameter is only supported when 'user_input' is a string. "
                    "For list input, embed image content parts directly in your messages."
        )

    if audio and not isinstance(user_input, str):
        raise RouterError(
            code="INVALID_INPUT",
            message="'audio' parameter is only supported when 'user_input' is a string. "
                    "For list input, embed audio content parts directly in your messages."
        )

    if video and not isinstance(user_input, str):
        raise RouterError(
            code="INVALID_INPUT",
            message="'video' parameter is only supported when 'user_input' is a string. "
                    "For list input, embed file content parts directly in your messages."
        )

    if files and not isinstance(user_input, str):
        raise RouterError(
            code="INVALID_INPUT",
            message="'files' parameter is only supported when 'user_input' is a string. "
                    "For list input, embed file content parts directly in your messages."
        )

    if system_message:
        messages.append({"role": "system", "content": system_message})

    if isinstance(user_input, str):
        if images or audio or video or files:
            content_parts = [{"type": "text", "text": user_input}]
            for img in (images or []):
                content_parts.append(_encode_image(img))
            for aud in (audio or []):
                content_parts.append(_encode_audio(aud))
            for vid in (video or []):
                content_parts.append(_encode_video(vid))
            for ref in (files or []):
                content_parts.append(_file_ref_part(ref))
            messages.append({"role": "user", "content": content_parts})
        else:
            messages.append({"role": "user", "content": user_input})
    elif isinstance(user_input, list):
        # Ensure all items in the list are dictionaries with 'role' and 'content'.
        # A tool_changes message has no content, see _check_tool_changes.
        if all(isinstance(msg, dict) and 'role' in msg and ('content' in msg or msg['role'] == 'tool_changes')
               for msg in user_input):
            messages.extend(user_input)
        else:
            raise RouterError(
                code="INVALID_INPUT",
                message="user_input items must be dicts with 'role' and 'content'"
            )
    else:
        raise RouterError(
            code="INVALID_INPUT",
            message=f"user_input must be a string or list of dicts with 'role' and 'content', got {type(user_input)}"
        )
    return messages


def _resolve_api_key(ai_model: "AIModel", config: dict | None) -> str | None:
    """Get the API key for a model's provider.

    Every call passes this key to the provider explicitly. LiteLLM's own
    environment lookup cannot see 1Password, and for models with a custom
    api_base it would pick up OPENAI_API_KEY.
    """
    env_key = PROVIDER_ENV_KEY.get(ai_model.provider)
    return resolve_secret(env_key, config) if env_key else None


# Classify retryable errors and honor Retry-After when available
def _extract_status_and_headers(exc: Exception) -> tuple[int | None, Mapping]:
    status = getattr(exc, 'status_code', None)
    headers = getattr(exc, 'headers', None)
    if headers is None:
        resp = getattr(exc, 'response', None)
        if resp is not None:
            status = getattr(resp, 'status_code', status)
            headers = getattr(resp, 'headers', None)
    if headers is None:
        headers = {}
    return status, headers


def _parse_retry_after_seconds(headers) -> float | None:
    # Accept any mapping-like object: LiteLLM exceptions carry httpx.Headers,
    # which is a Mapping but not a dict.
    items = getattr(headers, 'items', None)
    if headers is None or not callable(items):
        return None
    retry_after = None
    for k, v in items():
        if str(k).lower() == 'retry-after':
            retry_after = v
            break
    if retry_after is None:
        return None
    try:
        seconds = float(str(retry_after).strip())
        if seconds >= 0:
            return seconds
    except Exception:
        return None
    return None


def _is_quota_related(exc: Exception) -> bool:
    code = getattr(exc, 'code', None)
    if code is None:
        error = getattr(exc, 'error', None)
        if isinstance(error, dict):
            code = error.get('code') or error.get('type')
    if isinstance(code, str):
        c = code.lower()
        return ('quota' in c) or ('insufficient_quota' in c) or ('quota_exceeded' in c)
    return False


def _is_retryable_exception(exc: Exception) -> bool:
    status, headers = _extract_status_and_headers(exc)

    name = exc.__class__.__name__.lower()
    if 'timeout' in name or 'connection' in name or 'connect' in name:
        return True

    if status is None:
        return False

    if status in (500, 502, 503, 504):
        # Optional: respect very large Retry-After on 503 if present
        ra = _parse_retry_after_seconds(headers)
        if ra is not None and ra > 120:
            return False
        return True

    if status == 429:
        if _is_quota_related(exc):
            return False
        ra = _parse_retry_after_seconds(headers)
        if ra is not None and ra > 120:
            return False
        return True

    return False


def _retry_after_wait(retry_state) -> float:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if exc is None:
        return FALLBACK_WAIT(retry_state)

    status, headers = _extract_status_and_headers(exc)
    if status in (429, 503):
        seconds = _parse_retry_after_seconds(headers)
        if seconds is not None and seconds >= 0:
            return min(seconds, 120.0)
        return FALLBACK_WAIT(retry_state)

    return FALLBACK_WAIT(retry_state)


# Checks that every required key can be found in config, the environment or
# 1Password.
def check_environment_variables(verbosity: str = 'none', config: dict | None = None):
    # Threads, because each 1Password read takes about a second and a half.
    with ThreadPoolExecutor(max_workers=len(REQUIRED_ENV_KEYS)) as pool:
        found = list(pool.map(lambda key: bool(resolve_secret(key, config)), REQUIRED_ENV_KEYS))
    missing = [key for key, value in zip(REQUIRED_ENV_KEYS, found) if not value]
    if missing:
        if verbosity != 'none':
            for key in missing:
                print(f"WARNING: '{key}' was not found in config, the environment or 1Password.")
        raise RouterError(
            code="MISSING_ENV",
            message="Required API keys were not found in config, the environment or 1Password.",
            details={"required": REQUIRED_ENV_KEYS, "missing": missing}
        )
    return True


def _check_provider_key(ai_model: "AIModel", config: dict | None = None, verbosity: str = 'none'):
    """Check that the API key for the given model's provider can be found."""
    env_key = PROVIDER_ENV_KEY.get(ai_model.provider)
    if not env_key:
        return  # Unknown provider, let litellm handle it

    if not resolve_secret(env_key, config):
        if verbosity != 'none':
            print(f"WARNING: '{env_key}' was not found in config, the environment or 1Password.")
        raise RouterError(
            code="MISSING_ENV",
            message=f"API key for provider '{ai_model.provider}' is not available.",
            details={"required": env_key, "provider": ai_model.provider}
        )


# Resolves a model alias (or full name) to its AIModel object.
def resolve_model_alias(model_alias: str) -> AIModel:
    if model_alias in CLASSIFICATION_MODEL_CONFIG:
        raise RouterError("INVALID_MODEL", "This model requires classify(), not ask_ai().")
    ai_model = MODEL_CONFIG.get(model_alias)
    if not ai_model:
        raise RouterError(
            code="INVALID_MODEL",
            message=f"Invalid model alias '{model_alias}'."
        )
    return ai_model


def _print_request_details(messages: list[dict], kwargs: dict, model_name: str, verbosity: str = 'none'):
    
    if verbosity == 'debug':
        # Caller options can include authorization headers or signed URLs.
        print(f"\nOPTION NAMES: {list(kwargs)}\n")

        # Print messages
        print(f"\nMESSAGES:\n\n{json.dumps(messages, indent=4)}\n\n")
    
    if verbosity != 'none':
        print(f"\nASKING AI ({model_name})...\n\n")


def _cache_write_tokens(usage) -> int | None:
    """Prompt tokens the provider billed for saving to its cache, None when not reported."""
    details = getattr(usage, 'prompt_tokens_details', None)
    for source, name in ((details, 'cache_creation_tokens'), (usage, 'cache_creation_input_tokens')):
        value = getattr(source, name, None)
        if isinstance(value, int) and value >= 0:
            return value
    return None


def _compute_response_cost(response, ai_model=None) -> float | None:
    """Compute USD cost for a LiteLLM completion response.

    Models marked with authoritative router pricing use their configured rates
    first so a stale LiteLLM cost map cannot under-report spend. Other models
    use litellm.completion_cost(), with configured pricing as the fallback when
    LiteLLM cannot price the response. Cached input tokens and tokens written
    to the cache are billed at their configured rates when those exist.
    """
    pricing = getattr(ai_model, 'pricing', None) if ai_model is not None else None

    def configured_cost() -> float | None:
        if not pricing:
            return None
        usage = getattr(response, 'usage', None)
        prompt_tokens = getattr(usage, 'prompt_tokens', None)
        completion_tokens = getattr(usage, 'completion_tokens', None)
        if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
            return None

        prompt_details = getattr(usage, 'prompt_tokens_details', None)
        cached_tokens = getattr(prompt_details, 'cached_tokens', None) if prompt_details is not None else None
        if not isinstance(cached_tokens, int) or cached_tokens < 0:
            cached_tokens = 0
        cached_tokens = min(cached_tokens, prompt_tokens)

        written_tokens = min(_cache_write_tokens(usage) or 0, prompt_tokens - cached_tokens)

        cached_rate = pricing.get("cached_input", pricing["input"])
        write_rate = pricing.get("cache_write", pricing["input"])
        threshold = pricing.get("long_context_threshold")
        long_context = threshold is not None and prompt_tokens > threshold
        input_multiplier = pricing.get("long_context_input_multiplier", 1.0) if long_context else 1.0
        output_multiplier = pricing.get("long_context_output_multiplier", 1.0) if long_context else 1.0
        return (((prompt_tokens - cached_tokens - written_tokens) * pricing["input"]
                 + cached_tokens * cached_rate + written_tokens * write_rate)
                * input_multiplier / 1_000_000 +
                completion_tokens * pricing["output"] * output_multiplier / 1_000_000)

    if getattr(ai_model, 'authoritative_pricing', False):
        cost = configured_cost()
        if cost is not None:
            return cost

    computed_cost = None
    try:
        computed_cost = litellm.completion_cost(completion_response=response)
    except Exception:
        computed_cost = None

    if computed_cost is not None:
        return computed_cost

    return configured_cost()


# Gathers statistics from a LiteLLM response and prints them based on level
# 'none', 'response', 'info', 'debug'
def _print_response_details(response, verbosity: str = 'none', request_duration_s: float | None = None, ai_model=None):
    if verbosity == 'none':
        return
    
    # Print Response Content
    if verbosity == 'response' or verbosity == 'info' or verbosity == 'debug':

        content = response.choices[0].message.content
        print(f"\nRESPONSE:\n\n{content}\n\n\n")

    # Print Response Info / Stats
    if verbosity == 'info' or verbosity == 'debug':

        model_name = getattr(response, 'model', 'UNKNOWN MODEL')

        usage = getattr(response, 'usage', None)
        completion_details = getattr(usage, 'completion_tokens_details', None)
        
        first_choice = response.choices[0] if response.choices else None
        message = getattr(first_choice, 'message', None) if first_choice else None

        # Compute cost safely – some models might not be mapped in LiteLLM's cost table
        computed_cost = _compute_response_cost(response, ai_model)

        # Initialize stats dictionary
        stats = {
            'Model': model_name,
            'Finish Reason': getattr(first_choice, 'finish_reason', None),
            'Cost': computed_cost,
            'Speed': request_duration_s,
            'Prompt Tokens': getattr(usage, 'prompt_tokens', None),
            'Completion Tokens': getattr(usage, 'completion_tokens', None),
            'Reasoning Tokens': getattr(completion_details, 'reasoning_tokens', None),
            'Total Tokens': getattr(usage, 'total_tokens', None),
            'Tool Calls': getattr(message, 'tool_calls', None),
            'Function Call': getattr(message, 'function_call', None),
            # Safety ratings will be added below if applicable
        }

        # Extract and add Safety Ratings directly to stats if available and model is Gemini
        safety_results = getattr(response, 'vertex_ai_safety_results', None)
        if model_name.startswith("gemini") and safety_results and isinstance(safety_results, list) and safety_results:
            # Access the inner list of ratings
            ratings_list = safety_results[0] if isinstance(safety_results[0], list) else safety_results
            for rating in ratings_list:
                category = rating.get('category', 'Unknown Category')
                probability = rating.get('probability', 'Unknown Probability')
                # Add each safety rating as a separate key
                stats[f"Safety: {category}"] = probability

        # Print info for info and debug levels
        print("\nRESPONSE INFO:\n")
        # Calculate max_key_len *after* potentially adding safety keys
        max_key_len = max(len(k) for k in stats.keys()) 
        for key, value in stats.items():
            # Removed special handling for Safety Ratings

            # Format cost specifically
            if key == 'Cost' and value is not None:
                formatted_value = f"${value:.6f}"
            elif key == 'Speed' and value is not None:
                formatted_value = f"{value:.3f}s"
            else:
                formatted_value = str(value) # Convert None to "None"
            
            # Add note for Reasoning Tokens
            note = " (sometimes part of completion)" if key == 'Reasoning Tokens' and value is not None else ""
            
            # Right-align the key within the max_key_len width
            print(f"{key:>{max_key_len}} : {formatted_value}{note}")
        print("-" * 32 + "\n")


# Normalize OpenAI reasoning output limits before either parameter filter runs.
def _normalize_openai_output_limit(ai_model: AIModel, kwargs: dict):
    if not (ai_model.is_openai and ai_model.name.startswith("openai/")
            and "max_completion_tokens" in ai_model.supported_params):
        return

    limits = []
    for key in ("max_tokens", "max_completion_tokens"):
        value = kwargs.pop(key, None)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RouterError(code="INVALID_PARAM", message=f"'{key}' must be a positive integer")
        limits.append(value)

    if not limits:
        return
    if len(set(limits)) > 1:
        raise RouterError(code="INVALID_PARAM", message="Output token limits must agree when both aliases are supplied")
    # SDK extra_body fields override normal parameters during serialization.
    if {"max_tokens", "max_completion_tokens", "max_output_tokens"}.intersection(kwargs.get("extra_body") or {}):
        raise RouterError(code="INVALID_PARAM", message="Use top-level output token limits without token limits in extra_body")

    kwargs["max_completion_tokens"] = limits[0]
    allowed = list(kwargs.get("allowed_openai_params") or [])
    if "max_completion_tokens" not in allowed:
        allowed.append("max_completion_tokens")
    kwargs["allowed_openai_params"] = allowed


# Removes known unsupported parameters from kwargs based on the target model.
def _handle_model_specific_params(ai_model: AIModel, kwargs: dict):

    if "budget_tokens" in kwargs:
        # Validate type to avoid TypeError on comparisons
        if not isinstance(kwargs.get("budget_tokens"), (int, float)):
            raise RouterError(
                code="INVALID_PARAM",
                message="'budget_tokens' must be a number",
                details={"received_type": str(type(kwargs.get("budget_tokens")))}
            )
        budget = kwargs.pop("budget_tokens")

        # Path A: If "budget_tokens" in supported_params, transform to 'thinking' dict.
        if "budget_tokens" in ai_model.supported_params:
            think_type = "enabled" if budget > 0 else "disabled"
            kwargs['thinking'] = {"type": think_type, "budget_tokens": budget}
            kwargs.pop('reasoning_effort', None) # Prioritize 'thinking' dict.
        
        # Path B: Else, if "reasoning_effort" in supported_params, map to 'reasoning_effort' string.
        elif "reasoning_effort" in ai_model.supported_params:
            accepted_efforts = getattr(ai_model, 'accepted_reasoning_efforts', {"low", "medium", "high"})
            if budget == 0:
                kwargs['reasoning_effort'] = "minimal" if "minimal" in accepted_efforts else "low"
            elif budget > 0:
                if budget <= 1024:
                    kwargs['reasoning_effort'] = "low"
                elif budget <= 2048:
                    kwargs['reasoning_effort'] = "medium"
                else:
                    kwargs['reasoning_effort'] = "high"
            kwargs.pop('thinking', None) # Ensure no conflicting 'thinking' dict.\
    elif "reasoning_effort" in kwargs:
        effort_value = kwargs.get("reasoning_effort")
        accepted_efforts = getattr(ai_model, 'accepted_reasoning_efforts', None)
        if accepted_efforts is None:
            accepted_efforts = {"low", "medium", "high"}

        if effort_value not in accepted_efforts:
            raise RouterError(
                code="INVALID_PARAM",
                message=f"'reasoning_effort' must be one of: {sorted(list(accepted_efforts))}"
            )

        # Path A: model supports reasoning_effort natively (e.g., Opus 4.6) — pass through
        # and auto-inject adaptive thinking if no thinking dict was provided.
        if "reasoning_effort" in ai_model.supported_params:
            if ai_model.is_anthropic and "thinking" not in kwargs:
                kwargs["thinking"] = {"type": "adaptive"}

        # Path B: model supports budget_tokens but not reasoning_effort — map to thinking dict.
        elif "budget_tokens" in ai_model.supported_params:
            budget_val = 0
            transformed_to_thinking = False

            if effort_value == "minimal":
                budget_val = 0
                transformed_to_thinking = True
            elif effort_value == "low":
                budget_val = 1024
                transformed_to_thinking = True
            elif effort_value == "medium":
                budget_val = 2048
                transformed_to_thinking = True
            elif effort_value == "high":
                budget_val = 4096
                transformed_to_thinking = True

            if transformed_to_thinking:
                think_type = "enabled" if budget_val > 0 else "disabled"
                kwargs['thinking'] = {"type": think_type, "budget_tokens": budget_val}
                kwargs.pop('reasoning_effort')
            # If not transformed, 'reasoning_effort' stays for final filtering.
    
    # LiteLLM's parameter registry can lag new releases and aggregator models.
    # MODEL_CONFIG is the source of truth, so force declared reasoning effort through.
    uses_openai_api = ai_model.is_groq or ai_model.is_xai or ai_model.is_openrouter
    uses_openai_api = uses_openai_api or (ai_model.is_openai and ai_model.name.startswith("openai/"))
    # DeepInfra: LiteLLM's adapter does not list reasoning_effort as supported, so
    # drop_params silently strips it even though the API honors it (DeepSeek-V4.1-Flash
    # validates the value and disables thinking when it is absent). Whitelist it.
    if (uses_openai_api or ai_model.is_deepinfra) and "reasoning_effort" in kwargs:
        existing = kwargs.get("allowed_openai_params", [])
        if "reasoning_effort" not in existing:
            kwargs["allowed_openai_params"] = list(existing) + ["reasoning_effort"]

    # Meta and Moonshot ride LiteLLM's generic "openai/" provider with a custom api_base.
    # LiteLLM has no entry for their models, so drop_params strips reasoning_effort from
    # the request without an error (seen on LiteLLM 1.81.8 and 1.100.1) and the provider
    # falls back to its default effort. extra_body reaches the wire untouched.
    if (ai_model.is_meta or ai_model.is_moonshot) and "reasoning_effort" in kwargs:
        kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), "reasoning_effort": kwargs.pop("reasoning_effort")}

    # Gemini (LiteLLM path): sanitize tool parameter schemas. The Gemini API
    # rejects $defs/$ref/additionalProperties and requires `items` on arrays;
    # the direct SDK path sanitizes in _build_generate_config, this covers
    # models routed through litellm.completion.
    if ai_model.is_gemini and kwargs.get("tools"):
        kwargs["tools"] = _sanitize_openai_tools_for_gemini(kwargs["tools"])

    # Add safety settings
    if "safety_settings" in ai_model.supported_params:
        kwargs['safety_settings'] = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]

    # Anthropic: when thinking is enabled or adaptive, temperature must be 1
    if ai_model.is_anthropic:
        thinking_cfg = kwargs.get('thinking')
        if isinstance(thinking_cfg, dict) and thinking_cfg.get('type') in ('enabled', 'adaptive'):
            if 'temperature' in ai_model.supported_params:
                kwargs['temperature'] = 1
            # top_p must be >= 0.95 or unset when thinking is enabled
            top_p_val = kwargs.get('top_p')
            if isinstance(top_p_val, (int, float)):
                if top_p_val < 0.95:
                    kwargs['top_p'] = 1

    # Auto-inject modalities for image generation models
    if "modalities" in ai_model.supported_params and "modalities" not in kwargs:
        kwargs["modalities"] = ["text", "image"]

    # Some endpoints accept tools but only a subset of tool_choice values
    # (Meta Model API: only "auto" — "none"/"required"/named choices 400).
    # Coerce unsupported values to "auto" so the request succeeds; callers
    # that force tools fall back to their own behavioral guards. A dict/named
    # function choice matches the sentinel value "named" in the accepted set.
    tc = kwargs.get("tool_choice")
    if tc is not None and ai_model.accepted_tool_choices is not None:
        tc_value = tc if isinstance(tc, str) else "named"
        if tc_value not in ai_model.accepted_tool_choices and tc != "auto":
            kwargs["tool_choice"] = "auto"

    # LiteLLM's own param registry lags new model releases, and with
    # litellm.drop_params=True it SILENTLY strips params it doesn't know a
    # model supports (observed: tool_choice dropped for gpt-5.6-*, so
    # tool_choice="required" never reached OpenAI and forced tool calls were
    # ignored). Our MODEL_CONFIG is the source of truth: when it declares
    # tool_choice supported and the caller sent one, tell LiteLLM explicitly
    # to forward it.
    if "tool_choice" in kwargs and "tool_choice" in ai_model.supported_params:
        existing = kwargs.get("allowed_openai_params", [])
        if "tool_choice" not in existing:
            kwargs["allowed_openai_params"] = list(existing) + ["tool_choice"]

    # Merge model-level extra_body defaults (e.g. OpenRouter provider pinning)
    # into the request; caller-provided extra_body keys win on conflict.
    if getattr(ai_model, "extra_body", None):
        caller_extra = kwargs.get("extra_body") or {}
        kwargs["extra_body"] = {**ai_model.extra_body, **caller_extra}

    _normalize_openai_output_limit(ai_model, kwargs)

    # Filter to include only parameters listed in model's supported_params.
    # Also allow LiteLLM meta-params that control param forwarding behavior, and
    # timeout, which limits the HTTP request and is not a model parameter.
    PASSTHROUGH_KEYS = {"allowed_openai_params", "extra_body", "timeout"}
    final_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key in ai_model.supported_params or key in PASSTHROUGH_KEYS
    }

    # OpenAI's Responses API stores every request and response for 30 days unless
    # store is false. The router never reuses previous_response_id, so opt out on
    # every OpenAI request that reaches /v1/responses (explicit Responses aliases and
    # LiteLLM's gpt-5.4+ tools-plus-effort bridge). LiteLLM 1.83 drops a top-level
    # store before building optional params, so send it through extra_body, which
    # reaches the wire untouched. An explicit caller value wins.
    # The same requests ask for ``include: ["reasoning.encrypted_content"]``:
    # with store false, the encrypted blob on each reasoning item is the only
    # way to hand the model its reasoning back on the next turn (it rides on
    # AIResponse.reasoning_state). A caller's own include list is kept and
    # extended.
    if not (ai_model.is_openai and ai_model.name.startswith("openai/")):
        return final_kwargs

    # Summary aliases influence routing but aren't Chat Completions parameters.
    summary = _reasoning_summary_alias(kwargs)
    if summary is not None:
        final_kwargs["reasoning_summary"] = summary
    if ai_model.use_responses_api or _uses_responses_bridge(ai_model.name, final_kwargs):
        final_kwargs.pop("store", None)
        final_kwargs.pop("include", None)
        caller_store = kwargs.get("store")
        extra_body = dict(final_kwargs.get("extra_body") or {})
        if extra_body.get("store") is None:
            extra_body["store"] = False if caller_store is None else caller_store
        include = []
        for value in (kwargs.get("include") or [], extra_body.get("include") or [], [REASONING_ENCRYPTED_INCLUDE]):
            include.extend(v for v in value if v not in include)
        extra_body["include"] = include
        final_kwargs["extra_body"] = extra_body
    else:
        final_kwargs.pop("reasoning_summary", None)
        # Older LiteLLM rejects xhigh on chat. Move it only after deciding the
        # route, since hiding the effort also hides summary-only Responses calls.
        if final_kwargs.get("reasoning_effort") == "xhigh":
            final_kwargs["extra_body"] = {**(final_kwargs.get("extra_body") or {}),
                                          "reasoning_effort": final_kwargs.pop("reasoning_effort")}
    return final_kwargs


# MAIN CALL FUNCTIONS
#--------------------

def audio_parts(value) -> list[dict]:
    """Find audio before importing LiteLLM's optional Responses bridge."""
    if isinstance(value, dict):
        if value.get("type") == "input_audio":
            return [value]
        value = tuple(value.values())
    if isinstance(value, (list, tuple)):
        return [part for item in value for part in audio_parts(item)]
    return []


def _asks_for_fps(value) -> bool:
    """Whether a ``file`` part anywhere in ``value`` names pictures a second."""
    if isinstance(value, dict):
        file = value.get("file")
        if isinstance(file, dict) and file.get("fps") is not None:
            return True
        value = tuple(value.values())
    return isinstance(value, (list, tuple)) and any(map(_asks_for_fps, value))


def _refuse_video_fps(model_alias: str, messages: list[dict], extra_body, direct_gemini: bool) -> None:
    """Every route but the direct Gemini one would leave ``fps`` out without a
    word, and the caller would take one picture a second for the rate it asked for.
    That route reads it from the messages only, and no route from ``extra_body``."""
    if _asks_for_fps(extra_body):
        message = "Pass a video with 'fps' in user_input, not in extra_body."
    elif not direct_gemini and _asks_for_fps(messages):
        message = (f"'fps' on a video needs a Gemini model on the direct SDK path. "
                   f"{model_alias} would not get it on this route.")
    else:
        return
    raise RouterError(code="UNSUPPORTED_MODALITY", message=message, details={"model": model_alias})


def _check_openai_audio(ai_model: AIModel, model_alias: str, messages: list[dict], extra_body=None) -> None:
    """Refuse audio an OpenAI model cannot hear or OpenAI would reject for size.

    Runs before any request, so a refused call costs nothing.
    """
    if not ai_model.is_openai:
        return
    parts = audio_parts(messages)
    if isinstance(extra_body, dict):
        for key in ("messages", "input"):
            if key in extra_body and (parts or audio_parts(extra_body[key])):
                raise RouterError(
                    code="INVALID_INPUT",
                    message="Pass audio in user_input or audio=, without overriding messages or input in extra_body.",
                )
    if not parts:
        return
    if not ai_model.supports_audio_input:
        # The registry also keys each model by its full provider/name.
        capable = sorted(alias for alias, model in MODEL_CONFIG.items()
                         if model.is_openai and model.supports_audio_input and "/" not in alias)
        raise RouterError(
            code="UNSUPPORTED_MODALITY",
            message=(f"{model_alias} cannot take audio input. OpenAI models that can: "
                     f"{', '.join(capable)}. Gemini models take audio too."),
            details={"model": model_alias, "audio_models": capable},
        )
    from .openai_responses import check_audio_size
    check_audio_size(parts)


def _uses_responses_bridge(model_name: str, kwargs: dict) -> bool:
    """Use LiteLLM's route decision, since Responses choices are output parts.

    Older LiteLLM releases do not expose the check. Explicit Responses routes
    remain identifiable there; an optional detection failure must not fail a call.
    """
    explicit = "/responses/" in model_name
    try:
        from litellm.main import responses_api_bridge_check
        model, provider, _, _ = litellm.get_llm_provider(model=model_name)
        bridge_kwargs = {
            "model": model, "custom_llm_provider": provider,
            "tools": kwargs.get("tools"), "reasoning_effort": kwargs.get("reasoning_effort"),
            "web_search_options": kwargs.get("web_search_options"),
        }
        # Newer LiteLLM also routes reasoning summaries without tools to Responses.
        if "reasoning_summary" in inspect.signature(responses_api_bridge_check).parameters:
            bridge_kwargs["reasoning_summary"] = _reasoning_summary_alias(kwargs)
        info, _ = responses_api_bridge_check(**bridge_kwargs)
        return explicit or info.get("mode") == "responses"
    except Exception as exc:
        # A wrong False here sends the call through LiteLLM's own bridge, which
        # stores the response at OpenAI and skips the router's content checks.
        logging.getLogger(__name__).warning(
            "Could not ask LiteLLM whether %s uses the Responses API (%s).",
            model_name, type(exc).__name__)
        return explicit


def _reasoning_summary_alias(kwargs: dict):
    """The reasoning summary a caller asked for: top level first, then extra_body.

    Same lookup as LiteLLM's ``peek_reasoning_summary_aliases``, which has moved
    between modules across releases.
    """
    for source in (kwargs, kwargs.get("extra_body")):
        if isinstance(source, dict):
            for key in ("reasoningSummary", "reasoning_summary"):
                if key in source:
                    return source[key]
    return None


REASONING_ENCRYPTED_INCLUDE = "reasoning.encrypted_content"


def _openai_reasoning_items(msg: dict) -> list[dict]:
    """OpenAI Responses ``reasoning`` input items from an assistant message's
    ``reasoning_state`` (see ``AIResponse.reasoning_state``).

    Only ``provider == "openai"`` entries that carry ``encrypted_content`` are
    replayed: with ``store: false`` the API can only resume reasoning from the
    encrypted blob, and an id-only item would 404. The dicts match LiteLLM's
    ``ChatCompletionReasoningItem``; its chat-to-Responses bridge emits each
    one as a ``reasoning`` input item right before the turn's function calls.
    """
    items = []
    for entry in msg.get("reasoning_state") or []:
        if (isinstance(entry, dict) and entry.get("provider") == "openai"
                and entry.get("kind") == "reasoning" and entry.get("encrypted_content")):
            items.append({
                "type": "reasoning",
                "id": entry.get("id"),
                "encrypted_content": entry["encrypted_content"],
                "summary": list(entry.get("summary") or []),
            })
    return items


def _check_tool_changes(ai_model: AIModel, model_alias: str, messages: list[dict], use_direct: bool) -> None:
    """Refuse a ``tool_changes`` message the model, the route or its place does not allow.

    ``{"role": "tool_changes", "add": [<entries as in tools=>], "remove": [<names>]}``
    changes the tools from that point of the conversation on, and everything
    in front of it can still be read from the cache. An added tool with the
    name of an earlier one replaces it.

    The rules are Anthropic's, and the same for OpenAI, so a conversation can
    change its model: behind a user or tool message, and in front of an
    assistant message or at the end. Runs before any request.
    """
    places = [i for i, message in enumerate(messages) if message.get("role") == "tool_changes"]
    if not places:
        return
    if not ai_model.supports_late_tools:
        raise RouterError(code="INVALID_INPUT",
                          message=f"{model_alias} does not take tool changes in the middle of a conversation.",
                          details={"role": "tool_changes"})
    if ai_model.is_anthropic and not use_direct:
        raise RouterError(code="INVALID_INPUT",
                          message="Tool changes need the direct Anthropic SDK path. Remove direct_sdk=False.",
                          details={"role": "tool_changes"})
    for i in places:
        add, remove = messages[i].get("add") or [], messages[i].get("remove") or []
        if (not (add or remove) or messages[i].get("content")
                or not isinstance(add, list) or not isinstance(remove, list)
                or not all(isinstance(name, str) and name for name in remove)
                or not all(isinstance(tool, dict) and tool.get("type") == "function"
                           and isinstance(tool.get("function"), dict) and tool["function"].get("name")
                           for tool in add)):
            raise RouterError(code="INVALID_INPUT",
                              message=("A tool_changes message needs function tools in 'add' or tool names in "
                                       "'remove', and no content."),
                              details={"role": "tool_changes"})
        before = messages[i - 1].get("role") if i else None
        after = messages[i + 1].get("role") if i + 1 < len(messages) else None
        if before not in ("user", "tool") or after not in ("assistant", None):
            raise RouterError(code="INVALID_INPUT",
                              message=("A tool_changes message must stand behind a user or tool message, and in "
                                       "front of an assistant message or at the end."),
                              details={"role": "tool_changes", "before": before, "after": after})


def without_cache_control(messages: list[dict]) -> list[dict]:
    """Copies of the messages without ``cache_control``, on the message or its content blocks."""
    def clean(value):
        if isinstance(value, dict) and "cache_control" in value:
            return {key: item for key, item in value.items() if key != "cache_control"}
        return value

    out = []
    for message in messages:
        message = clean(message)
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(isinstance(b, dict) and "cache_control" in b for b in content):
            message = {**message, "content": [clean(block) for block in content]}
        out.append(message)
    return out


def _prepare_messages_for_litellm(messages: list[dict], responses_bridge: bool) -> list[dict]:
    """Translate router-only history keys for ``litellm.completion``.

    - Direct-Gemini ``thought_signature`` on assistant tool_calls is dropped; a
      transcript that switched from direct Gemini to a LiteLLM model still
      carries it and it means nothing to other providers.
    - ``reasoning_state`` is dropped everywhere except on the OpenAI Responses
      bridge, where its OpenAI entries become LiteLLM ``reasoning_items`` so the
      model resumes its reasoning instead of redoing it. Plain chat/completions
      has no way to carry reasoning, and another provider's state is not ours
      to replay.

    Messages without any of these keys are returned as the same objects; the
    caller's transcript is never mutated.
    """
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list) and any(
                isinstance(tc, dict) and "thought_signature" in tc for tc in tool_calls):
            msg = {**msg, "tool_calls": [
                {k: v for k, v in tc.items() if k != "thought_signature"}
                if isinstance(tc, dict) else tc
                for tc in tool_calls]}
        if "reasoning_state" in msg:
            items = _openai_reasoning_items(msg) if responses_bridge and msg.get("role") == "assistant" else []
            msg = {k: v for k, v in msg.items() if k != "reasoning_state"}
            if items:
                msg["reasoning_items"] = items
        out.append(msg)
    return out



@retry(
    retry=retry_if_exception(_is_retryable_exception),
    wait=_retry_after_wait,
    stop=stop_after_attempt(3),
    reraise=True,
)
def _perform_completion(model_name: str, messages: list[dict], api_key: str | None = None, **kwargs):
    responses_bridge = model_name.startswith("openai/") and _uses_responses_bridge(model_name, kwargs)
    messages = _prepare_messages_for_litellm(messages, responses_bridge)
    ai_model = MODEL_CONFIG.get(model_name)
    if not responses_bridge and ai_model is not None and ai_model.supports_cache_breakpoints:
        # Breakpoints are sent on the Responses route only. LiteLLM 1.114 would
        # turn a caller's marker into one here, older versions drop it.
        messages = without_cache_control(messages)
    completion_kwargs = dict(model=model_name, messages=messages, **kwargs)
    if api_key:
        completion_kwargs["api_key"] = api_key
    request_start = time.perf_counter()
    if responses_bridge:
        from .openai_responses import complete_openai_responses
        response = complete_openai_responses(**completion_kwargs)
    else:
        response = litellm.completion(**completion_kwargs)

    # When streaming, collect all chunks and rebuild into a complete response
    # so callers always get a normal response object with .choices, .usage, etc.
    if kwargs.get("stream") and not responses_bridge:
        chunks = list(response)
        response = litellm.stream_chunk_builder(chunks, messages=messages)

    request_duration = time.perf_counter() - request_start
    # Responses choices represent parts of one output, including collected streams.
    if not isinstance(getattr(response, "_hidden_params", None), dict):
        response._hidden_params = {}
    response._hidden_params["router_responses_output_parts"] = responses_bridge
    return response, request_duration


def _completion_model_name(ai_model) -> str:
    """Return the LiteLLM route name without changing the canonical model id."""
    if not getattr(ai_model, "use_responses_api", False):
        return ai_model.name
    provider, separator, model = ai_model.name.partition("/")
    if not separator or not model:
        raise ValueError(f"Responses API model name must include a provider: {ai_model.name!r}")
    return f"{provider}/responses/{model}"


def _response_choices(response, ai_model=None):
    choices = list(getattr(response, "choices", None) or [])
    hidden = getattr(response, "_hidden_params", None)
    marker = hidden.get("router_responses_output_parts") if isinstance(hidden, dict) else None
    is_responses = marker is True or (
        marker is None and getattr(ai_model, "use_responses_api", False) is True
    )
    return choices if is_responses else choices[:1]


def _response_text(choices):
    return "\n".join(
        text for choice in choices
        if isinstance(text := getattr(getattr(choice, "message", None), "content", None), str) and text
    )


def _build_ai_response(
    response,
    request_duration_s: float | None = None,
    total_duration_s: float | None = None,
    ai_model=None,
) -> AIResponse:
    """Build AIResponse from LiteLLM completion response.

    LiteLLM's Responses-API bridge (completion_extras/litellm_responses_transformation,
    _convert_response_output_to_choices) emits one choice per output message
    part plus a separate trailing choice holding every function call. All
    output parts are merged in order. Ordinary chat choices are alternative
    completions, so only the first is selected there.
    """

    choices = _response_choices(response, ai_model)
    model_name = getattr(response, 'model', 'unknown')

    usage = getattr(response, 'usage', None)
    completion_details = getattr(usage, 'completion_tokens_details', None) if usage else None
    first_choice = choices[0] if choices else None
    message = getattr(first_choice, 'message', None) if first_choice else None

    content = _response_text(choices)
    merged_tool_calls = []
    reasoning_state = []
    for choice in choices:
        choice_message = getattr(choice, 'message', None)
        merged_tool_calls.extend(getattr(choice_message, 'tool_calls', None) or [])
    for item in getattr(response, 'router_openai_reasoning_items', None) or []:
        if item.get("encrypted_content"):
            reasoning_state.append({
                "provider": "openai", "kind": "reasoning",
                "id": item.get("id"), "encrypted_content": item["encrypted_content"],
                "summary": list(item.get("summary") or []),
            })
    finish_reason = getattr(first_choice, 'finish_reason', None)
    if merged_tool_calls:
        tool_calls = merged_tool_calls
        # The text choice says "stop" even when calls follow; a real stop
        # condition such as "length" or "content_filter" is kept.
        if finish_reason in (None, "stop"):
            finish_reason = "tool_calls"
    else:
        tool_calls = getattr(message, 'tool_calls', None)

    prompt_details = getattr(usage, 'prompt_tokens_details', None) if usage else None
    cache_read_tokens = getattr(prompt_details, 'cached_tokens', None) if prompt_details is not None else None
    if not isinstance(cache_read_tokens, int):
        cache_read_tokens = None
    cache_write_tokens = _cache_write_tokens(usage)

    # Compute cost safely (LiteLLM cost map, else router-level pricing fallback)
    computed_cost = _compute_response_cost(response, ai_model)
    
    # Extract grounding metadata for Gemini
    grounding_metadata = None
    if hasattr(response, 'vertex_ai_grounding_metadata'):
        grounding_metadata = response.vertex_ai_grounding_metadata
    
    # Extract safety ratings for Gemini
    safety_ratings = None
    if hasattr(response, 'vertex_ai_safety_results'):
        safety_ratings = response.vertex_ai_safety_results

    # Extract generated images (e.g., from Gemini image generation models)
    response_images = None
    if message is not None:
        raw_images = getattr(message, 'images', None)
        if raw_images:
            response_images = raw_images

    provider_fields = getattr(message, 'provider_specific_fields', None)
    refusal = getattr(message, 'refusal', None)
    if isinstance(refusal, str) and refusal:
        # Newer LiteLLM exposes chat refusal directly on Message. Preserve the
        # router's metadata contract without modifying the SDK-owned mapping.
        provider_fields = {**(provider_fields or {}), "refusal": refusal}

    return AIResponse(
        content=content or "",
        model=model_name,
        finish_reason=finish_reason,
        prompt_tokens=getattr(usage, 'prompt_tokens', None),
        completion_tokens=getattr(usage, 'completion_tokens', None),
        total_tokens=getattr(usage, 'total_tokens', None),
        reasoning_tokens=getattr(completion_details, 'reasoning_tokens', None),
        cost=computed_cost,
        duration_seconds=request_duration_s,
        total_duration_seconds=total_duration_s,
        grounding_metadata=grounding_metadata,
        safety_ratings=safety_ratings,
        images=response_images,
        tool_calls=tool_calls,
        function_call=getattr(message, 'function_call', None),
        provider_specific_fields=provider_fields,
        raw_response=response,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_state=reasoning_state or None,
    )


def _ask_ai_direct_gemini(ai_model: AIModel, messages: list[dict], api_key: str | None,
                          verbosity: str, rich_response: bool, config: dict | None,
                          kwargs: dict, max_attempts: int | None = None,
                          cancel_event=None) -> str | AIResponse:
    """Call Gemini via google-genai SDK directly, bypassing LiteLLM for lower latency."""
    if not api_key:
        api_key = resolve_secret("GEMINI_API_KEY", config)
    if not api_key:
        raise RouterError(
            code="MISSING_ENV",
            message="GEMINI_API_KEY is required for direct Gemini SDK calls.",
        )

    stream = kwargs.pop("stream", False)
    system_instruction, contents = _convert_messages_to_contents(messages)
    if not contents:
        # Empty text never becomes a Gemini part, so an all-empty conversation
        # has nothing to send (the SDK raises "contents are required").
        raise RouterError(
            code="INVALID_PARAM",
            message="Gemini needs at least one non-empty user, assistant, or tool message.",
        )
    gen_config, tools = _build_generate_config(ai_model, kwargs)

    _print_request_details(messages, kwargs, ai_model.name + " (direct)", verbosity)

    discarded: list = []
    try:
        if stream:
            stream_result = _call_gemini_direct_stream(
                model_name=ai_model.name,
                contents=contents,
                system_instruction=system_instruction,
                config=gen_config,
                tools=tools,
                api_key=api_key,
                timeout=kwargs.get("timeout"),
                max_attempts=max_attempts,
                cancel_event=cancel_event,
            )
            return safe_iterator(stream_result, RouterError, details={
                "provider": ai_model.provider, "model": ai_model.name, "direct_sdk": True})

        start_time = time.perf_counter()
        response, request_duration_s = _call_gemini_direct(
            model_name=ai_model.name,
            contents=contents,
            system_instruction=system_instruction,
            config=gen_config,
            tools=tools,
            api_key=api_key,
            discarded=discarded,
            max_attempts=max_attempts,
            cancel_event=cancel_event,
        )
        total_duration_s = time.perf_counter() - start_time

        ai_response = _build_gemini_response(response, ai_model.name, request_duration_s, total_duration_s,
                                             discarded=discarded)
        _print_gemini_response(ai_response, ai_model.name, verbosity, total_duration_s)

        if rich_response:
            return ai_response
        return ai_response.content

    except Exception as e:
        details = {"provider": ai_model.provider, "model": ai_model.name, "direct_sdk": True}
        if discarded:
            # Google bills the answers it called malformed, whatever ended the call.
            details.update(_discarded_attempts_details(discarded, ai_model.name))
        error = provider_error(e, RouterError, details=details)
    if verbosity != "none":
        print(f"ERROR calling {ai_model.name} (direct): {error.message}")
    raise error from None


def _ask_ai_direct_anthropic(ai_model: AIModel, messages: list[dict], api_key: str | None,
                             verbosity: str, rich_response: bool, config: dict | None,
                             kwargs: dict, enable_caching: bool = False,
                             max_attempts: int | None = None) -> str | AIResponse:
    """Call Anthropic via anthropic SDK directly, bypassing LiteLLM for lower latency."""
    if not api_key:
        api_key = resolve_secret("ANTHROPIC_API_KEY", config)
    if not api_key:
        raise RouterError(
            code="MISSING_ENV",
            message="ANTHROPIC_API_KEY is required for direct Anthropic SDK calls.",
        )

    stream = kwargs.pop("stream", False)
    system_prompt, converted_messages = _convert_messages_for_anthropic(messages)
    if enable_caching:
        system_prompt, converted_messages = _apply_cache_control(system_prompt, converted_messages)
    params, extra_headers = _build_create_params(
        ai_model, kwargs, tool_changes=any(msg["role"] == "tool_changes" for msg in messages))

    _print_request_details(messages, kwargs, ai_model.name + " (direct)", verbosity)

    try:
        if stream:
            stream_result = _call_anthropic_direct_stream(
                model_name=ai_model.name,
                messages=converted_messages,
                system_prompt=system_prompt,
                params=params,
                extra_headers=extra_headers,
                api_key=api_key,
                max_attempts=max_attempts,
            )
            return SafeStream(stream_result, RouterError, details={
                "provider": ai_model.provider, "model": ai_model.name, "direct_sdk": True})

        start_time = time.perf_counter()
        response, request_duration_s = _call_anthropic_direct(
            model_name=ai_model.name,
            messages=converted_messages,
            system_prompt=system_prompt,
            params=params,
            extra_headers=extra_headers,
            api_key=api_key,
            max_attempts=max_attempts,
        )
        total_duration_s = time.perf_counter() - start_time

        ai_response = _build_anthropic_response(response, ai_model.name, request_duration_s, total_duration_s)
        _print_anthropic_response(ai_response, ai_model.name, verbosity, total_duration_s)

        if rich_response:
            return ai_response
        return ai_response.content

    except Exception as e:
        error = provider_error(e, RouterError, details={"provider": ai_model.provider, "model": ai_model.name, "direct_sdk": True})
    if verbosity != "none":
        print(f"ERROR calling {ai_model.name} (direct): {error.message}")
    raise error from None


def _apply_cache_control_litellm(messages: list[dict]) -> list[dict]:
    """Add Anthropic cache_control breakpoints to OpenAI-format messages.

    LiteLLM passes cache_control through to Anthropic. Mirrors
    anthropic_direct._apply_cache_control: one breakpoint on the system
    message, one on the last content block of the last message.
    """
    # Cache settings belong to this request, not the caller's saved history.
    messages = deepcopy(messages)

    def _mark(msg: dict, cc: dict):
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = [{
                "type": "text",
                "text": content,
                "cache_control": cc,
            }]
        elif isinstance(content, list) and content and isinstance(content[-1], dict):
            content[-1]["cache_control"] = cc

    # Caller already placed breakpoints: respect their placement (LiteLLM
    # forwards cache_control), don't add the last-message one on top. A
    # "tool" message's own cache_control lands on the tool_result block in
    # LiteLLM's Anthropic transform, so it counts as a marker in order too.
    marked: list[dict] = []
    for msg in messages:
        if msg.get("role") == "system":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            marked.extend(b for b in content if isinstance(b, dict) and "cache_control" in b)
        if msg.get("role") == "tool" and "cache_control" in msg:
            marked.append(msg)
    caller_marked = bool(marked)

    # Anthropic requires TTLs in non-increasing order across breakpoints
    # (system before messages) and 400s otherwise: raise every marker ahead
    # of a 1h one, including the system breakpoint, to 1h.
    system_cc: dict = {"type": "ephemeral"}
    if _raise_ttls_before_1h(marked):
        system_cc["ttl"] = "1h"

    for msg in messages:
        if msg.get("role") == "system":
            _mark(msg, system_cc)
            break

    if messages and messages[-1].get("role") != "system" and not caller_marked:
        _mark(messages[-1], {"type": "ephemeral"})

    return messages


@overload
def ask_ai(
    model_alias: str,
    user_input: str | list[dict],
    system_message: str = None,
    verbosity: str = 'none',
    rich_response: Literal[False] = False,
    config: dict | None = None,
    images: list[str] | None = None,
    audio: list[str] | None = None,
    files: list[GeminiFileRef] | None = None,
    direct_sdk: bool | None = None,
    enable_caching: bool = False,
    video: list[str | GeminiFileRef] | None = None,
    *,
    max_attempts: int | None = None,
    cancel_event: threading.Event | None = None,
    **kwargs
) -> str: ...

@overload
def ask_ai(
    model_alias: str,
    user_input: str | list[dict],
    system_message: str = None,
    verbosity: str = 'none',
    rich_response: Literal[True] = ...,
    config: dict | None = None,
    images: list[str] | None = None,
    audio: list[str] | None = None,
    files: list[GeminiFileRef] | None = None,
    direct_sdk: bool | None = None,
    enable_caching: bool = False,
    video: list[str | GeminiFileRef] | None = None,
    *,
    max_attempts: int | None = None,
    cancel_event: threading.Event | None = None,
    **kwargs
) -> AIResponse: ...

def ask_ai(model_alias: str, user_input: str | list[dict], system_message: str = None, verbosity: str = 'none', rich_response: bool = False, config: dict | None = None, images: list[str] | None = None, audio: list[str] | None = None, files: list[GeminiFileRef] | None = None, direct_sdk: bool | None = None, enable_caching: bool = False, video: list[str | GeminiFileRef] | None = None, *, max_attempts: int | None = None, cancel_event: threading.Event | None = None, **kwargs) -> str | AIResponse:

    verbosity = verbosity.lower()
    if verbosity not in ['none', 'response', 'info', 'debug']:
        print(f"WARNING: Invalid verbosity '{verbosity}'. Must be 'none', 'response', 'info', or 'debug'.\nSetting to 'response'.")
        verbosity = 'response'

    # timeout is seconds per HTTP attempt on every path. None means "not set".
    if "timeout" in kwargs:
        timeout = kwargs["timeout"]
        if timeout is None:
            del kwargs["timeout"]
        elif type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise RouterError(code="INVALID_PARAM", message="timeout must be a finite positive number or None")

    # max_attempts is the total number of HTTP requests for this call, the first
    # included. None keeps each path's own retries.
    if max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1):
        raise RouterError(code="INVALID_PARAM", message="max_attempts must be a positive integer or None")

    # These helpers will raise RouterError on failure
    ai_model = resolve_model_alias(model_alias)
    _check_provider_key(ai_model, config, verbosity)
    if (video or files) and not ai_model.is_gemini:
        raise RouterError(
            code="UNSUPPORTED_MODALITY",
            message=(f"'{'video' if video else 'files'}' needs a Gemini model; {model_alias} "
                     "cannot read video or Gemini Files API uploads through the router."),
        )
    messages = _construct_messages(user_input, system_message, images=images, audio=audio, files=files, video=video)
    _check_openai_audio(ai_model, model_alias, messages, kwargs.get("extra_body"))

    api_key = _resolve_api_key(ai_model, config)

    # Direct SDK path for Gemini models (bypasses LiteLLM overhead).
    # direct_sdk=True/False overrides the model default; None falls back to ai_model.use_direct_sdk.
    use_direct = direct_sdk if direct_sdk is not None else ai_model.use_direct_sdk
    _check_tool_changes(ai_model, model_alias, messages, use_direct)
    _refuse_video_fps(model_alias, messages, kwargs.get("extra_body"), use_direct and ai_model.is_gemini)
    if cancel_event is not None:
        if not (use_direct and ai_model.is_gemini):
            # The retries of the other routes sit inside their SDKs, out of its reach.
            raise RouterError(code="INVALID_PARAM", message=(
                f"cancel_event works on the direct Gemini path only, not for {model_alias}. "
                "Elsewhere set max_attempts=1 and retry in your own code."))
        if cancel_event.is_set():
            raise RouterError(code="CANCELLED", message="Cancelled before a request was sent.")
    if use_direct and ai_model.is_gemini:
        return _ask_ai_direct_gemini(ai_model, messages, api_key, verbosity, rich_response, config, kwargs,
                                     max_attempts=max_attempts, cancel_event=cancel_event)

    if use_direct and ai_model.is_anthropic:
        return _ask_ai_direct_anthropic(ai_model, messages, api_key, verbosity, rich_response, config, kwargs,
                                        enable_caching=enable_caching, max_attempts=max_attempts)

    if ai_model.is_anthropic and audio_parts(messages):
        # LiteLLM silently drops audio when converting a Claude request.
        raise RouterError(code="UNSUPPORTED_MODALITY", message="Anthropic models do not support audio inputs.")

    # Anthropic prompt caching is opt-in (unlike OpenAI/Gemini/xAI, which cache
    # automatically). enable_caching only affects Anthropic models; it is a
    # no-op for every other provider.
    if enable_caching and ai_model.is_anthropic:
        messages = _apply_cache_control_litellm(messages)

    # Swap and filter out parameters for the target model
    kwargs = _handle_model_specific_params(ai_model, kwargs)

    # Some Gemini thinking levels only exist on the direct SDK path; LiteLLM fails
    # on them inside its own parameter mapping with an unrelated-looking error.
    if ai_model.is_gemini and kwargs.get("reasoning_effort") in _GEMINI_DIRECT_ONLY_EFFORTS:
        raise RouterError(
            code="INVALID_PARAM",
            message=(f"'reasoning_effort' '{kwargs['reasoning_effort']}' for {model_alias} needs the "
                     "direct Gemini SDK path. Remove direct_sdk=False."),
        )

    # Custom OpenAI-compatible endpoints (e.g., Meta Model API) need their base URL
    # forwarded to litellm.completion. Added after param filtering since api_base is
    # routing config, not a model sampling param.
    if ai_model.api_base:
        kwargs["api_base"] = ai_model.api_base

    completion_model_name = _completion_model_name(ai_model)
    _print_request_details(messages, kwargs, completion_model_name, verbosity)

    perform = _perform_completion
    if max_attempts is not None:
        # The OpenAI SDK inside LiteLLM sends up to 3 requests per call. Switch
        # that off so max_attempts counts every request. Same retry predicate
        # and wait as the decorator; only the attempt count changes.
        kwargs["max_retries"] = _NoSDKRetries(0)
        if ai_model.provider in _MAX_RETRIES_NEEDS_ALLOWING:
            kwargs["allowed_openai_params"] = [*(kwargs.get("allowed_openai_params") or []), "max_retries"]
        perform = _perform_completion.retry_with(stop=stop_after_attempt(max_attempts))

    try:
        start_time = time.perf_counter()
        response, request_duration_s = perform(
            model_name=completion_model_name,
            messages=messages,
            api_key=api_key,
            **kwargs
        )
        total_duration_s = time.perf_counter() - start_time

        content = _response_text(_response_choices(response, ai_model))
        _print_response_details(response, verbosity, total_duration_s, ai_model=ai_model)

        if rich_response:
            return _build_ai_response(response, request_duration_s, total_duration_s, ai_model=ai_model)
        return content

    except RouterError as e:
        # Raised by the router before sending; its message is ours, not the provider's.
        error = e
    except Exception as e:
        error = provider_error(e, RouterError, details={"provider": ai_model.provider, "model": ai_model.name})
    if verbosity != "none":
        print(f"ERROR calling {ai_model.name}: {error.message}")
    raise error from None
