"""TypeSafe's typed evaluation API. This endpoint does not generate text."""

import base64
import binascii
import math
import os
import threading
import time
from http.cookiejar import DefaultCookiePolicy

import requests
from requests.adapters import HTTPAdapter
from requests.utils import DEFAULT_CA_BUNDLE_PATH, extract_zipped_paths
from tenacity import Retrying, retry_if_exception, stop_after_attempt
from urllib3.util.ssl_ import create_urllib3_context

from .errors import call_provider
from .model_config import resolve_classification_alias
from .response import ClassificationResponse
from .utils import RouterError, _is_retryable_exception, _retry_after_wait, _parse_retry_after_seconds, resolve_secret


_ENDPOINT = "https://api.typesafe.ai/v1/systemone"

# Connections to the endpoint are kept open and shared by every thread, and
# the CA certificate list is read once per process. A new connection per call
# reread that list from disk each time (about 0.2 s, one at a time across
# threads), so a fan-out of 64 callers queued for seconds with sockets already
# open and the provider closed the ones that had not started TLS in 15 s.
#: Idle connections kept for reuse. More callers than this still get a
#: connection; the extra ones are closed after their request.
_MAX_IDLE_CONNECTIONS = 64

_transport_lock = threading.Lock()
_session = None
_session_pid = None
_tls_context = None
_tls_context_source = None


def _ca_bundle_path():
    """The CA file requests itself trusts when ``verify`` is True."""
    return extract_zipped_paths(DEFAULT_CA_BUNDLE_PATH)


def _shared_tls_context():
    """One verifying TLS context holding the default CA list, or None.

    None (no usable CA file) leaves certificate handling to requests, which
    reports the missing bundle itself.
    """
    global _tls_context, _tls_context_source
    path = _ca_bundle_path()
    context = _tls_context
    if context is not None and _tls_context_source == path:
        return context
    with _transport_lock:
        if _tls_context is None or _tls_context_source != path:
            if not path or not os.path.isfile(path):
                return None
            context = create_urllib3_context()
            context.load_verify_locations(cafile=path)
            _tls_context, _tls_context_source = context, path
        return _tls_context


class _SharedContextAdapter(HTTPAdapter):
    """HTTPAdapter whose default-trust HTTPS pools share one TLS context.

    requests points every pool at the CA file, and urllib3 then loads that
    file for each new connection. For the default trust (``verify`` True, no
    client certificate) the pool gets the preloaded context instead, which
    verifies the same certificates. Any other ``verify`` value keeps
    requests' own handling.
    """

    def cert_verify(self, conn, url, verify, cert):
        if verify is True and not cert and url.lower().startswith("https"):
            context = _shared_tls_context()
            if context is not None:
                conn.cert_reqs = "CERT_REQUIRED"
                conn.ca_certs = None
                conn.ca_cert_dir = None
                conn.conn_kw["ssl_context"] = context
                return
        super().cert_verify(conn, url, verify, cert)


def _http():
    """The process-wide session every classification request goes through.

    Built once behind a lock and again in a forked child, which must not
    share its parent's sockets. Credentials travel per request, never on the
    session, and cookies are refused so no state carries between calls.
    """
    global _session, _session_pid
    pid = os.getpid()
    session = _session
    if session is not None and _session_pid == pid:
        return session
    with _transport_lock:
        if _session is None or _session_pid != pid:
            session = requests.Session()
            session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
            adapter = _SharedContextAdapter(pool_connections=4, pool_maxsize=_MAX_IDLE_CONNECTIONS)
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            _session, _session_pid = session, pid
        return _session


def _close_connections():
    """Drop the shared session and its idle connections; the next call rebuilds it."""
    global _session, _session_pid
    with _transport_lock:
        session, _session, _session_pid = _session, None, None
    if session is not None:
        session.close()


def _certificate_problem(exc):
    """True when a TLS failure is about the certificate, not a dropped connection.

    Read for sorting only; the text is never copied into an error.
    """
    try:
        text = str(exc).lower()
    except Exception:
        return True
    return "certificate" in text or "hostname" in text


def _json_value(value):
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_json_value(v) for v in value)
    if type(value) is dict:
        return all(type(k) is str and _json_value(v) for k, v in value.items())
    return False


def _description(value):
    return type(value) in (str, dict, list) and bool(value) and _json_value(value)


def _validate(state, questions):
    # Do not echo caller data in validation errors, including cyclic objects.
    try:
        valid_state = type(state) in (str, dict, list) and _json_value(state)
        valid_json = _json_value(questions)
    except RecursionError:
        valid_state = valid_json = False
    if not valid_state:
        raise RouterError("INVALID_INPUT", "State must contain JSON text or structured data.")
    if not valid_json or not isinstance(questions, dict) or not questions:
        raise RouterError("INVALID_INPUT", "Questions must be a nonempty map of typed questions.")
    for key, question in questions.items():
        if not key or not isinstance(question, dict):
            raise RouterError("INVALID_INPUT", "Each question needs a nonempty string ID and an object.")
        kind = question.get("type")
        if kind not in ("choice", "score", "noul", "box") or not _description(question.get("instructions")):
            raise RouterError("INVALID_INPUT", "Questions require choice, score, noul, or box type and instructions.")
        if set(question) - {"type", "instructions", "criteria"}:
            raise RouterError("INVALID_INPUT", "Unsupported question field.")
        criteria = question.get("criteria")
        if kind == "choice":
            valid = (isinstance(criteria, dict) and 2 <= len(criteria) <= 255
                     and all(k and (v is None or _description(v)) for k, v in criteria.items()))
        elif kind == "score":
            valid = isinstance(criteria, list) and 2 <= len(criteria) <= 10 and all(_description(v) for v in criteria)
        elif kind == "box":
            # Box questions locate one region inside an image asset and take no criteria.
            valid = "criteria" not in question
        else:
            valid = "criteria" not in question or (
                isinstance(criteria, dict) and bool(criteria)
                and not set(criteria) - {"true", "false"}
                and all(_description(v) for v in criteria.values()))
        if not valid:
            raise RouterError("INVALID_INPUT", "Invalid criteria for the question type.")


def _validate_assets(assets):
    if assets is None:
        return
    if not isinstance(assets, dict) or not assets:
        raise RouterError("INVALID_INPUT", "Assets must be a nonempty image map or None.")
    for key, asset in assets.items():
        valid = (isinstance(key, str) and bool(key.strip()) and isinstance(asset, dict)
                 and set(asset) == {"type", "format", "data_base64"}
                 and asset["type"] == "image"
                 and asset["format"] in ("png", "jpg", "jpeg")
                 and isinstance(asset["data_base64"], str) and bool(asset["data_base64"]))
        if valid:
            try:
                valid = bool(base64.b64decode(asset["data_base64"], validate=True))
            except (ValueError, binascii.Error):
                valid = False
        if not valid:
            raise RouterError("INVALID_INPUT", "Each asset requires an ID, image type, PNG/JPEG format and base64 data.")


def _retryable(exc):
    # TypeSafe documents 529 as temporary overload; reuse shared 503 handling.
    if getattr(exc, "status_code", None) == 529:
        proxy = requests.HTTPError()
        proxy.status_code = 503
        proxy.headers = exc.headers
        return _is_retryable_exception(proxy)
    return _is_retryable_exception(exc)


def _wait(retry_state):
    exc = retry_state.outcome.exception()
    if getattr(exc, "status_code", None) == 529:
        # Only the retry helper sees this controlled status; retain 529 in errors.
        original = exc.status_code
        try:
            exc.status_code = 503
            return _retry_after_wait(retry_state)
        finally:
            exc.status_code = original
    return _retry_after_wait(retry_state)


def _request(payload, api_key, timeout):
    headers = {"Authorization": f"Bearer {api_key}"}
    if "assets" in payload:
        headers["TypeSafe-Danger-Zone-Images"] = "true"
    dropped = False
    try:
        response = _http().post(_ENDPOINT, json=payload, headers=headers,
                                timeout=timeout, allow_redirects=False)
    except requests.exceptions.SSLError as exc:
        if _certificate_problem(exc):
            raise
        dropped = True
    if dropped:
        # The peer closed or corrupted the secure connection (for example an
        # EOF during the handshake). That is a connection failure like any
        # other: retryable, category "connection". A fresh blank error, raised
        # outside the except block, carries none of the provider's text.
        raise requests.ConnectionError()
    with response:
        if response.status_code != 200:
            exc = requests.HTTPError()
            exc.status_code = response.status_code
            exc.headers = dict(response.headers)
            # Preserve only the machine-readable code for quota-aware retries.
            try:
                error = response.json().get("error", {})
                if isinstance(error, dict):
                    exc.code = error.get("code") or error.get("type")
            except (ValueError, AttributeError):
                pass
            raise exc
        return response.json()


def _number(value, maximum=1):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= maximum


#: Box answers give edges as fractions of the image, measured from the top-left corner.
_BOX_EDGES = frozenset({"top", "bottom", "left", "right"})


#: Decimal places the provider rounds probabilities and score answers to.
#: Every tolerance below is derived from this, because a value rounded to two
#: places cannot be checked more precisely than the rounding itself allows.
_ANSWER_DECIMALS = 2
_HALF_ULP = 0.5 * 10 ** -_ANSWER_DECIMALS


def _sum_tolerance(options):
    """How far a rounded distribution's sum may honestly sit from 1.

    Each of the ``options`` probabilities is rounded independently, so it
    carries up to half a unit in the last place of error and the reported sum
    can miss 1 by ``options * half_ulp``. A six-level score routinely comes
    back summing to 0.99; demanding 1.000 +/- 0.001 rejected those real answers
    as a malformed provider response. The test that survives is whether SOME
    valid distribution rounds to the reported numbers, which is exactly this
    bound.
    """
    return _HALF_ULP * options


def _score_tolerance(levels):
    """Largest honest gap between a reported score and its probabilities.

    The score is the probability-weighted mean of the level numbers, but the
    caller only ever sees rounded probabilities, so recomputing the mean from
    them cannot reproduce the reported score exactly. The rounding errors sum
    to roughly zero, so the worst case shifts half a unit in the last place off
    the lowest levels onto the highest: ``half_ulp * floor(levels ** 2 / 4)``.
    One more half ulp covers the score's own rounding.

    For a six-level score that is 0.05, eight times what a flat
    ``0.001 * levels`` rule allowed. Real answers drift by up to 0.04, so the
    flat rule failed roughly a third of live requests. A genuinely
    contradictory score is still caught.
    """
    return _HALF_ULP * (levels ** 2 // 4) + _HALF_ULP


def _parse(data, questions, model):
    # A malformed success is a provider failure, never a fabricated decision.
    if not isinstance(data, dict) or not isinstance(data.get("model"), str) or not data["model"]:
        raise ValueError("Malformed evaluation response")
    answers = data.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError("Mismatched answer IDs")
    for key, question in questions.items():
        answer = answers[key]
        kind = question["type"]
        if not isinstance(answer, dict) or answer.get("type") != kind:
            raise ValueError("Mismatched answer type")
        if kind == "noul":
            if not _number(answer.get("noul")):
                raise ValueError("Invalid boolean probability")
            continue
        if kind == "box":
            box = answer.get("box")
            confidence = answer.get("confidence")
            if ("confidence" not in answer or not isinstance(box, dict) or set(box) != _BOX_EDGES
                    or not all(_number(box[edge]) for edge in _BOX_EDGES)
                    or not box["left"] < box["right"] or not box["top"] < box["bottom"]
                    or not (confidence is None or _number(confidence))):
                raise ValueError("Invalid box")
            continue
        expected = set(question["criteria"]) if kind == "choice" else {
            str(i) for i in range(len(question["criteria"]))}
        probabilities = answer.get("probabilities")
        if (not isinstance(probabilities, dict) or set(probabilities) != expected
                or not all(_number(p) for p in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1,
                                    abs_tol=_sum_tolerance(len(expected)))
                or not _number(answer.get("confidence"))):
            raise ValueError("Invalid probability distribution")
        if kind == "choice":
            choice = answer.get("choice")
            if (not isinstance(choice, str) or choice not in expected
                    or probabilities[choice] < max(probabilities.values())):
                raise ValueError("Invalid selected option")
        else:
            legend = answer.get("legend")
            if (not _number(answer.get("score"), len(expected) - 1)
                    or not isinstance(legend, dict) or set(legend) != expected
                    or not all(_description(v) for v in legend.values())):
                raise ValueError("Invalid score or legend")
            weighted = sum(int(k) * p for k, p in probabilities.items())
            if not math.isclose(answer["score"], weighted,
                                abs_tol=_score_tolerance(len(expected))):
                raise ValueError("Score contradicts probabilities")
    usage = data.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise ValueError("Invalid usage")
    counts = [(usage or {}).get(k) for k in ("input_tokens", "output_tokens")]
    if any(v is not None and (type(v) is not int or v < 0) for v in counts):
        raise ValueError("Invalid token count")
    return ClassificationResponse(
        answers=answers, model=data["model"], input_tokens=counts[0], output_tokens=counts[1],
        cost=_cost(counts, model),
    )


def _cost(counts, model):
    """USD from both token rates; None when a billed count is unreported."""
    billed = list(zip(counts, (model.input_cost_per_million, model.output_cost_per_million)))
    if all(c is None for c, _ in billed) or any(c is None and rate for c, rate in billed):
        return None
    return sum((c or 0) * rate for c, rate in billed) / 1_000_000


def classify(model: str, state: str | dict | list, questions: dict, *,
             config: dict | None = None, timeout: float = 30,
             assets: dict | None = None, max_attempts: int = 3) -> ClassificationResponse:
    """Evaluate choice, score, noul, and box questions through TypeSafe.

    ``jev`` pins 1.13.0; ``jev-1.13.0`` and ``jev-1.14.0`` pin by full id;
    ``jev-latest`` follows provider upgrades. Credentials come from
    ``config['typesafe_api_key']`` or TYPESAFE_API_KEY when config is None.
    Timeout is per HTTP attempt. max_attempts includes the first request;
    use 1 when the caller owns retries and cancellation.
    Context limits are provider-enforced, using the provider's tokenizer.
    Optional base64 image assets enable the provider's image preview header.
    Reference their IDs in state, instructions or criteria. Image availability
    is provider-enforced. TypeSafe counts image tokens in input_tokens and
    bills them at the text input rate, so cost covers images too.
    """
    selected = resolve_classification_alias(model)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise RouterError("INVALID_PARAM", "Timeout must be a finite positive number.")
    if type(max_attempts) is not int or max_attempts < 1:
        raise RouterError("INVALID_PARAM", "max_attempts must be a positive integer.")
    if config is not None and not isinstance(config, dict):
        raise RouterError("INVALID_PARAM", "Config must be a dictionary or None.")
    _validate(state, questions)
    _validate_assets(assets)
    # A config dict, when given, is the only credential source.
    api_key = config.get("typesafe_api_key") if config is not None else resolve_secret("TYPESAFE_API_KEY")
    if not isinstance(api_key, str) or not api_key.strip():
        raise RouterError("MISSING_ENV", "TYPESAFE_API_KEY or config typesafe_api_key is required.")
    payload = {"model": selected.name, "state": state, "questions": questions}
    if assets is not None:
        payload["assets"] = assets
    started = time.perf_counter()
    request = Retrying(retry=retry_if_exception(_retryable), wait=_wait,
                       stop=stop_after_attempt(max_attempts), reraise=True)
    details = {"provider": selected.provider, "model": selected.name, "operation": "classify"}

    def send():
        try:
            return request(_request, payload, api_key, timeout)
        except Exception as exc:
            details["retryable"] = bool(_retryable(exc))
            delay = _parse_retry_after_seconds(getattr(exc, "headers", None))
            if details["retryable"] and delay is not None and math.isfinite(delay) and 0 <= delay <= 120:
                details["retry_after_seconds"] = delay
            raise

    result = call_provider(
        lambda: _parse(send(), questions, selected),
        RouterError, details=details,
    )
    result.duration_seconds = time.perf_counter() - started
    return result
