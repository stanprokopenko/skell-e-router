"""TypeSafe's typed evaluation API. This endpoint does not generate text."""

import base64
import binascii
import json
import math
import os
import socket
import ssl
import sys
import threading
import time
from http.cookiejar import DefaultCookiePolicy

import requests
from requests.adapters import HTTPAdapter
from requests.utils import DEFAULT_CA_BUNDLE_PATH, extract_zipped_paths
from tenacity import Retrying, retry_if_exception, stop_after_attempt
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ReadTimeoutError
from urllib3.util.ssl_ import create_urllib3_context

from .errors import MalformedProviderSuccess, ProviderTLSError, call_provider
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


# A request is sent again only when the provider cannot have received it. The
# provider has no idempotency key and bills an answered request, so a request
# that may have arrived is never repeated on a guess. The connection classes
# below record, per thread, how far the current exchange got:
#   None   the pool never reached one of these connections (unknown: treated
#          as sent)
#   False  a connection is being opened (TCP, proxy tunnel, TLS handshake);
#          no byte of the request has been written
#   True   the request has started to go out on an open connection
_exchange = threading.local()

#: A kept connection is reused only within this many seconds of its last
#: request; an older one is closed and reopened before it is used. A connection that died while idle (the PC slept, the network
#: changed, a router dropped it) shows no sign of it until something is
#: written to it, and a failure after the write cannot be resent. Reopening
#: costs one TLS handshake. Callers that send in bursts reuse within
#: milliseconds; TypeSafe kept idle connections for over 330 s.
_REUSE_WITHIN_SECONDS = 30.0


def _clock():
    # Both clocks: the monotonic one stops while some systems sleep, the
    # wall clock can be set back.
    return time.monotonic(), time.time()


def _idle_too_long(used_at, now):
    return used_at is not None and (
        now[0] - used_at[0] > _REUSE_WITHIN_SECONDS
        or abs(now[1] - used_at[1]) > _REUSE_WITHIN_SECONDS
    )


class _Watch:
    """One exchange's deadline: when it passes, the connection is cut."""

    __slots__ = ("deadline", "connection", "expired")

    def __init__(self, deadline):
        self.deadline = deadline
        self.connection = None
        self.expired = False


class _Watchdog:
    """Ends exchanges that are still running at their deadline.

    requests' own timeout only limits the gap between two reads, so an
    answer that arrives a byte at a time never times out and holds its
    caller, and the caller's place in any limit, for as long as the sender
    likes. One daemon thread shuts the socket of an exchange that passes its
    deadline, which fails the blocked read at once. The connection is cut
    only while it still belongs to that exchange (``_attach`` and
    ``_detach`` under the same lock), never after the pool took it back.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._watches = set()
        self._thread = None

    def add(self, watch):
        with self._cond:
            self._watches.add(watch)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, name="classify-deadline", daemon=True)
                self._thread.start()
            self._cond.notify()

    def discard(self, watch):
        with self._cond:
            self._watches.discard(watch)

    def attach(self, connection, watch):
        with self._cond:
            connection._watch = watch
            if watch is not None:
                watch.connection = connection

    def detach(self, connection):
        with self._cond:
            connection._watch = None

    def _run(self):
        while True:
            with self._cond:
                while not self._watches:
                    self._cond.wait()
                now = time.monotonic()
                due = [watch for watch in self._watches if watch.deadline <= now]
                for watch in due:
                    self._watches.discard(watch)
                    watch.expired = True
                    connection = watch.connection
                    sock = getattr(connection, "sock", None)
                    if sock is not None and getattr(connection, "_watch", None) is watch:
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                if not due:
                    nearest = min(watch.deadline for watch in self._watches)
                    self._cond.wait(min(max(nearest - now, 0.01), 0.25))


_watchdog = _Watchdog()


class _TrackedConnection:
    """Mixin: records the exchange phase and ties the connection to its deadline."""

    _used_at = None
    _watch = None

    def connect(self):
        _exchange.sent = False
        self._used_at = None
        super().connect()

    def request(self, *args, **kwargs):
        if self.sock is None:
            self.connect()
        watch = getattr(_exchange, "watch", None)
        _watchdog.attach(self, watch)
        if watch is not None and watch.expired:
            # The deadline passed while the connection was opening.
            raise TimeoutError()
        self._used_at = _clock()
        _exchange.sent = True
        return super().request(*args, **kwargs)


class _TrackedHTTPConnection(_TrackedConnection, HTTPConnection):
    pass


class _TrackedHTTPSConnection(_TrackedConnection, HTTPSConnection):
    pass


class _TrackedPool:
    """Mixin: hands out no connection kept too long, and frees a returned
    connection from its exchange's deadline."""

    def _get_conn(self, timeout=None):
        connection = super()._get_conn(timeout)
        if (connection is not None and getattr(connection, "sock", None) is not None
                and _idle_too_long(getattr(connection, "_used_at", None), _clock())):
            # Closed here, before the pool prepares it, so the pool reopens
            # it the normal way (including a proxy tunnel).
            connection.close()
        return connection

    def _put_conn(self, connection):
        if connection is not None:
            _watchdog.detach(connection)
        super()._put_conn(connection)


class _TrackedHTTPPool(_TrackedPool, HTTPConnectionPool):
    ConnectionCls = _TrackedHTTPConnection


class _TrackedHTTPSPool(_TrackedPool, HTTPSConnectionPool):
    ConnectionCls = _TrackedHTTPSConnection


_POOL_CLASSES = {"http": _TrackedHTTPPool, "https": _TrackedHTTPSPool}


class _SharedContextAdapter(HTTPAdapter):
    """HTTPAdapter whose default-trust HTTPS pools share one TLS context.

    requests points every pool at the CA file, and urllib3 then loads that
    file for each new connection. For the default trust (``verify`` True, no
    client certificate) the pool gets the preloaded context instead, which
    verifies the same certificates. Any other ``verify`` value keeps
    requests' own handling.

    Its pools, direct and through an HTTP proxy, are the tracked pools
    above. A SOCKS proxy keeps its own connection classes, so an
    exchange through one is never known to be unsent and is never resent.
    """

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = _POOL_CLASSES

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        manager = super().proxy_manager_for(proxy, **proxy_kwargs)
        if not proxy.lower().startswith("socks"):
            manager.pool_classes_by_scheme = _POOL_CLASSES
        return manager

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


def _reset_transport_after_fork():
    # A fork inherits the parent's sockets and locks held by threads that do
    # not exist in the child: start from nothing.
    global _transport_lock, _session, _session_pid, _tls_context, _tls_context_source, _watchdog
    _transport_lock = threading.Lock()
    _session = _session_pid = None
    _tls_context = _tls_context_source = None
    _watchdog = _Watchdog()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_transport_after_fork)


def _wrapped(exc, outer=None):
    """``exc`` and the errors it wraps (args, reason, cause, context).

    ``outer`` is the error the caller was already handling when the attempt
    began. Python makes it the ``__context__`` of whatever is raised below
    that handler, so the walk stops there: it is not part of this failure,
    and neither is anything it wraps. Chains made during the attempt are
    walked as before.
    """
    seen = set()
    pending = [exc]
    while pending and len(seen) < 16:
        current = pending.pop()
        if (not isinstance(current, BaseException) or id(current) in seen
                or current is outer):
            continue
        seen.add(id(current))
        yield current
        pending.extend(getattr(current, "args", ()) or ())
        pending.extend((getattr(current, "reason", None), current.__cause__, current.__context__))


#: What a TLS failure wraps when the peer or the network cut the connection.
_TLS_DROPS = (ssl.SSLEOFError, ssl.SSLZeroReturnError, ConnectionError, TimeoutError)


def _tls_drop(exc, outer=None):
    """True when a TLS failure is a connection that was cut, not a refusal.

    Only a cut is worth another try. Every other TLS failure stays the same
    on the next attempt: a certificate that does not verify, a hostname
    that does not match, a protocol version or cipher the two sides do not
    share. Sorted by class only; no text is read or copied. ``outer`` is
    the caller's own error, left out of the search (``_wrapped``).
    """
    return any(isinstance(error, _TLS_DROPS) for error in _wrapped(exc, outer))


def _transport_failure(exc, sent, expired, outer=None):
    """The fresh, blank error that stands for a failed exchange, or None.

    Blank so none of the provider's or the network's text travels with it.
    ``sent`` is the exchange phase (module comment): only False, a
    connection still being opened, means no byte of the request was
    written, and only that failure is retryable. Anything later, or
    unknown, is marked ``request_sent`` and is never sent again, because
    the provider may have received, answered and billed it. A TLS failure
    that is not a cut connection is a ``ProviderTLSError`` unless the
    request had already gone out. ``expired`` says the exchange hit its
    deadline, which reads as a timeout whatever the cut looked like.
    ``outer`` is the error that was already being handled when the attempt
    began: a caller's unrelated timeout must not make this failure read as
    one. None leaves ``exc`` to the general handling (not retryable).
    """
    if (isinstance(exc, requests.exceptions.SSLError) and sent is not True
            and not expired and not _tls_drop(exc, outer)):
        return ProviderTLSError()
    # A read timeout while the body is streamed arrives wrapped in a
    # connection error, so the wrapped classes are checked too.
    timed_out = expired or isinstance(exc, requests.Timeout) or any(
        isinstance(error, (ReadTimeoutError, TimeoutError)) for error in _wrapped(exc, outer))
    if not timed_out and not isinstance(
            exc, (requests.ConnectionError, requests.exceptions.ChunkedEncodingError)):
        return None
    if sent is False:
        return requests.ConnectTimeout() if timed_out else requests.ConnectionError()
    failure = requests.ReadTimeout() if timed_out else requests.ConnectionError()
    failure.request_sent = True
    return failure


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
    # A request the provider may have received is never sent again.
    if getattr(exc, "request_sent", False):
        return False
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


def _bearer(api_key):
    """Explicit request auth: the caller's key always wins.

    Without an ``auth`` argument requests looks the host up in the user's
    netrc file and would replace the Authorization header with that entry.
    """
    def apply(request):
        request.headers["Authorization"] = f"Bearer {api_key}"
        return request
    return apply


def _status_error(response):
    """The error for a non-200 answer, built from its status line and headers.

    The status is read before the body, so a refusal is reported as what it
    is even when its body is slow or never arrives. Only a 429's body is
    read, for the machine-readable code that tells a used-up quota from a
    rate limit; a body that cannot be read leaves the code out.
    """
    exc = requests.HTTPError()
    exc.status_code = response.status_code
    exc.headers = dict(response.headers)
    if response.status_code == 429:
        try:
            error = response.json().get("error", {})
            if isinstance(error, dict):
                exc.code = error.get("code") or error.get("type")
        except (ValueError, AttributeError, requests.RequestException):
            pass
    return exc


def _request(payload, api_key, timeout):
    headers = {}
    if "assets" in payload:
        headers["TypeSafe-Danger-Zone-Images"] = "true"
    watch = _Watch(time.monotonic() + timeout)
    failure = refusal = body = None
    # Whatever the caller was handling when this attempt began. It becomes
    # the context of every error raised below and is not this attempt's.
    outer = sys.exc_info()[1]
    _exchange.sent = None
    _exchange.watch = watch
    _watchdog.add(watch)
    try:
        with _http().post(_ENDPOINT, json=payload, headers=headers, auth=_bearer(api_key),
                          timeout=timeout, allow_redirects=False, stream=True) as response:
            if response.status_code != 200:
                refusal = _status_error(response)
            else:
                body = response.content
    except (requests.RequestException, OSError) as exc:
        failure = _transport_failure(exc, getattr(_exchange, "sent", None), watch.expired, outer)
        if failure is None:
            raise
    finally:
        outer = None
        _exchange.watch = None
        _watchdog.discard(watch)
    if failure is not None:
        # Raised outside the except block, so the original error is not even
        # its context. See _transport_failure for which ones are retryable.
        raise failure
    if refusal is not None:
        raise refusal
    try:
        return json.loads(body)
    except ValueError:
        pass
    # A 200 whose body is not JSON: answered, so never sent again.
    raise MalformedProviderSuccess()


#: The largest token count one answer may report. A request holds a few
#: million tokens at most, so a billion is a thousand times anything real
#: and still an exact number in every float and 64-bit field downstream.
#: A larger count (a provider fault, or a body that is not the provider's)
#: is not a count: an answer that carries one is malformed, and a malformed
#: answer does not report it. A 321-digit count used to overflow the cost
#: arithmetic and the caller's own usage checks.
_MAX_TOKEN_COUNT = 1_000_000_000


def _token_count(value):
    """True for a usable token count: a plain int from 0 to the ceiling."""
    return type(value) is int and 0 <= value <= _MAX_TOKEN_COUNT


def _reported_usage(data):
    """Token counts a malformed success still reported, for the caller's ledger."""
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return {}
    return {key: usage[key] for key in ("input_tokens", "output_tokens")
            if _token_count(usage.get(key))}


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
    if any(v is not None and not _token_count(v) for v in counts):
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

    ``jev`` pins 1.13.0; ``jev-1.13.0``, ``jev-1.14.0`` and ``jev-1.16.0`` pin
    by full id; ``jev-latest`` follows provider upgrades. Credentials come from
    ``config['typesafe_api_key']`` or TYPESAFE_API_KEY when config is None.
    Timeout is per HTTP attempt. max_attempts includes the first request;
    use 1 when the caller owns retries and cancellation.
    A request is sent again only when the provider cannot have acted on it:
    the connection never opened, or it answered 429, 500, 502, 503, 504 or
    529. A failure after the request went out (``details["request_sent"]``)
    and a malformed 200 (``category: "malformed_response"``, with the token
    counts it reported) are ``retryable: False``: resending could bill twice.
    A token count that is negative, not an int or above a billion makes the
    answer malformed and is left out of the reported counts.
    A secure connection that cannot be set up or verified (certificate,
    hostname, protocol version) is ``category: "tls"``, also not retryable.
    An attempt is cut at ``timeout`` seconds overall, however slowly an
    answer trickles in.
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
            if getattr(exc, "request_sent", False):
                details["request_sent"] = True
            delay = _parse_retry_after_seconds(getattr(exc, "headers", None))
            if details["retryable"] and delay is not None and math.isfinite(delay) and 0 <= delay <= 120:
                details["retry_after_seconds"] = delay
            raise

    def answer():
        data = send()
        try:
            return _parse(data, questions, selected)
        except ValueError:
            pass
        # The provider answered and may have billed, so this is never retried.
        details["retryable"] = False
        details.update(_reported_usage(data))
        raise MalformedProviderSuccess()

    result = call_provider(answer, RouterError, details=details)
    result.duration_seconds = time.perf_counter() - started
    return result
