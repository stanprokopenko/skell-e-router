"""classify() keeps its connections open and reads the CA list once.

These tests talk to a local server on 127.0.0.1, never to the provider.
"""

import datetime
import ipaddress
import json
import os
import socket
import ssl
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
import urllib3
from tenacity import Retrying

from skell_e_router import RouterError, classify
from skell_e_router import classification as implementation
from tests.test_classification import ANSWER, QUESTIONS


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.served = 0

    def log_message(self, *args):
        pass

    def _hang_up(self):
        # Read the request, then close with no answer. With ``abort`` the
        # close is a reset (SO_LINGER 0); a TLS socket is closed without
        # unwrap, so no close_notify is sent either way.
        if self.server.abort:
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        self.close_connection = True
        self.connection.close()

    def _trickle(self, data, gap):
        # Write ``data`` one byte at a time, ``gap`` seconds apart. False when
        # the client went away or the test ended.
        for index in range(len(data)):
            if self.server.stopping.wait(gap):
                return False
            try:
                self.wfile.write(data[index:index + 1])
            except OSError:
                return False
        return True

    def do_POST(self):
        server = self.server
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        with server.lock:
            # Every request that reached the server, answered or not.
            server.received += 1
            status = server.statuses.pop(0) if server.statuses else 200
            plan = server.plans.pop(0) if server.plans else {}
        if server.drop_reused and self.served:
            # The connection was reused and the server hangs up with no answer.
            self.close_connection = True
            return
        if server.hang_up:
            self._hang_up()
            return
        if server.delay:
            time.sleep(server.delay)
        with server.lock:
            server.seen.append({
                "authorization": self.headers.get("Authorization"),
                "cookie": self.headers.get("Cookie"),
            })
        if status != 200:
            body = server.error_body or json.dumps({"error": {"message": "late or temporary"}}).encode()
        elif server.body is not None:
            body = server.body
        else:
            body = json.dumps(ANSWER).encode()
        if plan.get("trickle_head"):
            # The status line and headers, a byte at a time.
            head = (f"HTTP/1.1 {status} Slow\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n").encode()
            if not self._trickle(head, plan["trickle_head"]):
                self.close_connection = True
                return
        else:
            # Status line and headers go out at once (wfile is unbuffered).
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if server.set_cookie:
                self.send_header("Set-Cookie", "session=abc; Path=/")
            self.end_headers()
        if plan.get("body_delay") and server.stopping.wait(plan["body_delay"]):
            self.close_connection = True
            return
        if plan.get("trickle"):
            if not self._trickle(body, plan["trickle"]):
                self.close_connection = True
                return
        else:
            self.wfile.write(body)
        self.served += 1
        if server.close_after_response:
            # No "Connection: close" header: the client believes the
            # connection is still open while the server closes it.
            self.close_connection = True


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, tls_context=None):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.Lock()
        self.connections = 0
        self.seen = []
        self.close_after_response = False
        self.drop_reused = False
        self.set_cookie = False
        self.tls_context = tls_context
        self.received = 0        # requests read, answered or not
        self.statuses = []       # statuses for the next requests, then 200
        self.body = None         # raw body for a 200 instead of ANSWER
        self.delay = 0           # seconds to wait after reading, before answering
        self.hang_up = False     # read the request, then close with no answer
        self.abort = False       # hang up with a reset instead of a close
        self.drop_handshakes = 0 # TLS: close this many connections before the handshake
        self.error_body = None   # raw body for a non-200 instead of a generic error
        # Per request, in order: {"body_delay": s} sends the status line and
        # headers at once and the body s seconds later; {"trickle": s} sends
        # the body a byte every s seconds; {"trickle_head": s} does that to
        # the status line and headers.
        self.plans = []
        self.stopping = threading.Event()  # set at teardown: slow handlers stop

    def get_request(self):
        sock, addr = super().get_request()
        with self.lock:
            self.connections += 1
            drop = self.drop_handshakes > 0
            if drop:
                self.drop_handshakes -= 1
        if self.tls_context is not None:
            if drop:
                sock.close()
                raise OSError("handshake dropped by the test server")
            sock = self.tls_context.wrap_socket(sock, server_side=True)
        return sock, addr

    def handle_error(self, request, client_address):
        pass

    @property
    def url(self):
        scheme = "https" if self.tls_context is not None else "http"
        return f"{scheme}://127.0.0.1:{self.server_address[1]}/v1/systemone"


def _reset_transport():
    implementation._close_connections()
    implementation._tls_context = None
    implementation._tls_context_source = None


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "env-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                 "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(implementation, "Retrying", partial(Retrying, sleep=lambda _: None))
    _reset_transport()
    yield
    _reset_transport()


def _stop(server):
    server.stopping.set()
    server.shutdown()
    server.server_close()


def _serve(monkeypatch, tls_context=None):
    server = _Server(tls_context)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setattr(implementation, "_ENDPOINT", server.url)
    return server


@pytest.fixture
def server(clean, monkeypatch):
    server = _serve(monkeypatch)
    yield server
    _stop(server)


def _ask(**kwargs):
    return classify("jev", "text", QUESTIONS, **kwargs)


def test_sequential_calls_share_one_connection(server):
    for _ in range(5):
        assert _ask().answers == ANSWER["answers"]
    assert len(server.seen) == 5
    assert server.connections == 1


def test_threads_reuse_connections_across_waves(server):
    def wave():
        barrier = threading.Barrier(8)

        def worker(_):
            barrier.wait()
            for _ in range(5):
                _ask()

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))

    wave()
    wave()
    assert len(server.seen) == 80
    assert server.connections <= 8


def test_connection_the_server_closed_while_idle_is_replaced(server):
    server.close_after_response = True
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    time.sleep(0.2)  # the server's close reaches the idle socket
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    assert server.connections == 2
    assert len(server.seen) == 2


def test_reused_connection_dropped_mid_request_is_not_retried(server):
    # The request went out on the kept connection and the server read it, so
    # the provider may have answered and billed it: never sent again.
    server.drop_reused = True
    _ask(max_attempts=1)
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=1)
    assert caught.value.code == "PROVIDER_ERROR"
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is False
    assert caught.value.details["request_sent"] is True
    assert caught.value.__context__ is None


def test_reused_connection_dropped_mid_request_is_sent_once_then_the_next_call_reconnects(server):
    server.drop_reused = True
    _ask(max_attempts=1)
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3)
    assert caught.value.details["request_sent"] is True
    assert server.received == 2  # one for the first call, ONE for the dropped call
    assert server.connections == 1
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    assert server.connections == 2
    assert len(server.seen) == 2


def test_cookies_are_not_kept_between_calls(server):
    server.set_cookie = True
    _ask()
    _ask()
    assert [row["cookie"] for row in server.seen] == [None, None]


def test_each_call_sends_its_own_key_on_a_shared_connection(server):
    _ask(config={"typesafe_api_key": "key-one"})
    _ask(config={"typesafe_api_key": "key-two"})
    _ask()
    assert [row["authorization"] for row in server.seen] == [
        "Bearer key-one", "Bearer key-two", "Bearer env-key"]
    assert server.connections == 1
    assert "Authorization" not in implementation._http().headers


def test_a_forked_child_builds_its_own_session(clean, monkeypatch):
    parent = implementation._http()
    assert implementation._http() is parent
    monkeypatch.setattr(implementation.os, "getpid", lambda: -1)
    child = implementation._http()
    assert child is not parent
    assert implementation._http() is child


def test_session_is_built_once_under_concurrency(clean):
    barrier = threading.Barrier(32)

    def get(_):
        barrier.wait()
        return implementation._http()

    with ThreadPoolExecutor(max_workers=32) as pool:
        sessions = list(pool.map(get, range(32)))
    assert len({id(s) for s in sessions}) == 1


def _count_ca_loads(monkeypatch):
    calls = []
    original = ssl.SSLContext.load_verify_locations

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", counting)
    return calls


def test_ca_list_is_loaded_once_under_concurrency(clean, monkeypatch):
    calls = _count_ca_loads(monkeypatch)
    barrier = threading.Barrier(32)

    def get(_):
        barrier.wait()
        return implementation._shared_tls_context()

    with ThreadPoolExecutor(max_workers=32) as pool:
        contexts = list(pool.map(get, range(32)))
    assert len({id(c) for c in contexts}) == 1
    assert contexts[0].verify_mode == ssl.CERT_REQUIRED
    assert contexts[0].check_hostname is True
    assert len(calls) == 1


def test_default_trust_pools_share_the_context_and_other_trust_is_left_to_requests(clean, tmp_path):
    adapter = implementation._SharedContextAdapter()
    shared = implementation._shared_tls_context()

    first = urllib3.HTTPSConnectionPool("one.invalid", 443)
    second = urllib3.HTTPSConnectionPool("two.invalid", 443)
    for pool in (first, second):
        adapter.cert_verify(pool, "https://one.invalid/", True, None)
        assert pool.conn_kw["ssl_context"] is shared
        assert pool.ca_certs is None and pool.ca_cert_dir is None
        assert pool.cert_reqs == "CERT_REQUIRED"

    bundle = tmp_path / "custom.pem"
    bundle.write_text("")
    custom = urllib3.HTTPSConnectionPool("three.invalid", 443)
    adapter.cert_verify(custom, "https://three.invalid/", str(bundle), None)
    assert custom.ca_certs == str(bundle)
    assert "ssl_context" not in custom.conn_kw

    unverified = urllib3.HTTPSConnectionPool("four.invalid", 443)
    adapter.cert_verify(unverified, "https://four.invalid/", False, None)
    assert unverified.cert_reqs == "CERT_NONE"
    assert "ssl_context" not in unverified.conn_kw


def test_missing_ca_file_falls_back_to_requests(clean, monkeypatch, tmp_path):
    monkeypatch.setattr(implementation, "_ca_bundle_path", lambda: str(tmp_path / "absent.pem"))
    assert implementation._shared_tls_context() is None


@pytest.fixture
def fake_http(clean, monkeypatch):
    post = MagicMock()
    monkeypatch.setattr(implementation, "_http", lambda: SimpleNamespace(post=post))
    return post


def _dropped(extra=""):
    """A TLS failure as requests raises it when the peer cut the handshake.

    Sorted by the wrapped class (``ssl.SSLEOFError``), never by its text.
    """
    return requests.exceptions.SSLError(
        ssl.SSLEOFError(8, "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol"
                           + extra))


def _bad_certificate():
    return requests.exceptions.SSLError(ssl.SSLCertVerificationError(
        1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate"))


TLS_MESSAGE = "Provider secure connection could not be set up or verified."


def _raising_in_phase(error, sent):
    """A fake post that fails as if the exchange had reached ``sent``.

    ``False`` is what a tracked connection records while it is still being
    opened (nothing written); ``True`` once the request started to go out;
    ``None`` leaves the phase unknown, as a failure that never reached a
    tracked connection does.
    """
    def post(*args, **kwargs):
        if sent is not None:
            implementation._exchange.sent = sent
        raise error() if callable(error) else error
    return post


@pytest.mark.parametrize("attempts", [1, 3])
def test_secure_connection_dropped_during_the_handshake_is_a_retryable_connection_error(attempts, fake_http):
    fake_http.side_effect = _raising_in_phase(lambda: _dropped(" env-key private-state"), False)
    with pytest.raises(RouterError) as caught:
        classify("jev", "private-state", QUESTIONS, max_attempts=attempts)
    assert fake_http.call_count == attempts
    assert caught.value.code == "PROVIDER_ERROR"
    assert caught.value.message == "Provider connection failed."
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is True
    assert "request_sent" not in caught.value.details
    assert "env-key" not in str(caught.value) and "private-state" not in str(caught.value)
    assert caught.value.__context__ is None


def test_secure_connection_dropped_during_the_handshake_then_success(fake_http):
    from tests.test_classification import http_response

    drop = _raising_in_phase(_dropped, False)
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            drop()
        return http_response()

    fake_http.side_effect = post
    assert classify("jev", "text", QUESTIONS).answers == ANSWER["answers"]
    assert fake_http.call_count == 2


@pytest.mark.parametrize("sent", [True, None])
def test_secure_connection_dropped_after_the_request_may_have_gone_out_is_not_retried(sent, fake_http):
    fake_http.side_effect = _raising_in_phase(lambda: _dropped(" env-key private-state"), sent)
    with pytest.raises(RouterError) as caught:
        classify("jev", "private-state", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 1
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is False
    assert caught.value.details["request_sent"] is True
    assert "env-key" not in str(caught.value) and "private-state" not in str(caught.value)
    assert caught.value.__context__ is None


@pytest.mark.parametrize("sent", [False, None])
def test_certificate_failure_is_not_retried(sent, fake_http):
    # (8) Before the request went out, a refused certificate is a TLS failure.
    fake_http.side_effect = _raising_in_phase(_bad_certificate, sent)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 1
    assert caught.value.message == TLS_MESSAGE
    assert caught.value.details["retryable"] is False
    assert caught.value.details["category"] == "tls"
    assert "request_sent" not in caught.value.details
    assert caught.value.__context__ is None


def _inside_a_handler_for(unrelated, call):
    """Run ``call`` the way a caller does from inside its own ``except``
    block: Python makes the error being handled the ``__context__`` of
    every error raised below it."""
    try:
        raise unrelated
    except type(unrelated):
        return call()


_UNRELATED = [
    lambda: TimeoutError("unrelated"),
    lambda: ConnectionResetError(10054, "unrelated"),
    lambda: ssl.SSLEOFError(8, "unrelated"),
    lambda: requests.ReadTimeout("unrelated"),
]
_UNRELATED_IDS = ["timeout", "reset", "tls-eof", "requests-read-timeout"]


@pytest.mark.parametrize("unrelated", _UNRELATED, ids=_UNRELATED_IDS)
@pytest.mark.parametrize("sent", [False, None])
def test_certificate_failure_inside_a_callers_handler_is_still_tls(sent, unrelated, fake_http):
    # The error the caller was already handling is not part of this
    # attempt's failure: a refused certificate stays "tls" and is sent once.
    fake_http.side_effect = _raising_in_phase(_bad_certificate, sent)

    def call():
        with pytest.raises(RouterError) as caught:
            classify("jev", "text", QUESTIONS, max_attempts=3)
        return caught.value

    error = _inside_a_handler_for(unrelated(), call)
    assert fake_http.call_count == 1
    assert error.message == TLS_MESSAGE
    assert error.details["category"] == "tls"
    assert error.details["retryable"] is False
    assert "request_sent" not in error.details


@pytest.mark.parametrize("sent,retryable,attempts", [(False, True, 3), (None, False, 1)])
def test_connection_failure_inside_a_callers_timeout_handler_is_not_a_timeout(
        sent, retryable, attempts, fake_http):
    fake_http.side_effect = _raising_in_phase(requests.ConnectionError, sent)

    def call():
        with pytest.raises(RouterError) as caught:
            classify("jev", "text", QUESTIONS, max_attempts=3)
        return caught.value

    error = _inside_a_handler_for(TimeoutError("unrelated"), call)
    assert fake_http.call_count == attempts
    assert error.details["category"] == "connection"
    assert error.details["retryable"] is retryable


def test_drop_chained_inside_the_attempt_still_counts_in_a_callers_handler(fake_http):
    # An implicit chain made during the attempt is the attempt's own: a
    # handshake cut that the transport re-raised as a bare TLS error is
    # still a retryable connection error, whatever the caller was handling.
    def post(*args, **kwargs):
        implementation._exchange.sent = False
        try:
            raise ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
        except ssl.SSLEOFError:
            raise requests.exceptions.SSLError("handshake failed")

    fake_http.side_effect = post

    def call():
        with pytest.raises(RouterError) as caught:
            classify("jev", "text", QUESTIONS, max_attempts=3)
        return caught.value

    error = _inside_a_handler_for(ValueError("unrelated"), call)
    assert fake_http.call_count == 3
    assert error.details["category"] == "connection"
    assert error.details["retryable"] is True


def test_wrapped_stops_at_the_error_active_when_the_attempt_began():
    older = KeyError("before the caller")
    outer = TimeoutError("the caller's")
    outer.__context__ = older
    inner = ssl.SSLEOFError(8, "inside the attempt")
    inner.__context__ = outer
    error = requests.exceptions.SSLError("wrapped")
    error.__context__ = inner
    assert list(implementation._wrapped(error, outer)) == [error, inner]
    assert outer in list(implementation._wrapped(error))
    assert implementation._tls_drop(error, outer) is True
    refusal = requests.exceptions.SSLError(ssl.SSLCertVerificationError(1, "refused"))
    refusal.__context__ = outer
    assert implementation._tls_drop(refusal, outer) is False


def test_tls_failure_after_the_request_went_out_is_a_sent_connection_error(fake_http):
    # Once the request was written, any TLS failure may follow an answer the
    # provider billed: it is a connection failure marked sent, not "tls".
    fake_http.side_effect = _raising_in_phase(_bad_certificate, True)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 1
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is False
    assert caught.value.details["request_sent"] is True


@pytest.mark.parametrize("make", [
    lambda: requests.exceptions.SSLError("[SSL: WRONG_VERSION_NUMBER] eof connection reset"),
    lambda: requests.exceptions.SSLError(ssl.SSLError(1, "[SSL: UNSUPPORTED_PROTOCOL] unsupported protocol")),
    lambda: requests.exceptions.SSLError(ssl.SSLError(1, "[SSL: NO_SHARED_CIPHER]")),
], ids=["text-only", "unsupported-protocol", "no-shared-cipher"])
def test_tls_refusal_is_sorted_by_class_not_text(make, fake_http):
    # (7) No wrapped drop class: a refusal, whatever the text says.
    fake_http.side_effect = _raising_in_phase(make, False)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 1
    assert caught.value.details["category"] == "tls"
    assert caught.value.details["retryable"] is False
    assert "request_sent" not in caught.value.details


@pytest.mark.parametrize("make", [
    lambda: requests.exceptions.SSLError(ssl.SSLEOFError()),
    lambda: requests.exceptions.SSLError(ssl.SSLZeroReturnError()),
    lambda: requests.exceptions.SSLError(urllib3.exceptions.MaxRetryError(
        None, "/", urllib3.exceptions.SSLError(ConnectionResetError(10054, "reset")))),
], ids=["eof", "zero-return", "reset-in-reason"])
def test_tls_drop_anywhere_in_the_wrapped_chain_is_a_retryable_connection_error(make, fake_http):
    # (3) A cut connection during the handshake, found through args/reason.
    fake_http.side_effect = _raising_in_phase(make, False)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 3
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is True


def test_tls_handshake_that_timed_out_is_a_retryable_timeout(fake_http):
    # (3) A handshake that ran out of time is a cut, not a refusal, and it
    # reads as the timeout it was.
    fake_http.side_effect = _raising_in_phase(
        lambda: requests.exceptions.SSLError(urllib3.exceptions.MaxRetryError(
            None, "/", urllib3.exceptions.SSLError(TimeoutError()))), False)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 3
    assert caught.value.details["category"] == "timeout"
    assert caught.value.details["retryable"] is True
    assert "request_sent" not in caught.value.details


@pytest.mark.parametrize("error,category", [
    (requests.ConnectionError, "connection"), (requests.ReadTimeout, "timeout"),
    (requests.exceptions.ChunkedEncodingError, "connection")])
def test_failure_that_never_reached_a_tracked_connection_counts_as_sent(error, category, fake_http):
    # (l) The phase stays unknown (None), which is treated as sent.
    fake_http.side_effect = _raising_in_phase(lambda: error("env-key private-state"), None)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 1
    assert caught.value.details["category"] == category
    assert caught.value.details["retryable"] is False
    assert caught.value.details["request_sent"] is True
    assert "env-key" not in str(caught.value)


@pytest.mark.parametrize("error,category", [
    (requests.ConnectionError, "connection"), (requests.ConnectTimeout, "timeout"),
    (requests.ReadTimeout, "timeout")])
def test_failure_while_the_connection_was_opening_is_retried(error, category, fake_http):
    fake_http.side_effect = _raising_in_phase(lambda: error("env-key private-state"), False)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 3
    assert caught.value.details["category"] == category
    assert caught.value.details["retryable"] is True
    assert "request_sent" not in caught.value.details


def test_each_attempt_starts_with_an_unknown_phase(fake_http):
    # A phase left False by an earlier attempt must not make a later attempt
    # that never reached a tracked connection look unsent.
    calls = []

    def post(*args, **kwargs):
        calls.append(getattr(implementation._exchange, "sent", "missing"))
        if len(calls) == 1:
            implementation._exchange.sent = False
        raise requests.ConnectionError()

    fake_http.side_effect = post
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert calls == [None, None]
    assert caught.value.details["request_sent"] is True


# --- real TLS against a local server ---------------------------------------


def _authority(name):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(
                digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False,
                key_encipherment=False, data_encipherment=False, key_agreement=False,
                encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256()))
    return key, cert


def _server_context(tmp_path, ca_key, ca_cert, label, name="127.0.0.1", minimum_version=None):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
            .issuer_name(ca_cert.subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address(name))] if name == "127.0.0.1"
                else [x509.DNSName(name)]), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                           critical=False)
            .sign(ca_key, hashes.SHA256()))
    cert_file = tmp_path / f"{label}-cert.pem"
    key_file = tmp_path / f"{label}-key.pem"
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert_file), str(key_file))
    if minimum_version is not None:
        context.minimum_version = minimum_version
    return context


@pytest.fixture
def tls(clean, monkeypatch, tmp_path):
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization

    trusted_key, trusted_cert = _authority("trusted test authority")
    other_key, other_cert = _authority("other test authority")
    bundle = tmp_path / "trusted-ca.pem"
    bundle.write_bytes(trusted_cert.public_bytes(serialization.Encoding.PEM))
    monkeypatch.setattr(implementation, "_ca_bundle_path", lambda: str(bundle))
    servers = []

    def start(trusted=True, name="127.0.0.1", minimum_version=None):
        # ``name`` is the one name the certificate is for; any other than
        # 127.0.0.1 makes a trusted certificate for the wrong host.
        authority = (trusted_key, trusted_cert) if trusted else (other_key, other_cert)
        label = f"{'ok' if trusted else 'bad'}-{len(servers)}"
        server = _serve(monkeypatch, _server_context(tmp_path, *authority, label, name, minimum_version))
        servers.append(server)
        return server

    yield start
    for server in servers:
        _stop(server)


def test_new_tls_connections_do_not_reload_the_ca_list(tls, monkeypatch):
    server = tls()
    calls = _count_ca_loads(monkeypatch)
    barrier = threading.Barrier(12)

    def worker(_):
        barrier.wait()
        return _ask(max_attempts=1).answers

    with ThreadPoolExecutor(max_workers=12) as pool:
        answers = list(pool.map(worker, range(12)))
    assert answers == [ANSWER["answers"]] * 12
    assert server.connections >= 2  # several fresh TLS connections were opened
    assert len(calls) == 1


def test_shared_context_still_rejects_an_untrusted_certificate(tls):
    server = tls(trusted=False)
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3)
    assert caught.value.details["retryable"] is False
    assert caught.value.details["category"] == "tls"
    assert server.seen == []


# --- a request is sent again only when the provider cannot have acted on it --
# Every test below counts what the SERVER received: how many times a request
# was sent is the property under test.

SHORT = 0.3  # client timeout per attempt
LATE = 1.0   # how long a slow server waits before answering


def _assert_no_leak(error, port):
    # (m) Neither the provider's nor the network's text travels with the error.
    text = str(error) + repr(error.details) + str(error.message)
    for needle in ("127.0.0.1", str(port), "EOF", "certificate verify failed"):
        assert needle not in text
    assert error.__cause__ is None
    assert error.__context__ is None


@pytest.mark.parametrize("status", [200, 403])
def test_answer_that_arrives_after_the_timeout_is_not_sent_again(status, server):
    # (a, b) The server read the request and answered late: it may bill it.
    server.delay = LATE
    server.statuses = [status]
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=SHORT)
    assert server.received == 1
    assert caught.value.details["category"] == "timeout"
    assert caught.value.details["retryable"] is False
    assert caught.value.details["request_sent"] is True
    assert server.connections == 1


@pytest.mark.parametrize("abort", [False, True], ids=["close", "reset"])
def test_fresh_connection_closed_after_the_request_is_not_sent_again(abort, server):
    # (c, m)
    server.hang_up = True
    server.abort = abort
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=1)
    assert server.received == 1
    assert server.connections == 1
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is False
    assert caught.value.details["request_sent"] is True
    _assert_no_leak(caught.value, server.server_address[1])


def _closed_port():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def _count_requests(monkeypatch):
    calls = []
    original = implementation._request

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(implementation, "_request", counting)
    return calls


def test_nothing_listening_is_a_retryable_connection_error(clean, monkeypatch):
    # (d) A real refused connection. One attempt only: Windows takes about
    # 2 s to report a refusal on 127.0.0.1, so the retry count is pinned below.
    monkeypatch.setattr(implementation, "_ENDPOINT", f"http://127.0.0.1:{_closed_port()}/v1/systemone")
    calls = _count_requests(monkeypatch)
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=1, timeout=5)
    assert len(calls) == 1
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is True
    assert "request_sent" not in caught.value.details


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_refused_connection_is_tried_max_attempts_times(scheme, clean, monkeypatch):
    # (d) The refusal comes from the socket call inside the tracked
    # connection's connect(), so the whole urllib3 path runs; only the OS
    # wait is skipped.
    port = _closed_port()
    monkeypatch.setattr(implementation, "_ENDPOINT", f"{scheme}://127.0.0.1:{port}/v1/systemone")
    opened = []

    def refuse(*args, **kwargs):
        opened.append(1)
        raise ConnectionRefusedError(10061, "No connection could be made 127.0.0.1")

    monkeypatch.setattr(urllib3.util.connection, "create_connection", refuse)
    calls = _count_requests(monkeypatch)
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=SHORT)
    assert len(calls) == 3
    assert len(opened) == 3
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is True
    assert "request_sent" not in caught.value.details
    _assert_no_leak(caught.value, port)


def test_tls_handshake_dropped_is_retried_up_to_max_attempts(tls):
    # (e) Accepted over TCP, closed before the handshake finished: nothing of
    # the request was written, so it is safe to send again.
    server = tls()
    server.drop_handshakes = 3
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=1)
    assert server.connections == 3
    assert server.received == 0
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is True
    assert "request_sent" not in caught.value.details
    _assert_no_leak(caught.value, server.server_address[1])


def test_tls_handshake_dropped_twice_then_served(tls):
    # (e)
    server = tls()
    server.drop_handshakes = 2
    assert _ask(max_attempts=3, timeout=1).answers == ANSWER["answers"]
    assert server.connections == 3
    assert server.received == 1


@pytest.mark.parametrize("abort", [False, True], ids=["close-no-close-notify", "reset"])
def test_tls_connection_killed_after_the_request_is_not_sent_again(abort, tls):
    # (f, m) The regression this change exists for: at the previous head a TLS
    # failure after the request went out was retried, so the provider could
    # receive and bill the same request up to three times.
    server = tls()
    server.hang_up = True
    server.abort = abort
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=1)
    assert server.received == 1
    assert server.connections == 1
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is False
    assert caught.value.details["request_sent"] is True
    _assert_no_leak(caught.value, server.server_address[1])


@pytest.mark.parametrize("trusted,name", [(False, "127.0.0.1"), (True, "wrong-host.invalid")],
                         ids=["untrusted", "wrong-hostname"])
def test_certificate_that_fails_verification_is_tried_once(trusted, name, tls):
    # (g, m, 8)
    server = tls(trusted=trusted, name=name)
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=1)
    assert server.connections == 1
    assert server.received == 0
    assert caught.value.code == "PROVIDER_ERROR"
    assert caught.value.message == TLS_MESSAGE
    assert caught.value.details["category"] == "tls"
    assert caught.value.details["retryable"] is False
    assert "request_sent" not in caught.value.details
    _assert_no_leak(caught.value, server.server_address[1])


def test_malformed_success_with_usage_is_never_sent_again(server):
    # (h) Valid JSON, wrong shape: answered and maybe billed.
    server.body = json.dumps({"model": "jev-1.13.0", "answers": {"route": "billing"},
                              "usage": {"input_tokens": 11, "output_tokens": 2}}).encode()
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=1)
    assert server.received == 1
    assert caught.value.code == "PROVIDER_ERROR"
    assert caught.value.message == "Provider returned a malformed response."
    assert caught.value.details["category"] == "malformed_response"
    assert caught.value.details["retryable"] is False
    assert caught.value.details["input_tokens"] == 11
    assert caught.value.details["output_tokens"] == 2
    assert caught.value.__context__ is None


@pytest.mark.parametrize("body", [b"<html>Bad gateway</html>", b"", b'{"answers": '])
def test_success_that_is_not_json_is_never_sent_again(body, server):
    # (h)
    server.body = body
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=1)
    assert server.received == 1
    assert caught.value.details["category"] == "malformed_response"
    assert caught.value.details["retryable"] is False
    assert "input_tokens" not in caught.value.details
    assert "output_tokens" not in caught.value.details
    assert "Bad gateway" not in str(caught.value)


@pytest.mark.parametrize("usage,expected", [
    ({"input_tokens": -1, "output_tokens": 2}, {"output_tokens": 2}),
    ({"input_tokens": True, "output_tokens": False}, {}),
    ({"input_tokens": "11", "output_tokens": 2.0}, {}),
    ({"input_tokens": None}, {}),
    ([11, 2], {}),
    ("11", {}),
    ({"input_tokens": 0, "output_tokens": 0}, {"input_tokens": 0, "output_tokens": 0}),
])
def test_malformed_success_copies_only_valid_token_counts(usage, expected, server):
    # (h)
    server.body = json.dumps({"answers": "not a dictionary", "usage": usage}).encode()
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=1)
    assert server.received == 1
    reported = {key: caught.value.details[key] for key in ("input_tokens", "output_tokens")
                if key in caught.value.details}
    assert reported == expected
    assert all(type(value) is int for value in reported.values())


class _Clock:
    """Stands in for ``classification._clock``: (monotonic, wall) seconds."""

    def __init__(self):
        self.now = (1000.0, 1_700_000_000.0)

    def advance(self, monotonic, wall=None):
        self.now = (self.now[0] + monotonic, self.now[1] + (monotonic if wall is None else wall))

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(implementation, "_clock", fake)
    return fake


@pytest.mark.parametrize("monotonic,wall,connections", [
    (10, None, 1),      # inside the window: the kept connection is reused
    (30, None, 1),      # exactly at the limit still counts as inside
    (31, None, 2),      # idle too long: closed and reopened before writing
    (0, 31, 2),         # only the wall clock jumped (monotonic stopped in sleep)
    (0, -31, 2),        # the wall clock was set back
    (10, 10, 1),
])
def test_connection_idle_past_the_window_is_reopened(monotonic, wall, connections, server, clock):
    # (i)
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    clock.advance(monotonic, wall)
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    assert server.received == 2
    assert server.connections == connections


def test_reuse_window_is_the_module_setting(server, clock, monkeypatch):
    # (i)
    monkeypatch.setattr(implementation, "_REUSE_WITHIN_SECONDS", 5.0)
    _ask(max_attempts=1)
    clock.advance(4)
    _ask(max_attempts=1)
    assert server.connections == 1
    clock.advance(6)
    _ask(max_attempts=1)
    assert server.connections == 2
    assert server.received == 3


def test_tls_connection_idle_past_the_window_is_reopened(tls, clock):
    # (i) Over TLS the reopen is a new handshake on a new connection.
    server = tls()
    _ask(max_attempts=1)
    clock.advance(31)
    _ask(max_attempts=1)
    assert server.connections == 2
    assert server.received == 2


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 529])
def test_temporary_status_is_answered_once_then_retried(status, server):
    # (j) The provider refused the request, so sending it again cannot bill twice.
    server.statuses = [status]
    assert _ask(max_attempts=3, timeout=1).answers == ANSWER["answers"]
    assert server.received == 2


def test_direct_and_http_proxy_pools_build_tracked_connections(clean):
    # (k)
    adapter = implementation._SharedContextAdapter()
    managers = [adapter.poolmanager, adapter.proxy_manager_for("http://127.0.0.1:9")]
    for manager in managers:
        assert manager.pool_classes_by_scheme is implementation._POOL_CLASSES
        https = manager.connection_from_url("https://api.example.invalid/v1/systemone")
        http = manager.connection_from_url("http://api.example.invalid/v1/systemone")
        assert isinstance(https, implementation._TrackedHTTPSPool)
        assert https.ConnectionCls is implementation._TrackedHTTPSConnection
        assert isinstance(http, implementation._TrackedHTTPPool)
        assert http.ConnectionCls is implementation._TrackedHTTPConnection
        assert issubclass(https.ConnectionCls, urllib3.connection.HTTPSConnection)
    assert managers[1].proxy.host == "127.0.0.1"


def test_socks_proxy_keeps_its_own_connection_classes(clean):
    # (k) A SOCKS exchange is never known to be unsent, so it is never resent.
    pytest.importorskip("socks")
    adapter = implementation._SharedContextAdapter()
    manager = adapter.proxy_manager_for("socks5://127.0.0.1:9")
    assert manager.pool_classes_by_scheme is not implementation._POOL_CLASSES
    pool = manager.connection_from_url("https://api.example.invalid/v1/systemone")
    assert not issubclass(pool.ConnectionCls, implementation._TrackedConnection)


def test_session_mounts_the_tracking_adapter_for_both_schemes(clean):
    # (k)
    session = implementation._http()
    for url in ("https://api.typesafe.ai/v1/systemone", "http://api.typesafe.ai/"):
        adapter = session.get_adapter(url)
        assert isinstance(adapter, implementation._SharedContextAdapter)
        assert adapter.poolmanager.pool_classes_by_scheme is implementation._POOL_CLASSES


# --- through an HTTP proxy (CONNECT tunnel) ---------------------------------


class _ConnectProxy:
    """A tiny HTTP proxy that only tunnels CONNECT; anything else is refused."""

    def __init__(self):
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.lock = threading.Lock()
        self.tunnels = 0
        self.not_connect = 0
        threading.Thread(target=self._accept, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.sock.getsockname()[1]}"

    def _accept(self):
        while True:
            try:
                client, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(client,), daemon=True).start()

    def _handle(self, client):
        try:
            data = client.recv(65536)
            if not data.startswith(b"CONNECT "):
                with self.lock:
                    self.not_connect += 1
                client.close()
                return
            while b"\r\n\r\n" not in data:
                data += client.recv(65536)
            host, port = data.split()[1].decode().rsplit(":", 1)
            upstream = socket.create_connection((host, int(port)))
            with self.lock:
                self.tunnels += 1
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            threading.Thread(target=self._pipe, args=(upstream, client), daemon=True).start()
            self._pipe(client, upstream)
        except OSError:
            client.close()

    @staticmethod
    def _pipe(source, target):
        try:
            while chunk := source.recv(65536):
                target.sendall(chunk)
        except OSError:
            pass
        finally:
            for end in (source, target):
                try:
                    end.close()
                except OSError:
                    pass

    def close(self):
        self.sock.close()


@pytest.fixture
def proxy(monkeypatch):
    proxy = _ConnectProxy()
    monkeypatch.setenv("HTTPS_PROXY", proxy.url)
    monkeypatch.setenv("NO_PROXY", "")
    yield proxy
    proxy.close()


def test_tls_through_an_http_proxy_reuses_the_tunnel_inside_the_window(tls, proxy, clock):
    # (k) The proxy pools build tracked connections and keep the tunnel.
    server = tls()
    _ask(max_attempts=1, timeout=2)
    clock.advance(10)
    _ask(max_attempts=1, timeout=2)
    assert server.received == 2
    assert proxy.tunnels == 1
    assert proxy.not_connect == 0


def test_tls_through_an_http_proxy_reopens_the_tunnel_after_the_window(tls, proxy, clock):
    # (i, k) The pool closes the idle connection before preparing it, so the
    # reopen goes through urlopen's _prepare_proxy and sends CONNECT again.
    # (A reopen inside request() skipped CONNECT: close() clears _tunnel_host.)
    server = tls()
    _ask(max_attempts=1, timeout=2)
    clock.advance(31)
    try:
        result = _ask(max_attempts=1, timeout=2)
    except RouterError as error:
        pytest.fail(f"reopened idle connection failed: {error.details}; tunnels={proxy.tunnels}, "
                    f"requests that were not CONNECT={proxy.not_connect}, server received={server.received}")
    assert result.answers == ANSWER["answers"]
    assert server.received == 2
    assert proxy.tunnels == 2
    assert proxy.not_connect == 0


# --- every attempt is cut at its timeout, however the answer arrives ---------


def _timed(**kwargs):
    started = time.monotonic()
    try:
        _ask(**kwargs)
    except RouterError as error:
        return error, time.monotonic() - started
    pytest.fail("the call succeeded")


def _assert_cut_after_sending(error):
    assert error.details["category"] == "timeout"
    assert error.details["request_sent"] is True
    assert error.details["retryable"] is False


def test_200_whose_body_is_late_is_cut_and_not_sent_again(server):
    # (1) The server read the whole request and sent a 200's status line and
    # headers at once; the body comes after the timeout. Whichever of
    # requests' read timeout and the watchdog fires first, it is a timeout;
    # the twin below pins the first alone.
    server.plans = [{"body_delay": 2.0}]
    error, elapsed = _timed(max_attempts=2, timeout=0.5)
    assert server.received == 1
    _assert_cut_after_sending(error)
    assert elapsed < 1.5


def test_200_body_read_timeout_from_requests_is_a_timeout(server, monkeypatch):
    # (1) With stream=True the body is read in response.content, where
    # requests turns urllib3's ReadTimeoutError into requests.ConnectionError
    # (models.py, iter_content), not requests.ReadTimeout. The wrapped class
    # still makes it a timeout. Pinned here by pushing the watchdog's
    # deadline out of the way so only requests' own timeout acts.
    original = implementation._Watch

    class Late(original):
        __slots__ = ()

        def __init__(self, deadline):
            super().__init__(deadline + 30)

    monkeypatch.setattr(implementation, "_Watch", Late)
    server.plans = [{"body_delay": 2.0}]
    error, _ = _timed(max_attempts=2, timeout=0.5)
    assert server.received == 1
    assert error.details["request_sent"] is True
    assert error.details["retryable"] is False
    assert error.details["category"] == "timeout"


@pytest.mark.parametrize("status,category", [
    (403, "permission"), (401, "authentication"), (400, "invalid_request")])
def test_refusal_is_reported_from_its_status_without_waiting_for_the_body(status, category, server):
    # (2) The status line says it all; the body (3 s late) is never awaited.
    server.statuses = [status]
    server.plans = [{"body_delay": 3.0}]
    error, elapsed = _timed(max_attempts=3, timeout=2.0)
    assert elapsed < 1.0
    assert server.received == 1
    assert error.details["category"] == category
    assert error.details["status_code"] == status
    assert error.details["retryable"] is False
    assert "request_sent" not in error.details


def test_429_with_a_quota_code_is_not_retried(server):
    # (3)
    server.statuses = [429, 429, 429]
    server.error_body = json.dumps({"error": {"code": "insufficient_quota"}}).encode()
    error, _ = _timed(max_attempts=3, timeout=1)
    assert server.received == 1
    assert error.details["category"] == "rate_limit"
    assert error.details["retryable"] is False


def test_429_without_a_quota_code_is_retried(server):
    # (3)
    server.statuses = [429, 429, 429]
    server.error_body = json.dumps({"error": {"code": "rate_limited"}}).encode()
    error, _ = _timed(max_attempts=3, timeout=1)
    assert server.received == 3
    assert error.details["category"] == "rate_limit"
    assert error.details["retryable"] is True


def test_429_whose_body_never_arrives_is_an_ordinary_429(server):
    # (3) The quota code cannot be read, so it is left out: a plain rate limit,
    # reported within about the timeout.
    server.statuses = [429]
    server.plans = [{"body_delay": 5.0}]
    error, elapsed = _timed(max_attempts=1, timeout=0.5)
    assert elapsed < 1.5
    assert server.received == 1
    assert error.details["category"] == "rate_limit"
    assert error.details["status_code"] == 429
    assert error.details["retryable"] is True
    assert "request_sent" not in error.details


def test_429_whose_body_never_arrives_is_retried_like_any_429(server):
    # (3)
    server.statuses = [429]
    server.plans = [{"body_delay": 5.0}]
    started = time.monotonic()
    assert _ask(max_attempts=2, timeout=0.5).answers == ANSWER["answers"]
    assert time.monotonic() - started < 2.0
    assert server.received == 2


@pytest.mark.parametrize("plan", [{"trickle": 0.08}, {"trickle_head": 0.08}], ids=["body", "status-line"])
def test_trickled_answer_is_cut_at_the_timeout_and_its_connection_is_dropped(plan, server):
    # (4) No gap between bytes reaches requests' read timeout; only the
    # overall deadline ends the exchange.
    server.plans = [plan]
    error, elapsed = _timed(max_attempts=3, timeout=0.6)
    assert elapsed < 2.0
    _assert_cut_after_sending(error)
    assert server.received == 1
    # The cut connection did not go back to the pool for reuse.
    assert _ask(max_attempts=1, timeout=2).answers == ANSWER["answers"]
    assert server.connections == 2
    assert server.received == 2


def _record_watches(monkeypatch):
    watches = []
    original = implementation._Watch

    class Recording(original):
        __slots__ = ()

        def __init__(self, deadline):
            super().__init__(deadline)
            watches.append(self)

    monkeypatch.setattr(implementation, "_Watch", Recording)
    return watches


def _pooled_connections():
    pools = implementation._http().get_adapter(implementation._ENDPOINT).poolmanager.pools
    return [conn for key in pools.keys() for conn in list(pools[key].pool.queue)
            if conn is not None and conn.sock is not None]


def _shut(connection):
    # An idle socket has nothing to read; a shut one reads end-of-file at once.
    return urllib3.util.wait.wait_for_read(connection.sock, timeout=0)


def _wait_until(condition, limit=2.0):
    end = time.monotonic() + limit
    while not condition():
        if time.monotonic() > end:
            return False
        time.sleep(0.01)
    return True


def test_a_finished_exchange_is_detached_from_its_watch(server, monkeypatch):
    # (5) The connection went back to the pool; its old watch falling due
    # later must not cut it while it serves another call.
    watches = _record_watches(monkeypatch)
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    [watch] = watches
    [connection] = _pooled_connections()
    assert watch.connection is connection
    assert connection._watch is None
    watch.deadline = 0  # due now, by hand
    implementation._watchdog.add(watch)
    assert _wait_until(lambda: watch.expired)
    assert not _shut(connection)
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    assert server.connections == 1
    assert server.received == 2


def test_a_due_watch_leaves_a_pooled_connection_it_does_not_own(server):
    # (5) A watch naming the connection while the connection names no watch.
    _ask(max_attempts=1)
    [connection] = _pooled_connections()
    watch = implementation._Watch(0)
    watch.connection = connection
    assert connection._watch is None
    implementation._watchdog.add(watch)
    assert _wait_until(lambda: watch.expired)
    assert not _shut(connection)
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    assert server.connections == 1


def test_a_due_watch_cuts_the_connection_it_owns(server):
    # (5) The control for the two tests above: an attached watch does cut.
    _ask(max_attempts=1)
    [connection] = _pooled_connections()
    watch = implementation._Watch(0)
    implementation._watchdog.attach(connection, watch)
    implementation._watchdog.add(watch)
    assert _wait_until(lambda: watch.expired)
    implementation._watchdog.detach(connection)
    assert _shut(connection)
    # The pool sees the shut socket as dropped and opens a new connection.
    assert _ask(max_attempts=1).answers == ANSWER["answers"]
    assert server.connections == 2


def test_watchdog_thread_starts_lazily_as_a_daemon(server, monkeypatch):
    # (6)
    watchdog = implementation._Watchdog()
    monkeypatch.setattr(implementation, "_watchdog", watchdog)
    assert watchdog._thread is None
    _ask(max_attempts=1)
    assert watchdog._thread is not None and watchdog._thread.daemon
    assert watchdog._thread.is_alive()
    assert watchdog._watches == set()


@pytest.mark.parametrize("setup", [
    lambda server: None,
    lambda server: server.statuses.append(403),
    lambda server: server.statuses.extend([429, 429]),
    lambda server: setattr(server, "hang_up", True),
    lambda server: setattr(server, "body", b"not json"),
    lambda server: server.plans.append({"body_delay": 2.0}),
    lambda server: server.plans.append({"trickle": 0.05}),
], ids=["success", "refusal", "rate-limit", "hang-up", "malformed", "late-body", "expiry-trickle"])
def test_watch_registry_is_empty_after_every_outcome(setup, server, monkeypatch):
    # (6)
    watchdog = implementation._Watchdog()
    monkeypatch.setattr(implementation, "_watchdog", watchdog)
    watches = _record_watches(monkeypatch)
    setup(server)
    try:
        _ask(max_attempts=2, timeout=0.4)
    except RouterError:
        pass
    assert watches
    assert watchdog._watches == set()
    assert implementation._exchange.watch is None


def test_watch_registry_is_empty_after_a_refused_connection(clean, monkeypatch):
    # (6) Failure before any connection opened.
    watchdog = implementation._Watchdog()
    monkeypatch.setattr(implementation, "_watchdog", watchdog)
    monkeypatch.setattr(implementation, "_ENDPOINT", f"http://127.0.0.1:{_closed_port()}/v1/systemone")

    def refuse(*args, **kwargs):
        raise ConnectionRefusedError(10061, "refused")

    monkeypatch.setattr(urllib3.util.connection, "create_connection", refuse)
    with pytest.raises(RouterError):
        _ask(max_attempts=2, timeout=0.4)
    assert watchdog._watches == set()


def test_tls_protocol_version_refusal_is_tried_once(tls):
    # (7) A real handshake with no shared protocol version: not a certificate
    # problem and not a cut connection, so it fails the same way every time.
    server = tls(minimum_version=ssl.TLSVersion.TLSv1_3)
    implementation._shared_tls_context().maximum_version = ssl.TLSVersion.TLSv1_2
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=3, timeout=1)
    assert server.connections == 1
    assert server.received == 0
    assert caught.value.message == TLS_MESSAGE
    assert caught.value.details["category"] == "tls"
    assert caught.value.details["retryable"] is False
    assert "request_sent" not in caught.value.details
    _assert_no_leak(caught.value, server.server_address[1])


# --- a forked child starts its transport from nothing ------------------------


def test_reset_after_fork_does_not_wait_for_a_lock_held_by_a_lost_thread(clean, monkeypatch):
    # (9) In a child, a thread that held the lock at fork time does not exist
    # and never releases it. Simulated by calling the reset hook directly.
    for name in ("_transport_lock", "_session", "_session_pid", "_tls_context",
                 "_tls_context_source", "_watchdog"):
        monkeypatch.setattr(implementation, name, getattr(implementation, name))
    old_lock, old_watchdog = implementation._transport_lock, implementation._watchdog
    held, release = threading.Event(), threading.Event()

    def hold():
        with old_lock:
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(5)
    try:
        started = time.monotonic()
        implementation._reset_transport_after_fork()
        assert time.monotonic() - started < 0.5
        assert implementation._transport_lock is not old_lock
        assert implementation._watchdog is not old_watchdog
        assert implementation._session is None and implementation._tls_context is None
        result = []
        worker = threading.Thread(target=lambda: result.append(
            (implementation._http(), implementation._shared_tls_context())), daemon=True)
        worker.start()
        worker.join(2)
        assert not worker.is_alive(), "_http() waited for the lost thread's lock"
        assert result[0][0] is implementation._http()
        assert old_lock.locked()
    finally:
        release.set()
        holder.join(5)
        implementation._close_connections()


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="no os.register_at_fork on this platform")
def test_reset_is_registered_to_run_in_a_forked_child(monkeypatch):
    # (9) Load a second copy of the module with a recording register_at_fork.
    import importlib.util
    import sys

    registered = []
    monkeypatch.setattr(os, "register_at_fork", lambda **kwargs: registered.append(kwargs))
    name = "skell_e_router._classification_fork_probe"
    spec = importlib.util.spec_from_file_location(name, implementation.__file__)
    probe = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, probe)
    spec.loader.exec_module(probe)
    assert registered == [{"after_in_child": probe._reset_transport_after_fork}]


# --- the caller's key is the one that is sent --------------------------------


def test_netrc_entry_never_replaces_the_callers_key(server, monkeypatch, tmp_path):
    # (10) requests applies a matching netrc entry when a request has no auth.
    netrc = tmp_path / "netrc"
    netrc.write_text("machine 127.0.0.1\nlogin netrc-user\npassword netrc-password\n")
    monkeypatch.setenv("NETRC", str(netrc))
    assert requests.utils.get_netrc_auth(server.url) == ("netrc-user", "netrc-password")
    _ask(config={"typesafe_api_key": "key-one"})
    _ask(config={"typesafe_api_key": "key-two"})
    assert [row["authorization"] for row in server.seen] == ["Bearer key-one", "Bearer key-two"]
    assert not any((row["authorization"] or "").startswith("Basic") for row in server.seen)


# --- an unknown phase is treated as sent -------------------------------------


def test_transport_failure_of_unknown_phase_is_marked_sent():
    # (11)
    failure = implementation._transport_failure(requests.ConnectionError(), None, False)
    assert type(failure) is requests.ConnectionError
    assert failure.request_sent is True


def test_transport_failure_that_expired_while_opening_is_an_unsent_connect_timeout():
    # (11)
    failure = implementation._transport_failure(requests.ConnectionError(), False, True)
    assert type(failure) is requests.ConnectTimeout
    assert not getattr(failure, "request_sent", False)


def test_transport_failure_that_expired_after_sending_is_a_sent_read_timeout():
    # (11)
    failure = implementation._transport_failure(requests.ConnectionError(), True, True)
    assert type(failure) is requests.ReadTimeout
    assert failure.request_sent is True


@pytest.mark.parametrize("sent", [None, False, True])
def test_transport_failure_leaves_other_errors_to_the_general_handling(sent):
    # (11)
    assert implementation._transport_failure(requests.exceptions.InvalidHeader(), sent, False) is None
