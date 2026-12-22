"""classify() keeps its connections open and reads the CA list once.

These tests talk to a local server on 127.0.0.1, never to the provider.
"""

import datetime
import ipaddress
import json
import ssl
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

    def do_POST(self):
        server = self.server
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if server.drop_reused and self.served:
            # The connection was reused and the server hangs up with no answer.
            self.close_connection = True
            return
        with server.lock:
            server.seen.append({
                "authorization": self.headers.get("Authorization"),
                "cookie": self.headers.get("Cookie"),
            })
        body = json.dumps(ANSWER).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if server.set_cookie:
            self.send_header("Set-Cookie", "session=abc; Path=/")
        self.end_headers()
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

    def get_request(self):
        sock, addr = super().get_request()
        with self.lock:
            self.connections += 1
        if self.tls_context is not None:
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


def _serve(monkeypatch, tls_context=None):
    server = _Server(tls_context)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setattr(implementation, "_ENDPOINT", server.url)
    return server


@pytest.fixture
def server(clean, monkeypatch):
    server = _serve(monkeypatch)
    yield server
    server.shutdown()
    server.server_close()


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


def test_reused_connection_dropped_mid_request_is_a_retryable_connection_error(server):
    server.drop_reused = True
    _ask(max_attempts=1)
    with pytest.raises(RouterError) as caught:
        _ask(max_attempts=1)
    assert caught.value.code == "PROVIDER_ERROR"
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is True
    assert caught.value.__context__ is None


def test_reused_connection_dropped_mid_request_succeeds_on_the_next_attempt(server):
    server.drop_reused = True
    _ask(max_attempts=1)
    assert _ask(max_attempts=2).answers == ANSWER["answers"]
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


DROPPED = "HTTPSConnectionPool(host='api.typesafe.ai', port=443): Max retries exceeded with url: " \
          "/v1/systemone (Caused by SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING] " \
          "EOF occurred in violation of protocol (_ssl.c:1006)')))"
BAD_CERT = "HTTPSConnectionPool(host='api.typesafe.ai', port=443): Max retries exceeded with url: " \
           "/v1/systemone (Caused by SSLError(SSLCertVerificationError(1, '[SSL: " \
           "CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate')))"


@pytest.mark.parametrize("attempts", [1, 3])
def test_dropped_secure_connection_is_a_retryable_connection_error(attempts, fake_http):
    fake_http.side_effect = requests.exceptions.SSLError(DROPPED + " env-key private-state")
    with pytest.raises(RouterError) as caught:
        classify("jev", "private-state", QUESTIONS, max_attempts=attempts)
    assert fake_http.call_count == attempts
    assert caught.value.code == "PROVIDER_ERROR"
    assert caught.value.message == "Provider connection failed."
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is True
    assert "env-key" not in str(caught.value) and "private-state" not in str(caught.value)
    assert caught.value.__context__ is None


def test_dropped_secure_connection_then_success(fake_http):
    from tests.test_classification import http_response

    fake_http.side_effect = [requests.exceptions.SSLError(DROPPED), http_response()]
    assert classify("jev", "text", QUESTIONS).answers == ANSWER["answers"]
    assert fake_http.call_count == 2


def test_certificate_failure_is_not_retried(fake_http):
    fake_http.side_effect = requests.exceptions.SSLError(BAD_CERT)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert fake_http.call_count == 1
    assert caught.value.details["retryable"] is False
    assert caught.value.details["category"] == "provider_error"
    assert caught.value.__context__ is None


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


def _server_context(tmp_path, ca_key, ca_cert, label):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]))
            .issuer_name(ca_cert.subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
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

    def start(trusted=True):
        authority = (trusted_key, trusted_cert) if trusted else (other_key, other_cert)
        server = _serve(monkeypatch, _server_context(tmp_path, *authority, "ok" if trusted else "bad"))
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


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
    assert caught.value.details["category"] == "provider_error"
    assert server.seen == []
