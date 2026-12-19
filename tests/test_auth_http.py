"""HTTP-level tests for muse_code_login against synthetic localhost servers."""

import importlib.util
import json
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

LOGIN_FILE = Path(__file__).resolve().parent.parent / "muse_code_login.py"


def _load():
    spec = importlib.util.spec_from_file_location("muse_code_login_http", LOGIN_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def login():
    return _load()


@pytest.fixture
def server():
    """Yield start(handler_fn) -> base URL; handler_fn(handler) writes the reply."""
    servers = []
    stop = threading.Event()

    def start(fn):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.server.hits.append(self.path)
                fn(self)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        httpd.daemon_threads = True
        httpd.hits = []
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return httpd

    start.stop = stop
    yield start
    stop.set()
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def _url(httpd, path="/x"):
    return f"http://127.0.0.1:{httpd.server_address[1]}{path}"


def _json_reply(handler, payload, status=200):
    body = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def test_success_roundtrip(login, server):
    httpd = server(lambda h: _json_reply(h, {"ok": 1}))
    body, status = login._post_form(_url(httpd), {"a": "b"})
    assert (body, status) == ({"ok": 1}, 200)


def test_login_identifies_plugin_on_every_post(login, server, monkeypatch):
    seen = []

    def reply(handler):
        agent = handler.headers.get("User-Agent")
        seen.append((handler.path, agent))
        if not agent:
            handler.send_response(302)
            handler.send_header("Location", "/unsupportedbrowser")
            handler.end_headers()
            return
        _json_reply(handler, {
            "/device": {"device_code": "dev", "user_code": "code",
                        "verification_uri": "https://auth.meta.com/device", "interval": 5, "expires_in": 60},
            "/token": {"access_token": "synthetic-token"},
            "/key": {"api_key": "synthetic-key", "user_id": "synthetic"},
        }[handler.path])

    httpd = server(reply)
    monkeypatch.setattr(login, "DEVICE_URL", _url(httpd, "/device"))
    monkeypatch.setattr(login, "TOKEN_URL", _url(httpd, "/token"))
    monkeypatch.setattr(login, "KEY_URL", _url(httpd, "/key"))
    device = login.device_authorize()
    token = login.poll_token(device["device_code"], device["interval"], device["expires_in"])
    assert login.mint_key(token)["apiKey"] == "synthetic-key"
    assert seen == [(path, "hermes-muse-code") for path in ("/device", "/token", "/key")]


def test_http_proxy_and_no_proxy_bypass(login, server, monkeypatch):
    origin = server(lambda h: _json_reply(h, {"path": "direct"}))
    proxy = server(lambda h: _json_reply(h, {"path": "proxy"}))
    monkeypatch.setenv("HTTP_PROXY", _url(proxy, ""))
    assert login._post_form(_url(origin), {}) == ({"path": "proxy"}, 200)
    assert proxy.hits == [_url(origin)] and origin.hits == []
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    assert login._post_form(_url(origin), {}) == ({"path": "direct"}, 200)
    assert proxy.hits == [_url(origin)] and origin.hits == ["/x"]


def test_https_proxy_connect_keeps_application_data_inside_tls(login, tmp_path, monkeypatch):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
        "-subj", "/CN=auth.test", "-addext", "subjectAltName=DNS:auth.test",
        "-keyout", str(key), "-out", str(cert),
    ], check=True, capture_output=True, timeout=15)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    observed = []

    class Proxy(BaseHTTPRequestHandler):
        def do_CONNECT(self):
            observed.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()
            with context.wrap_socket(self.connection, server_side=True) as tls:
                with tls.makefile("rb") as reader:
                    data = []
                    while line := reader.readline():
                        if line == b"\r\n":
                            break
                        data.append(line.lower())
                    headers = b"".join(data)
                    observed.append((b"proxy-authorization:" in headers, b"authorization: bearer synthetic" in headers))
                    reader.read(2)  # the synthetic JSON body is {}
                    tls.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}')

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as proxy:
        worker = threading.Thread(target=proxy.serve_forever, daemon=True)
        worker.start()
        try:
            monkeypatch.setenv("HTTPS_PROXY", _url(proxy, ""))
            assert login._post_json("https://auth.test/x", {}, "synthetic") == ({}, 200)
            assert observed == [("auth.test:443", None), (False, True)]
        finally:
            proxy.shutdown()
            worker.join(timeout=2)


def test_stalled_connect_obeys_deadline_and_releases_proxy_socket(login, monkeypatch):
    seen = threading.Event()
    closed = threading.Event()

    class Proxy(BaseHTTPRequestHandler):
        def do_CONNECT(self):
            seen.set()
            self.connection.settimeout(3)
            if self.connection.recv(1) == b"":
                closed.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as proxy:
        worker = threading.Thread(target=proxy.serve_forever, daemon=True)
        worker.start()
        try:
            monkeypatch.setenv("HTTPS_PROXY", _url(proxy, ""))
            monkeypatch.setattr(login, "REQUEST_TIMEOUT_SECS", 0.4)
            with pytest.raises(login.LoginTimeout):
                login._post_form("https://auth.test/x", {})
            assert seen.is_set()
            assert closed.wait(1)
        finally:
            proxy.shutdown()
            worker.join(timeout=2)


def test_refuses_non_https_remote(login):
    with pytest.raises(login.LoginError, match="non-https"):
        login._post_form("http://example.com/x", {})


def test_refuses_redirect_without_following(login, server):
    target = server(lambda h: _json_reply(h, {"leak": 1}))

    def redirect(h):
        h.send_response(302)
        h.send_header("Location", _url(target, "/stolen"))
        h.send_header("Content-Length", "0")
        h.end_headers()

    origin = server(redirect)
    for call in (
        lambda: login._post_form(_url(origin), {}),
        lambda: login._post_form_lenient(_url(origin), {}),
        lambda: login._post_json(_url(origin), {}, "synthetic-bearer"),
    ):
        with pytest.raises(login.LoginError, match="redirect"):
            call()
    assert target.hits == []


def test_body_cap_declared_and_streamed(login, server):
    big = b"x" * (login.MAX_BODY_BYTES + 10)

    def declared(h):
        h.send_response(200)
        h.send_header("Content-Length", str(len(big)))
        h.end_headers()
        h.wfile.write(big)

    def chunked_unknown_length(h):
        h.send_response(200)
        h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.write(big)
        h.close_connection = True

    for fn in (declared, chunked_unknown_length):
        httpd = server(fn)
        with pytest.raises(login.LoginError, match="size limit"):
            login._post_form(_url(httpd), {})


def test_slow_drip_body_hits_total_deadline(login, server, monkeypatch):
    def drip(h):
        h.send_response(200)
        h.send_header("Content-Length", "1000")
        h.end_headers()
        try:
            for _ in range(1000):
                h.wfile.write(b" ")
                h.wfile.flush()
                time.sleep(0.05)
        except OSError:
            pass

    httpd = server(drip)
    monkeypatch.setattr(login, "REQUEST_TIMEOUT_SECS", 0.5)
    start = time.monotonic()
    with pytest.raises(login.LoginTimeout):
        login._post_form(_url(httpd), {})
    assert time.monotonic() - start < 3


def test_slow_drip_headers_hit_deadline(login, server, monkeypatch):
    def stall(h):
        time.sleep(5)

    httpd = server(stall)
    monkeypatch.setattr(login, "REQUEST_TIMEOUT_SECS", 0.4)
    start = time.monotonic()
    with pytest.raises(login.LoginTimeout):
        login._post_form(_url(httpd), {})
    assert time.monotonic() - start < 3


def test_poll_total_deadline_covers_slow_request(login, server, monkeypatch):
    def stall(h):
        time.sleep(5)

    httpd = server(stall)
    monkeypatch.setattr(login, "TOKEN_URL", _url(httpd))
    start = time.monotonic()
    with pytest.raises(login.LoginError, match="timed out"):
        login.poll_token("dev", 1, 0.5)
    assert time.monotonic() - start < 3


def test_poll_expiry_after_pending(login, server, monkeypatch):
    httpd = server(lambda h: _json_reply(h, {"error": "authorization_pending"}, 400))
    monkeypatch.setattr(login, "TOKEN_URL", _url(httpd))
    monkeypatch.setattr(login, "MIN_POLL_INTERVAL_SECS", 0.05)
    start = time.monotonic()
    with pytest.raises(login.LoginError, match="timed out waiting"):
        login.poll_token("dev", 0.05, 0.6)
    assert 0.4 < time.monotonic() - start < 3
    assert len(httpd.hits) >= 2


def test_poll_succeeds_after_pending_http_400(login, server, monkeypatch):
    state = {"n": 0}

    def reply(h):
        state["n"] += 1
        if state["n"] < 2:
            _json_reply(h, {"error": "authorization_pending"}, 400)
        else:
            _json_reply(h, {"access_token": "synthetic-token"})

    httpd = server(reply)
    monkeypatch.setattr(login, "TOKEN_URL", _url(httpd))
    monkeypatch.setattr(login, "MIN_POLL_INTERVAL_SECS", 0.05)
    assert login.poll_token("dev", 0.05, 10) == "synthetic-token"


def test_poll_rejects_a_success_payload_on_http_error(login, server, monkeypatch):
    httpd = server(lambda h: _json_reply(h, {"access_token": "synthetic"}, 500))
    monkeypatch.setattr(login, "TOKEN_URL", _url(httpd))
    with pytest.raises(login.LoginError, match="HTTP 500"):
        login.poll_token("dev", 1, 10)


def test_short_response_is_rejected_even_if_json_is_complete(login, server):
    def short_reply(handler):
        handler.send_response(200)
        handler.send_header("Content-Length", "10")
        handler.end_headers()
        handler.wfile.write(b"{}")

    with pytest.raises(login.LoginError, match="incomplete"):
        login._post_form(_url(server(short_reply)), {})


def test_cancel_interrupts_polling_wait(login, server, monkeypatch):
    httpd = server(lambda h: _json_reply(h, {"error": "authorization_pending"}, 400))
    monkeypatch.setattr(login, "TOKEN_URL", _url(httpd))
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    start = time.monotonic()
    with pytest.raises(login.LoginCancelled):
        login.poll_token("dev", 30, 600, cancel)
    assert time.monotonic() - start < 3


def test_cancel_interrupts_in_flight_request(login, server, monkeypatch):
    def stall(h):
        time.sleep(5)

    httpd = server(stall)
    monkeypatch.setattr(login, "TOKEN_URL", _url(httpd))
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    start = time.monotonic()
    with pytest.raises(login.LoginCancelled):
        login.poll_token("dev", 1, 600, cancel)
    assert time.monotonic() - start < 3


def test_cancelled_before_start_makes_no_request(login, server, monkeypatch):
    httpd = server(lambda h: _json_reply(h, {}))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(login.LoginCancelled):
        login._post_form(_url(httpd), {}, cancel)
    assert httpd.hits == []


def test_errors_are_sanitized(login, server):
    sentinel = "synthetic-secret-sentinel"
    httpd = server(lambda h: _json_reply(h, {"error": sentinel}, 500))
    with pytest.raises(login.LoginError) as caught:
        login._post_json(_url(httpd), {}, sentinel)
    assert sentinel not in str(caught.value)
    assert "HTTP 500" in str(caught.value)

    bad = server(lambda h: (h.send_response(200), h.send_header("Content-Length", "9"),
                            h.end_headers(), h.wfile.write(sentinel[:9].encode())))
    with pytest.raises(login.LoginError) as caught:
        login._post_form(_url(bad), {})
    assert sentinel[:9] not in str(caught.value)
    assert caught.value.__cause__ is None


def test_connection_refused_is_sanitized(login):
    with pytest.raises(login.LoginError) as caught:
        login._post_form("http://127.0.0.1:1/x", {})
    assert "127.0.0.1:1" in str(caught.value)
    assert "ConnectionRefusedError" in str(caught.value)


def test_main_keyboard_interrupt_cancels(login, tmp_path, monkeypatch, capsys):
    def boom(cancel=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(login, "device_authorize", boom)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(LOGIN_FILE.parent))
    assert login.main(["--cache", str(tmp_path / "c.json")], open_browser=False) == 130
    assert "cancelled" in capsys.readouterr().err


def test_login_sends_identity_accept_encoding_and_rejects_ambiguous_length_and_nan(login, server):
    seen_encoding = []

    def ok_reply(handler):
        seen_encoding.append(handler.headers.get("Accept-Encoding"))
        _json_reply(handler, {"ok": 1})

    httpd = server(ok_reply)
    assert login._post_form(_url(httpd), {}) == ({"ok": 1}, 200)
    assert seen_encoding == ["identity"]

    def duplicate_cl(handler):
        handler.send_response(200)
        handler.send_header("Content-Length", "2")
        handler.send_header("Content-Length", "4")
        handler.end_headers()
        handler.wfile.write(b"{}")

    with pytest.raises(login.LoginError, match="ambiguous Content-Length"):
        login._post_form(_url(server(duplicate_cl)), {})

    def nan_reply(handler):
        raw = b'{"interval":NaN}'
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)

    with pytest.raises(login.LoginError, match="invalid JSON"):
        login._post_form(_url(server(nan_reply)), {})

    for bad_interval, bad_expires in ((float("nan"), 60), (-1, 60), (5, float("inf")), (5, -1)):
        with pytest.raises(login.LoginError, match="timing"):
            login.poll_token("dev", bad_interval, bad_expires)
