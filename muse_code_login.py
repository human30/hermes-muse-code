"""One-time Meta device-code login for the muse-code subscription plugin.

Performs the login, mints the stable account-bound inference key, and
writes the credential cache the provider reads. Stdlib only.

The flow parameters are compatible with the published behavior of oh-my-pi
(MIT-licensed; see NOTICE). No third-party CLI is required.
"""

import argparse
import base64
import http.client
import json
import math
import os
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser

CLIENT_ID = "1031625952748946"
DEVICE_URL = "https://auth.meta.com/oidc/device/authorization/"
TOKEN_URL = "https://auth.meta.com/oidc/device/token/"
KEY_URL = "https://api.meta.ai/muse-code/key"
API_VERSION = "1.0.0"
AUTH_CONTRACT_VERSION = 1
REQUEST_TIMEOUT_SECS = 25
MAX_BODY_BYTES = 64 * 1024
MIN_POLL_INTERVAL_SECS = 1.0
SLOW_DOWN_INCREMENT_SECS = 5.0
_AUTH_HEADERS = {
    "Accept": "application/json",
    "Accept-Encoding": "identity",
    # http.client omits this by default. Meta redirects unidentified clients
    # to a browser support page instead of returning device authorization JSON.
    "User-Agent": "hermes-muse-code",
    "x-api-version": API_VERSION,
}
_FORM_HEADERS = {**_AUTH_HEADERS, "Content-Type": "application/x-www-form-urlencoded"}
TOKEN_ERRORS = frozenset({
    "access_denied", "expired_token", "invalid_grant", "invalid_client",
    "unauthorized_client", "unsupported_grant_type", "invalid_request",
})


class LoginError(Exception):
    """Fatal login failure with a human-readable message."""


class LoginTimeout(LoginError):
    """A request or the whole login ran past its monotonic deadline."""


class LoginCancelled(LoginError):
    """The caller cancelled the login."""


class _Budget:
    """Monotonic deadline plus a cancel event shared by a request or a flow."""

    def __init__(self, seconds, cancel=None, parent=None):
        now = time.monotonic()
        self.deadline = now + max(0.0, float(seconds))
        self.cancel = cancel if cancel is not None else threading.Event()
        if parent is not None:
            self.deadline = min(self.deadline, parent.deadline)
            self.cancel = parent.cancel

    def remaining(self):
        return self.deadline - time.monotonic()

    def check(self):
        if self.cancel.is_set():
            raise LoginCancelled("login cancelled")
        if self.remaining() <= 0:
            raise LoginTimeout("login timed out")


def _is_loopback(host):
    return host in ("localhost", "127.0.0.1", "::1")


def _watchdog(held, budget, done, fired):
    """Abort the socket when the deadline passes or the caller cancels.

    Socket timeouts only bound each recv, so a server dripping bytes could
    otherwise hold a request open indefinitely. Shutting the socket down from
    here wakes any blocked read, including header and body phases.
    """
    while not done.wait(0.02):
        if budget.cancel.is_set() or budget.remaining() <= 0:
            fired.append("cancel" if budget.cancel.is_set() else "timeout")
            sock = held[0] if held else None
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            return


def _connect_in_budget(conn, budget):
    """Bound the caller even if the system resolver blocks inside connect()."""
    connected = threading.Event()
    abandoned = threading.Event()
    errors = []

    def connect():
        try:
            conn.connect()
        except Exception as exc:
            errors.append(exc)
        finally:
            connected.set()
            if abandoned.is_set():
                conn.close()

    threading.Thread(target=connect, daemon=True).start()
    try:
        while not connected.wait(min(0.02, max(0, budget.remaining()))):
            budget.check()
        budget.check()
        if errors:
            raise errors[0]
    except BaseException:
        abandoned.set()
        # An HTTP CONNECT may be reading proxy headers through a socket file;
        # close alone cannot wake it while that file still has a reference.
        sock = conn.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if connected.is_set():
            conn.close()
        raise


def _connection(parts: urllib.parse.SplitResult, budget):
    host = parts.hostname or ""
    if parts.scheme == "https" and host:
        conn_cls = http.client.HTTPSConnection
    elif parts.scheme == "http" and _is_loopback(host):
        conn_cls = http.client.HTTPConnection
    else:
        raise LoginError("refusing non-https authentication URL")
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    timeout = max(0.01, budget.remaining())
    proxies = urllib.request.getproxies_environment()
    proxy_url = proxies.get(parts.scheme)
    if not proxy_url or urllib.request.proxy_bypass_environment(parts.netloc, proxies):
        return conn_cls(host, parts.port, timeout=timeout), path, {}

    proxy = urllib.parse.urlsplit(proxy_url if "://" in proxy_url else "http://" + proxy_url)
    if proxy.scheme != "http" or not proxy.hostname or proxy.path not in ("", "/") or proxy.query or proxy.fragment:
        raise LoginError("unsupported authentication proxy; use an HTTP proxy with CONNECT for HTTPS")
    if proxy.port is not None and not 1 <= proxy.port <= 65535:
        raise ValueError("invalid proxy port")
    proxy_headers = {}
    if proxy.username is not None:
        user = urllib.parse.unquote(proxy.username)
        password = urllib.parse.unquote(proxy.password or "")
        encoded = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
        proxy_headers["Proxy-Authorization"] = f"Basic {encoded}"
    conn = conn_cls(proxy.hostname, proxy.port or 80, timeout=timeout)
    if parts.scheme == "https":
        conn.set_tunnel(host, parts.port or 443, headers=proxy_headers)
        return conn, path, {}
    # HTTP origins are permitted only for local test peers.
    return conn, urllib.parse.urlunsplit(parts._replace(fragment="")), {"Host": parts.netloc, **proxy_headers}


def _reject_json_constant(_token):
    raise ValueError("invalid JSON constant")


def _declared_content_length(response, url):
    raw_values = response.headers.get_all("Content-Length") or []
    if not raw_values:
        return None
    lengths = set()
    for raw in raw_values:
        text = raw.strip()
        if not text.isascii() or not text.isdigit():
            raise LoginError(f"request to {url} failed: invalid Content-Length")
        lengths.add(int(text))
    if len(lengths) != 1:
        raise LoginError(f"request to {url} failed: ambiguous Content-Length")
    return next(iter(lengths))


def _request(url, data, headers, parent, *, lenient):
    """One bounded HTTP POST; return (decoded JSON or None, status).

    No redirects are followed (a redirect would replay credentials to another
    host), the whole exchange shares one monotonic deadline, and the body is
    capped. Errors never include response bodies or exception text.
    """
    budget = _Budget(REQUEST_TIMEOUT_SECS, parent=parent)
    budget.check()
    parts = urllib.parse.urlsplit(url)
    try:
        conn, path, proxy_headers = _connection(parts, budget)
    except ValueError:
        raise LoginError("invalid authentication proxy or endpoint configuration") from None
    done = threading.Event()
    fired = []
    held = []  # http.client drops conn.sock once a response owns it
    watcher = threading.Thread(
        target=_watchdog, args=(held, budget, done, fired), daemon=True,
    )
    watcher.start()
    response = None
    try:
        _connect_in_budget(conn, budget)
        held.append(conn.sock)
        budget.check()
        conn.request("POST", path, body=data, headers={**headers, **proxy_headers})
        response = conn.getresponse()
        status = response.status
        if 300 <= status < 400:
            raise LoginError(f"request to {url} refused a redirect: HTTP {status}")
        if status >= 400 and not lenient:
            raise LoginError(f"request to {url} failed: HTTP {status}")
        declared = _declared_content_length(response, url)
        if declared is not None and declared > MAX_BODY_BYTES:
            raise LoginError(f"response from {url} exceeded the size limit")
        chunks, total = [], 0
        while True:
            budget.check()
            chunk = response.read1(min(4096, MAX_BODY_BYTES + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_BODY_BYTES:
                raise LoginError(f"response from {url} exceeded the size limit")
            chunks.append(chunk)
        budget.check()
        if response.length:
            raise LoginError(f"request to {url} failed: incomplete response")
        try:
            decoded = json.loads(
                b"".join(chunks).decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
            return decoded, status
        except (ValueError, RecursionError):
            if lenient:
                return None, status
            raise LoginError(f"request to {url} failed: invalid JSON") from None
    except LoginError as exc:
        if fired or isinstance(exc, (LoginTimeout, LoginCancelled)):
            raise _abort_error(url, budget, fired) from None
        raise
    except Exception as exc:
        if fired or budget.cancel.is_set() or budget.remaining() <= 0:
            raise _abort_error(url, budget, fired) from None
        raise LoginError(f"request to {url} failed: {type(exc).__name__}") from None
    finally:
        done.set()
        if response is not None:
            response.close()
        conn.close()
        watcher.join(1)


def _abort_error(url, budget, fired):
    if budget.cancel.is_set() or "cancel" in fired:
        return LoginCancelled("login cancelled")
    return LoginTimeout(f"request to {url} timed out")


def _post_form(url, params, cancel=None):
    """POST form-encoded params; HTTP errors raise."""
    return _request(url, urllib.parse.urlencode(params).encode(), _FORM_HEADERS,
                    _Budget(REQUEST_TIMEOUT_SECS, cancel), lenient=False)


def _post_form_lenient(url, params, budget=None):
    """POST form params; return (body, status) without raising on HTTP errors.

    The token endpoint answers pending/slow_down polls with HTTP errors as
    part of the normal flow: callers classify instead of catching.
    """
    return _request(url, urllib.parse.urlencode(params).encode(), _FORM_HEADERS,
                    budget or _Budget(REQUEST_TIMEOUT_SECS), lenient=True)


def _post_json(url, payload, bearer, cancel=None):
    """POST a JSON payload with bearer auth; return the decoded body."""
    headers = {
        **_AUTH_HEADERS,
        "Content-Type": "application/json",
        "Authorization": f"Bearer {bearer}",
    }
    return _request(url, json.dumps(payload).encode(), headers,
                    _Budget(REQUEST_TIMEOUT_SECS, cancel), lenient=False)


def _valid_verification_url(url):
    if not isinstance(url, str) or not url.isprintable() or "\\" in url or any(c.isspace() for c in url):
        return False
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and parts.netloc.lower() in ("auth.meta.com", "auth.meta.com:443")


def _valid_action_url(url):
    if (
        not isinstance(url, str)
        or not 1 <= len(url) <= 512
        or not url.isprintable()
        or "\\" in url
        or any(c.isspace() for c in url)
    ):
        return False
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    return (
        parts.scheme == "https"
        and bool(parts.hostname)
        and parts.username is None
        and parts.password is None
    )


def _valid_seconds(value):
    if isinstance(value, bool):
        return False
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(seconds) and 0 < seconds <= threading.TIMEOUT_MAX


def device_authorize(cancel=None):
    """Start the device flow; return device_code, user_code, urls, timing."""
    body, _ = _post_form(DEVICE_URL, {"client_id": CLIENT_ID}, cancel)
    if not isinstance(body, dict) or body.get("error"):
        raise LoginError("device authorization returned an unexpected response")
    required = ("device_code", "user_code", "verification_uri", "interval", "expires_in")
    if any(not body.get(field) for field in required):
        raise LoginError("device authorization response is missing fields")
    for field in ("device_code", "user_code"):
        code = body[field]
        if not isinstance(code, str) or not code.strip() or not code.isprintable():
            raise LoginError("invalid device authorization code")
    for field in ("verification_uri", "verification_uri_complete"):
        if body.get(field) and not _valid_verification_url(body[field]):
            raise LoginError("invalid Meta verification URL")
    if not all(_valid_seconds(body[k]) for k in ("interval", "expires_in")):
        raise LoginError("invalid device authorization timing")
    return body


def poll_token(device_code, interval_seconds, expires_in_seconds, cancel=None):
    """Poll until the user completes the browser step; return access_token.

    The expiry deadline is monotonic and covers every request (including slow
    bodies) and every wait; ``cancel`` (a threading.Event) interrupts both.
    """
    if interval_seconds is None or (not isinstance(interval_seconds, bool) and interval_seconds == 0):
        interval = max(MIN_POLL_INTERVAL_SECS, 5.0)
    elif _valid_seconds(interval_seconds):
        interval = max(MIN_POLL_INTERVAL_SECS, float(interval_seconds))
    else:
        raise LoginError("invalid device authorization timing")
    if expires_in_seconds is None:
        expires = 600.0
    elif _valid_seconds(expires_in_seconds):
        expires = float(expires_in_seconds)
    else:
        raise LoginError("invalid device authorization timing")
    overall = _Budget(expires, cancel)
    slow_downs = 0
    while True:
        try:
            overall.check()
            body, status = _post_form_lenient(
                TOKEN_URL,
                {
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "client_id": CLIENT_ID,
                    "device_code": device_code,
                },
                _Budget(REQUEST_TIMEOUT_SECS, parent=overall),
            )
        except LoginCancelled:
            raise
        except LoginTimeout:
            break
        if not isinstance(body, dict):
            body = {"error": "unreadable token response"}
        error = body.get("error")
        if not error:
            if not 200 <= status < 300:
                raise LoginError(f"token request failed: HTTP {status}")
            access = body.get("access_token")
            if not isinstance(access, str) or not access.strip():
                raise LoginError("token response has no access_token")
            return access
        if error == "slow_down":
            slow_downs += 1
            interval = max(MIN_POLL_INTERVAL_SECS, interval + SLOW_DOWN_INCREMENT_SECS)
        elif error != "authorization_pending":
            detail = error if isinstance(error, str) and error in TOKEN_ERRORS else "unknown token error"
            raise LoginError(f"login failed: {detail}")
        remaining = overall.remaining()
        if remaining <= 0:
            break
        if overall.cancel.wait(min(interval, remaining)):
            raise LoginCancelled("login cancelled")
    if slow_downs:
        raise LoginError("login timed out after slow_down responses (check VM clock drift)")
    raise LoginError("login timed out waiting for browser approval")


def mint_key(access_token, onboard=True, cancel=None):
    """Exchange the account token for the stable subscription key."""
    body, _ = _post_json(KEY_URL, {"onboard": bool(onboard)}, access_token, cancel)
    if not isinstance(body, dict) or body.get("error"):
        raise LoginError("key endpoint returned an unexpected response")
    if body.get("is_subs_active") is False:
        raise LoginError("Muse Code subscription is inactive for this account")
    api_key = body.get("api_key", "")
    payment_pending = body.get("require_payment") is True
    if payment_pending or not isinstance(api_key, str) or not api_key.strip():
        action = body.get("action_url") or body.get("require_payment_action_url")
        raw_action = action.strip() if isinstance(action, str) else ""
        safe_action = raw_action if _valid_action_url(raw_action) else ""
        if payment_pending or raw_action:
            raise LoginError(
                f"Muse Code subscription is required{': ' + safe_action if safe_action else ''}"
            )
        raise LoginError("key response is missing api_key")
    if not api_key.isprintable() or not api_key.isascii() or len(api_key.strip().split()) != 1:
        raise LoginError("key endpoint returned an invalid api_key")
    email, account = body.get("user_email"), body.get("user_id")
    if type(account) is int and account > 0:
        account = str(account)
    for value in (email, account):
        if value is not None and (not isinstance(value, str) or not value.isprintable()):
            raise LoginError("key response has an invalid account identity")
    email = (email or "").strip().lower() or None
    account = (account or "").strip() or email
    if not account:
        raise LoginError("key response is missing account identity")
    return {
        "oauthAccessToken": access_token,
        "apiKey": api_key.strip(),
        "accountId": account,
        "email": email,
    }


def write_cache(credentials, path, *, confined_home=None):
    """Persist credentials with owner-only permissions where supported.

    Retention minimization: only apiKey/accountId/email touch disk. The
    OAuth access token has unknown broader scope and nothing reads it back,
    so it must never be persisted — sanitize at the sink, whatever the
    caller passes in.
    """
    raw_key = credentials.get("apiKey") if isinstance(credentials, dict) else None
    if (
        not isinstance(raw_key, str)
        or not raw_key.strip()
        or not raw_key.isprintable()
        or not raw_key.isascii()
        or len(raw_key.strip().split()) != 1
    ):
        raise ValueError("credential cache requires a valid apiKey")
    cached = {
        "apiKey": raw_key.strip(),
        "accountId": credentials.get("accountId"),
    }
    if credentials.get("email"):
        cached["email"] = credentials["email"]
    import stat
    import tempfile
    from pathlib import Path

    target = Path(path).absolute()

    def check():
        if confined_home is not None and not target.resolve().is_relative_to(Path(confined_home).resolve()):
            raise OSError("cache path outside active profile")
        try:
            info = target.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("cache target is not a regular unlinked file")

    check()
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    check()
    fd, staging = tempfile.mkstemp(prefix=".muse-code-", dir=target.parent)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except Exception:
            os.close(fd)
            raise
        with fh:
            json.dump(cached, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        if not hasattr(os, "fchmod"):
            try:
                os.chmod(staging, 0o600)
            except OSError:
                pass
        check()
        os.replace(staging, target)
        if hasattr(os, "O_DIRECTORY"):
            try:
                dir_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
    finally:
        try:
            os.unlink(staging)
        except FileNotFoundError:
            pass


def main(argv=None, *, open_browser=True):
    parser = argparse.ArgumentParser(description="Meta device-code login for muse-code")
    parser.add_argument("--cache", default=None, help="credential cache path")
    args = parser.parse_args(argv)
    if __package__:
        from . import _login_cache_target

        try:
            cache, confined_home = _login_cache_target(args.cache)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        from cache_path import resolve_cache_path

        home = os.getenv("HERMES_HOME", "").strip() or os.path.join(os.path.expanduser("~"), ".hermes")
        confined_home = None
        cache = resolve_cache_path(home, args.cache or os.getenv("MUSE_CODE_SUB_CREDENTIALS", "").strip())
    if not cache:
        parser.error("credential cache must belong to the active Hermes profile")
    cancel = threading.Event()
    try:
        device = device_authorize(cancel)
        url = device.get("verification_uri_complete") or device["verification_uri"]
        print(f"Open {url}")
        print(f"Enter code: {device['user_code']}")
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        access = poll_token(device["device_code"], device["interval"], device["expires_in"], cancel)
        credentials = mint_key(access, cancel=cancel)
        write_cache(credentials, cache, confined_home=confined_home)
    except KeyboardInterrupt:
        cancel.set()
        print("Login cancelled.", file=sys.stderr)
        return 130
    except LoginError as exc:
        print(f"Login failed: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError):
        print("Login failed: secure credential cache update failed.", file=sys.stderr)
        return 1
    print("Signed in. Model access depends on Meta's subscription policy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
