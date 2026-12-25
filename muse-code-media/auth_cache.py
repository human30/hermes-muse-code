"""Profile-scoped Muse Code credential lookup and stdlib Meta Model API helpers.

Stdlib only. Shares the exact credential cache and isolation rules of the
``muse-code-subscription`` model-provider plugin without duplicating secrets or
writing them into the process environment.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_VAR = "MUSE_CODE_SUB_TOKEN"
CREDENTIALS_ENV_VAR = "MUSE_CODE_SUB_CREDENTIALS"
CREDENTIALS_FILENAME = "muse-code-sub.json"
DEFAULT_BASE_URL = "https://api.meta.ai/v1"
DEFAULT_WS_ORIGIN = "wss://api.meta.ai/v1"
API_VERSION = "1.0.0"
# Subscription keys default to Contributor mode, where Meta may train on what is sent.
# "0" opts a request out; the chat adapter sends the same value for standard models.
CONSENT_HEADER = "X-Tbh-Contributor-Mode"
CONSENT_OPT_OUT = "0"
USER_AGENT = "hermes-muse-code"
_MAX_CACHE_BYTES = 64 * 1024
_MAX_JSON_RESPONSE_BYTES = 32 * 1024 * 1024
_MAX_IMAGE_INPUT_BYTES = 20 * 1024 * 1024
_MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024

_TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
_MAX_RETRY_WAIT_SECS = 30.0
_DOWNLOAD_ATTEMPTS = 4
_RETRY_BACKOFF_SECS = 2.0
_JOB_DONE = frozenset({"completed", "succeeded"})
_JOB_TERMINAL = _JOB_DONE | {"failed", "error", "cancelled", "canceled"}


class MetaApiError(RuntimeError):
    """Structured error returned by the Meta Model API without secret leakage."""

    def __init__(
        self,
        message: str,
        *,
        status: int = 0,
        code: str | None = None,
        error_type: str | None = None,
        transient: bool = False,
        retry_after: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.error_type = error_type
        self.transient = transient or status in _TRANSIENT_STATUSES
        self.retry_after = retry_after


class MediaJobError(MetaApiError):
    """An accepted video or 3D job whose result could not be fetched yet."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Prevent replaying Bearer credentials across HTTP redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_loopback(host: str | None) -> bool:
    return (host or "").strip().lower() in ("127.0.0.1", "localhost", "::1")


def default_hermes_home(environ=None, *, platform=None, user_home=None) -> Path:
    """Return the platform default Hermes home, honoring HERMES_HOME and suffix."""
    env = os.environ if environ is None else environ
    explicit = str(env.get("HERMES_HOME", "")).strip()
    if explicit:
        return Path(explicit).expanduser()
    home_dir = Path.home() if user_home is None else Path(user_home)
    suffix = str(env.get("HERMES_DATA_DIR_SUFFIX", ""))
    target_platform = sys.platform if platform is None else platform
    if target_platform == "win32":
        local_appdata = str(env.get("LOCALAPPDATA", "")).strip()
        base = Path(local_appdata) if local_appdata else home_dir / "AppData" / "Local"
        return base / ("hermes" + suffix)
    return home_dir / (".hermes" + suffix)


def resolve_cache_path(home, override=None, *, confined=False) -> str | None:
    """Resolve the credential cache path, optionally confining it inside *home*."""
    if home is None:
        return None
    home_text = str(home).strip()
    if not home_text or "\x00" in home_text:
        return None
    raw_override = "" if override is None else str(override).strip()
    if "\x00" in raw_override:
        return None
    try:
        home_path = Path(home_text).expanduser().absolute()
        requested = Path(raw_override or CREDENTIALS_FILENAME).expanduser()
        candidate = requested if requested.is_absolute() else home_path / requested
        if confined:
            resolved_home = home_path.resolve(strict=False)
            resolved_candidate = candidate.resolve(strict=False)
            if resolved_candidate == resolved_home or not resolved_candidate.is_relative_to(
                resolved_home
            ):
                return None
    except (OSError, RuntimeError, ValueError):
        return None
    return str(candidate)


def _credential_scope():
    """Return (hermes_home, env_scope, routed) for the active profile."""
    try:
        from hermes_constants import get_hermes_home, get_hermes_home_override
    except ImportError:
        return default_hermes_home(), os.environ, False
    override = get_hermes_home_override()
    home = get_hermes_home()
    try:
        from agent.secret_scope import (
            current_secret_scope,
            current_secret_scope_home,
            serves_routed_profile,
        )
    except ImportError:
        return home, {} if override else os.environ, bool(override)
    routed = bool(override) or serves_routed_profile()
    bound_home = current_secret_scope_home()
    scope = current_secret_scope()
    if bound_home and Path(bound_home).resolve() != home.resolve():
        return None, {}, True
    if routed and not (override or bound_home):
        return None, {}, True
    if routed:
        return home, scope if bound_home and scope is not None else {}, True
    return home, scope if scope is not None else os.environ, False


def _muse_code_settings(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    providers = config.get("providers")
    if not isinstance(providers, dict):
        return {}
    settings = providers.get("muse-code")
    return settings if isinstance(settings, dict) else {}


def _shared_cache_selected() -> bool:
    try:
        from hermes_cli.config import load_config
    except ImportError:
        return False
    return _muse_code_settings(load_config()).get("shared_credential_cache") == "root-device-cache"


def _read_bounded_json_fd(fd: int) -> Any:
    try:
        fh = os.fdopen(fd, encoding="utf-8")
    except Exception:
        os.close(fd)
        raise
    with fh:
        raw = fh.read(_MAX_CACHE_BYTES + 1)
    if len(raw) > _MAX_CACHE_BYTES:
        return None
    return json.loads(raw)


def _cache_key(blob: Any) -> str:
    key = blob.get("apiKey", "") if isinstance(blob, dict) else ""
    return key.strip() if isinstance(key, str) else ""


def _read_root_device_cache(home: Path) -> str:
    from hermes_constants import get_default_hermes_root

    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK") and hasattr(os, "geteuid")):
        logger.warning(
            "Muse Code shared cache is unsupported on this platform: "
            "cannot verify ownership and safe file access"
        )
        return ""
    path = get_default_hermes_root(home=home) / CREDENTIALS_FILENAME
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
        ):
            os.close(fd)
            return ""
    except Exception:
        os.close(fd)
        raise
    return _cache_key(_read_bounded_json_fd(fd))


def read_cached_key() -> str:
    """Read the profile-local credential cache without modifying os.environ."""
    home, scope, routed = _credential_scope()
    if home is None:
        return ""
    override = str(scope.get(CREDENTIALS_ENV_VAR, "")).strip()
    path = resolve_cache_path(home, override, confined=routed)
    if path is None:
        return ""
    try:
        if hasattr(os, "O_NOFOLLOW"):
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(path, flags)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    os.close(fd)
                    return ""
            except Exception:
                os.close(fd)
                raise
            blob = _read_bounded_json_fd(fd)
        else:
            pre = os.lstat(path)
            if not stat.S_ISREG(pre.st_mode) or pre.st_nlink != 1:
                return ""
            with open(path, encoding="utf-8") as fh:
                info = os.fstat(fh.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    return ""
                raw = fh.read(_MAX_CACHE_BYTES + 1)
                if len(raw) > _MAX_CACHE_BYTES:
                    return ""
                blob = json.loads(raw)
    except (OSError, ValueError, RuntimeError):
        return ""
    return _cache_key(blob)


def resolve_api_key() -> tuple[str, str]:
    """Return ``(api_key, source)`` for the active profile."""
    home, scope, _ = _credential_scope()
    if home is None:
        return "", "muse-code-sub"
    try:
        if _shared_cache_selected():
            return _read_root_device_cache(home), "muse-code-root-device-cache"
    except (OSError, ValueError, RuntimeError, ImportError):
        return "", "muse-code-root-device-cache"
    explicit = str(scope.get(ENV_VAR, "")).strip()
    if explicit and not explicit.startswith("op://"):
        return explicit, ENV_VAR
    return read_cached_key(), "muse-code-sub"


def generated_cache_dir(subdir: str) -> Path:
    """Return and create ``<active Hermes home>/cache/generated/<subdir>``."""
    home, _, _ = _credential_scope()
    base = home if home is not None else default_hermes_home()
    clean = str(subdir).strip("/\\") or "media"
    target = base / "cache" / "generated" / clean
    target.mkdir(parents=True, exist_ok=True)
    return target


def guard_local_read(path: Path) -> None:
    """Refuse files that Hermes itself refuses to read (credentials, ``.env``)."""
    try:
        from agent.file_safety import raise_if_read_blocked
    except ImportError:
        return
    raise_if_read_blocked(str(path))


def guard_local_write(path: Path) -> None:
    """Refuse destinations that Hermes protects (credentials, system files)."""
    try:
        from agent.file_safety import get_write_denied_error, is_write_denied
    except ImportError:
        return
    denied = get_write_denied_error(str(path))
    if denied or is_write_denied(str(path)):
        raise ValueError(denied or f"refusing to write a protected file: {path}")


def _sniff_image_mime(raw: bytes) -> str:
    """Return the MIME type of image bytes, or ``""`` when they are not a supported image."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return ""


def image_input_to_url(value: str, *, max_bytes: int = _MAX_IMAGE_INPUT_BYTES) -> str:
    """Normalize a ``data:image/`` URL, ``https://`` URL, or local file path to an image URL."""
    text = str(value or "").strip()
    if not text:
        raise ValueError("image input must be a non-empty path, https:// URL, or data: URL")
    lower = text.lower()
    if lower.startswith("data:image/"):
        return text
    if lower.startswith("https://"):
        parts = urllib.parse.urlsplit(text)
        if not parts.hostname:
            raise ValueError("invalid https:// image URL")
        return text
    if lower.startswith("http://"):
        raise ValueError("remote image URLs must use https://")
    path = Path(text).expanduser()
    guard_local_read(path)
    if not path.is_file():
        raise ValueError(f"image file not found: {text}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"image file exceeds {max_bytes} byte limit")
    with path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"image file exceeds {max_bytes} byte limit")
    mime = _sniff_image_mime(raw)
    if not mime:
        raise ValueError(f"not a PNG, JPEG, WebP or GIF image, so it was not sent: {text}")
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _resolve_target_url(url_or_path: str, base_url: str) -> str:
    """Validate and resolve *url_or_path* against *base_url*, pinning credentialed host."""
    base = str(base_url or DEFAULT_BASE_URL).rstrip("/")
    base_parts = urllib.parse.urlsplit(base)
    base_host = (base_parts.hostname or "").lower()
    if not base_host or (base_parts.scheme != "https" and not _is_loopback(base_host)):
        raise MetaApiError("refusing non-https Meta API base URL")

    raw = str(url_or_path or "").strip()
    if not raw:
        raise MetaApiError("empty Meta API target path")

    if raw.startswith("http://") or raw.startswith("https://"):
        # Meta's /v1/3d/{id} endpoint returns http://api.meta.ai/... download URLs.
        if raw.lower().startswith("http://api.meta.ai/"):
            raw = "https://" + raw[len("http://"):]
        parts = urllib.parse.urlsplit(raw)
        host = (parts.hostname or "").lower()
        if parts.scheme != "https" and not _is_loopback(host):
            raise MetaApiError("refusing to send credentials over non-https URL")
        if host != base_host:
            raise MetaApiError("refusing to send credentials to a different host")
        if _is_loopback(host) and parts.port != base_parts.port:
            raise MetaApiError("refusing to send credentials to a different loopback port")
        if parts.username is not None or parts.password is not None:
            raise MetaApiError("refusing URL with embedded credentials")
        return raw

    if not raw.startswith("/"):
        raw = "/" + raw
    if raw.startswith("//"):
        raise MetaApiError("invalid relative Meta API path")
    return base + raw


def _base_headers(api_key: str, *, accept: str = "application/json") -> dict[str, str]:
    if not api_key or not str(api_key).strip():
        raise MetaApiError("Muse Code subscription key is not configured", status=401)
    return {
        "Authorization": f"Bearer {api_key.strip()}",
        "Accept": accept,
        "User-Agent": USER_AGENT,
        "x-api-version": API_VERSION,
        CONSENT_HEADER: CONSENT_OPT_OUT,
    }


def _parse_retry_after(value: Any) -> float:
    try:
        return max(0.0, min(_MAX_RETRY_WAIT_SECS, float(str(value).strip())))
    except ValueError:
        return 0.0


def _parse_api_error(status: int, raw: bytes, retry_after: Any = "") -> MetaApiError:
    code = None
    error_type = None
    message = f"Meta API request failed with HTTP {status}"
    try:
        parsed = json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, RecursionError):
        parsed = None
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            raw_code = err.get("code")
            raw_type = err.get("type")
            raw_msg = err.get("message")
            code = str(raw_code) if raw_code is not None else None
            error_type = str(raw_type) if raw_type is not None else None
            if isinstance(raw_msg, str) and raw_msg.strip():
                message = raw_msg.strip()[:400]
        elif isinstance(parsed.get("message"), str) and parsed["message"].strip():
            message = parsed["message"].strip()[:400]
    return MetaApiError(
        message,
        status=status,
        code=code,
        error_type=error_type,
        retry_after=_parse_retry_after(retry_after),
    )


def _open_request(req: urllib.request.Request, timeout: float, max_bytes: int) -> tuple[bytes, str]:
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise MetaApiError(f"Meta API response exceeded {max_bytes} bytes")
            ct = str(resp.headers.get("Content-Type") or "")
            return raw, ct
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(64 * 1024)
        except OSError:
            body = b""
        finally:
            exc.close()
        raise _parse_api_error(int(exc.code), body, exc.headers.get("Retry-After")) from None
    except MetaApiError:
        raise
    except Exception as exc:
        raise MetaApiError(
            f"Meta API transport error: {type(exc).__name__}", transient=True
        ) from None


def api_json(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 60.0,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Perform a JSON request against the Meta Model API and return the decoded dict."""
    url = _resolve_target_url(path, base_url)
    headers = _base_headers(api_key, accept="application/json")
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if extra_headers:
        for key, value in extra_headers.items():
            headers[str(key)] = str(value)
    req = urllib.request.Request(url, data=body, headers=headers, method=method.upper())
    raw, _ = _open_request(req, timeout, _MAX_JSON_RESPONSE_BYTES)
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise MetaApiError("Meta API returned invalid JSON") from None
    if not isinstance(decoded, dict):
        raise MetaApiError("Meta API returned an unexpected non-object JSON payload")
    return decoded


def api_multipart(
    path: str,
    parts: list[tuple[str, str | None, str | None, bytes | str]],
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Send a multipart/form-data POST request and return the decoded JSON object."""
    url = _resolve_target_url(path, base_url)
    boundary = f"----MuseCodeMedia{os.urandom(12).hex()}"
    chunks: list[bytes] = []
    for name, filename, content_type, data in parts:
        safe_name = str(name).replace('"', "").replace("\r", "").replace("\n", "")
        disp = f'form-data; name="{safe_name}"'
        if filename is not None:
            safe_fn = str(filename).replace('"', "").replace("\r", "").replace("\n", "")
            disp += f'; filename="{safe_fn}"'
        header = f"--{boundary}\r\nContent-Disposition: {disp}\r\n"
        if content_type:
            header += f"Content-Type: {content_type}\r\n"
        header += "\r\n"
        payload_bytes = data if isinstance(data, bytes) else str(data).encode("utf-8")
        chunks.append(header.encode("utf-8"))
        chunks.append(payload_bytes)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)

    headers = _base_headers(api_key, accept="application/json")
    headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    raw, _ = _open_request(req, timeout, _MAX_JSON_RESPONSE_BYTES)
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise MetaApiError("Meta API returned invalid JSON") from None
    if not isinstance(decoded, dict):
        raise MetaApiError("Meta API returned an unexpected non-object JSON payload")
    return decoded


def api_download_bytes(
    url_or_path: str,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 180.0,
    max_bytes: int = _MAX_DOWNLOAD_BYTES,
) -> tuple[bytes, str]:
    """Download binary content from a validated Meta API path or URL."""
    url = _resolve_target_url(url_or_path, base_url)
    headers = _base_headers(api_key, accept="*/*")
    req = urllib.request.Request(url, headers=headers, method="GET")
    return _open_request(req, timeout, max_bytes)


def poll_job(
    path: str,
    job: dict[str, Any],
    *,
    api_key: str,
    base_url: str,
    interval_s: float,
    deadline_s: float,
) -> dict[str, Any]:
    """Poll ``path`` until the job ends, riding out transient errors until the deadline.

    An accepted job keeps running (and keeps costing quota) whatever one status check
    returns, so only a permanent refusal or the deadline raises :class:`MediaJobError`.
    """
    deadline = time.monotonic() + deadline_s
    trouble = ""
    wait = interval_s if job.get("status") else 0.0
    while str(job.get("status") or "").lower() not in _JOB_TERMINAL:
        if time.monotonic() >= deadline:
            detail = f" (last problem: {trouble})" if trouble else ""
            raise MediaJobError(
                f"still {job.get('status') or 'unknown'} after {int(deadline_s)}s{detail}",
                error_type="timeout",
            )
        time.sleep(wait)
        wait = interval_s
        try:
            job = api_json("GET", path, api_key=api_key, base_url=base_url, timeout=30.0)
            trouble = ""
        except MetaApiError as exc:
            if not exc.transient:
                raise MediaJobError(
                    f"status check failed: {exc.message}", status=exc.status, code=exc.code
                ) from None
            trouble = exc.message
            wait = max(interval_s, exc.retry_after)
    return job


def job_succeeded(job: dict[str, Any]) -> bool:
    return str(job.get("status") or "").lower() in _JOB_DONE


def job_failure_text(job: dict[str, Any]) -> str:
    """Describe a failed job, including Meta's advice on whether a retry may work."""
    err = job.get("error")
    if not isinstance(err, dict):
        return str(err or f"job ended with status={job.get('status')!r}")
    text = str(err.get("message") or err.get("code") or "job failed")
    if err.get("code") and err.get("message"):
        text = f"{text} ({err['code']})"
    if err.get("retryable") is True:
        text += ". Submitting it again may work"
    elif err.get("retryable") is False:
        text += ". The same request will fail again, so change it first"
    return text


def download_with_retry(
    url_or_path: str, *, api_key: str, base_url: str, backoff_s: float = _RETRY_BACKOFF_SECS
) -> bytes:
    """Download a finished job's file, retrying transient errors a few times."""
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        try:
            raw, _ = api_download_bytes(url_or_path, api_key=api_key, base_url=base_url)
            return raw
        except MetaApiError as exc:
            if not exc.status and not exc.transient:
                raise  # refused on this side, such as a foreign download host
            if not exc.transient or attempt == _DOWNLOAD_ATTEMPTS - 1:
                raise MediaJobError(
                    f"download failed: {exc.message}", status=exc.status, code=exc.code
                ) from None
            time.sleep(max(exc.retry_after, backoff_s * 2**attempt))
    raise AssertionError("unreachable")
