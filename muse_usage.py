"""Muse Code subscription quota: what Meta last said about the 5-hour and weekly windows.

Reading the quota never starts a model turn. There are two sources:

* Meta ends every streamed ``/v1/responses`` answer with a
  ``response.subscription_usage`` event. The loopback adapter already relays it;
  :func:`observe` keeps its numbers. No request is added.
* ``muse usage --json``, the documented read-only command of the official Muse
  Code CLI, when that CLI is installed and signed in to the same account.

The store holds percentages, reset times and the time of the reading, filed under
a SHA-256 fingerprint of the key that made the request. It never holds a key, an
account id, an email address or the plan id. Errors carry no output of the CLI.

Standard library only. Every function here is best effort: a quota that cannot be
read must never break a model request or the model picker.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

USAGE_EVENT = "response.subscription_usage"
STORE_FILENAME = "muse-code-usage.json"
# Asking again within this long gives the reading that is already here.
FRESH_S = 120.0
# An older reading is history, not the current quota (Hermes' own bound for a live gauge).
LIVE_S = 15 * 60.0
CLI_TIMEOUT_S = 6.0

_STORE_VERSION = 1
_MAX_STORE_BYTES = 64 * 1024
_MAX_CLI_BYTES = 64 * 1024
_MAX_READINGS = 32
# Longer than the longest window, so nothing in a dropped reading can still be true.
_KEEP_S = 8 * 86400.0
# The same numbers are not written again within this long.
_REWRITE_S = 30.0
_WINDOWS = (("window", "Session"), ("weekly", "Weekly"))
_CLI_ENV = frozenset({
    "APPDATA", "HOME", "HOMEDRIVE", "HOMEPATH", "HTTPS_PROXY", "HTTP_PROXY", "LANG", "LC_ALL",
    "LOCALAPPDATA", "LOGNAME", "MUSE_AUTH_PATH", "NO_PROXY", "PATH", "PROGRAMDATA", "SSL_CERT_DIR",
    "SSL_CERT_FILE", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "USER", "USERNAME", "USERPROFILE",
    "WINDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
    "https_proxy", "http_proxy", "no_proxy",
})

_store_lock = threading.Lock()
_cli_lock = threading.Lock()
_cli_last_try: dict[tuple[str, str], float] = {}
_cli_supports: dict[tuple[str, int, int], bool] = {}


@dataclass(frozen=True)
class Window:
    label: str
    used_percent: float
    resets_at: float | None


@dataclass(frozen=True)
class Reading:
    observed_at: float
    windows: tuple[Window, ...]

    def current(self, now: float) -> tuple[Window, ...]:
        """The windows that have not rolled over since the reading."""
        return tuple(w for w in self.windows if w.resets_at is None or w.resets_at > now)


def fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:32] if key else ""


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _duration_label(minutes: Any, fallback: str) -> str:
    value = _number(minutes)
    if value is None or not 1 <= value <= 366 * 1440 or value != int(value):
        return fallback
    for size, unit in ((1440, "day"), (60, "hour")):
        if value % size == 0:
            return f"{int(value // size)}-{unit}"
    return f"{int(value)}-minute"


def _parse(allowance: Any, now: float, *, percent: str, resets: str, minutes: str,
           scale: float) -> tuple[Window, ...]:
    """The usable windows of one allowance. A malformed window is left out, never guessed."""
    if not isinstance(allowance, Mapping):
        return ()
    found = []
    for name, label in _WINDOWS:
        raw = allowance.get(name)
        if not isinstance(raw, Mapping):
            continue
        used = _number(raw.get(percent))
        if used is None or used < 0:
            continue
        reset = _number(raw.get(resets))
        reset = reset / scale if reset is not None else None
        # A reset that is long past or absurdly far away says the unit was misread.
        if reset is not None and not now - _KEEP_S < reset < now + 40 * 86400:
            reset = None
        if name == "window":
            label = _duration_label(raw.get(minutes), label)
        found.append(Window(label, min(used, 100.0), reset))
    return tuple(found)


def parse_event(event: Any, *, now: float | None = None) -> Reading | None:
    """A reading from one ``response.subscription_usage`` event, or None."""
    now = time.time() if now is None else now
    if not isinstance(event, Mapping) or event.get("type") != USAGE_EVENT:
        return None
    windows = _parse(event.get("subscription"), now, percent="used_percent", resets="resets_at",
                     minutes="window_duration_mins", scale=1.0)
    return Reading(now, windows) if windows else None


def parse_cli(payload: Any, *, now: float | None = None) -> Reading | None:
    """A reading from ``muse usage --json``, or None when it reports no allowance."""
    now = time.time() if now is None else now
    if not isinstance(payload, Mapping) or payload.get("schemaVersion") != 1:
        return None
    allowance = payload.get("allowance")
    windows = _parse(allowance, now, percent="usedPercent", resets="resetsAtMs",
                     minutes="windowDurationMins", scale=1000.0)
    if not windows:
        return None
    observed = _number(allowance.get("asOfMs"))
    observed = observed / 1000.0 if observed is not None else now
    # Never newer than now; a time that cannot be right makes the reading history, not news.
    return Reading(min(observed, now) if observed > 0 else 0.0, windows)


# --- Store ------------------------------------------------------------------


def _read_store(path: Path) -> dict[str, Reading]:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return {}
    try:
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return {}
            raw = fh.read(_MAX_STORE_BYTES + 1)
        blob = json.loads(raw) if len(raw) <= _MAX_STORE_BYTES else None
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(blob, dict) or blob.get("version") != _STORE_VERSION:
        return {}
    rows = blob.get("readings")
    readings = {}
    for name, row in (rows.items() if isinstance(rows, dict) else ()):
        observed = _number(row.get("observed_at")) if isinstance(row, dict) else None
        listed = row.get("windows") if isinstance(row, dict) else None
        if observed is None or not isinstance(listed, list):
            continue
        windows = []
        for item in listed:
            used = _number(item.get("used_percent")) if isinstance(item, dict) else None
            label = item.get("label") if isinstance(item, dict) else None
            if used is None or not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,20}", label):
                continue
            windows.append(Window(label, min(max(used, 0.0), 100.0), _number(item.get("resets_at"))))
        if windows:
            readings[name] = Reading(observed, tuple(windows))
    return readings


def _write_store(path: Path, readings: Mapping[str, Reading]) -> None:
    blob = {"version": _STORE_VERSION, "readings": {
        name: {"observed_at": round(reading.observed_at, 3),
               "windows": [{"label": w.label, "used_percent": w.used_percent, "resets_at": w.resets_at}
                           for w in reading.windows]}
        for name, reading in readings.items()}}
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # mkstemp creates the file with mode 0600.
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(blob, fh, separators=(",", ":"))
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def load(path: Path, key: str, *, now: float | None = None) -> Reading | None:
    """The last reading made with *key*. A time in the future is not trusted."""
    now = time.time() if now is None else now
    reading = _read_store(path).get(fingerprint(key)) if key else None
    return reading if reading is not None and reading.observed_at <= now + 5 else None


def save(path: Path, key: str, reading: Reading) -> None:
    """Keep the newest reading of each key."""
    name = fingerprint(key)
    if not name:
        return
    with _store_lock:
        readings = _read_store(path)
        previous = readings.get(name)
        if previous is not None and previous.observed_at <= time.time() + 5:
            if previous.observed_at > reading.observed_at:
                return
            if previous.windows == reading.windows and reading.observed_at - previous.observed_at < _REWRITE_S:
                return
        readings[name] = reading
        horizon = reading.observed_at - _KEEP_S
        kept = sorted(((n, r) for n, r in readings.items() if r.observed_at >= horizon),
                      key=lambda item: item[1].observed_at, reverse=True)[:_MAX_READINGS]
        _write_store(path, dict(kept))


def observe(path: Path, authorization: str, data: str) -> None:
    """Adapter callback: keep the quota Meta attached to an answer, under the key that asked."""
    scheme, _, key = authorization.strip().partition(" ")
    if scheme.lower() != "bearer" or not key.strip():
        return
    reading = parse_event(json.loads(data))
    if reading is not None:
        save(path, key.strip(), reading)


# --- Official CLI -------------------------------------------------------------


def _cli_path() -> str | None:
    """Meta's install locations first, then PATH."""
    if sys.platform == "win32":
        known = [Path(base) / "Programs" / "muse" / "muse.exe"
                 for base in (os.environ.get("LOCALAPPDATA"),) if base]
    else:
        known = [Path.home() / ".local/bin/muse", Path("/opt/homebrew/bin/muse"), Path("/usr/local/bin/muse")]
    for candidate in known:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which("muse")


def _cli_login() -> tuple[str, str]:
    """``(email, user id)`` the CLI is signed in with. Its tokens are neither read nor kept."""
    explicit = os.environ.get("MUSE_AUTH_PATH", "").strip()
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    path = Path(explicit) if explicit else (Path(base) if base else Path.home() / ".config") / "muse" / "auth.json"
    try:
        with open(path, "rb") as fh:
            raw = fh.read(_MAX_STORE_BYTES + 1)
        blob = json.loads(raw) if len(raw) <= _MAX_STORE_BYTES else None
        meta = blob["providers"]["meta"]
        email, user = meta.get("user_email"), meta.get("user_id")
    except (OSError, ValueError, RecursionError, KeyError, TypeError, AttributeError):
        return "", ""
    return (email.strip().lower() if isinstance(email, str) else "",
            user.strip() if isinstance(user, str) else "")


def _same_account(account: tuple[str, str], cli: tuple[str, str]) -> bool:
    """Every identifier both sides know must agree, and at least one must be known to both."""
    known = [(mine, theirs) for mine, theirs in zip(account, cli) if mine and theirs]
    return bool(known) and all(mine == theirs for mine, theirs in known)


def _run_cli(binary: str, *args: str, timeout: float) -> str | None:
    env = {name: value for name, value in os.environ.items() if name in _CLI_ENV}
    env.update({"MUSE_NO_AUTO_UPDATE": "1", "MUSE_LOGIN": "0", "NO_COLOR": "1"})
    with tempfile.TemporaryDirectory(prefix="muse-usage-") as empty, tempfile.TemporaryFile() as output:
        try:
            done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
                [binary, *args], stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.DEVNULL,
                cwd=empty, env=env, timeout=timeout, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            return None
        if done.returncode != 0:
            return None
        output.seek(0)
        raw = output.read(_MAX_CLI_BYTES + 1)
    return raw.decode("utf-8", "replace") if len(raw) <= _MAX_CLI_BYTES else None


def _cli_has_usage(binary: str, timeout: float) -> bool:
    """An older CLI takes an unknown word as a prompt and would start a paid turn: read its help first."""
    try:
        info = os.stat(binary)
    except OSError:
        return False
    build = (os.path.realpath(binary), info.st_mtime_ns, info.st_size)
    if build not in _cli_supports:
        text = _run_cli(binary, "--help", timeout=timeout)
        if text is None:
            return False
        # Only accept a complete command name in the command column, not a
        # similarly named command or an indented continuation of its description.
        text = text.expandtabs().replace("\r\n", "\n")
        section = re.search(r"^Commands: *\n((?: +\S.*(?:\n|\Z)| *\n)*)", text, re.MULTILINE)
        commands = textwrap.dedent(section[1]) if section else ""
        _cli_supports[build] = bool(re.search(r"^(?:muse +)?usage(?: |$)", commands, re.MULTILINE))
    return _cli_supports[build]


def read_cli(account: tuple[str, str], *, now: float | None = None) -> Reading | None:
    """Ask the official CLI, at most once per ``FRESH_S``, and only when it is this account's login."""
    if not any(account) or not _same_account(account, _cli_login()):
        return None
    with _cli_lock:
        started = time.monotonic()
        if started - _cli_last_try.get(account, float("-inf")) < FRESH_S:
            return None
        _cli_last_try[account] = started
        binary = _cli_path()
        if binary is None or not _cli_has_usage(binary, CLI_TIMEOUT_S):
            return None
        left = CLI_TIMEOUT_S - (time.monotonic() - started)
        text = _run_cli(binary, "usage", "--json", timeout=left) if left > 0.5 else None
    try:
        reading = parse_cli(json.loads(text), now=now) if text else None
    except (ValueError, RecursionError):
        return None
    # The CLI may have been signed in to another account while it ran.
    return reading if reading is not None and _same_account(account, _cli_login()) else None


def read(path: Path | None, key: str, account: tuple[str, str] = ("", "")) -> Reading | None:
    """The newest reading for *key*: the stored one while fresh, else the CLI's, else the stored one."""
    if not key:
        return None
    now = time.time()
    stored = load(path, key, now=now) if path is not None else None
    if stored is not None and now - stored.observed_at <= FRESH_S:
        return stored
    asked = read_cli(account)
    if path is not None:
        try:
            if asked is not None:
                save(path, key, asked)
        except OSError:
            pass  # An unwritable cache only means the next read asks again.
        # An answer that streamed meanwhile may be newer.
        stored = load(path, key) or stored
    return max((r for r in (stored, asked) if r is not None), key=lambda r: r.observed_at, default=None)
