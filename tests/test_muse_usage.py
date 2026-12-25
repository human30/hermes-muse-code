"""Hermetic tests of the subscription quota reader: parser, store, adapter capture, CLI and profile hook."""

import http.client
import http.server
import json
import os
import stat
import sys
import threading
import time
import types
from dataclasses import dataclass
from datetime import timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import muse_adapter  # noqa: E402
import muse_usage  # noqa: E402

sys.path.insert(0, str(REPO / "tests"))
from test_muse_code_provider import _load_plugin  # noqa: E402

KEY, OTHER = "synthetic-key-one", "synthetic-key-two"


def event(used=12, weekly=40, *, now=None, **window):
    now = time.time() if now is None else now
    return {"type": "response.subscription_usage", "subscription": {
        "tier": "opaque-tier-id",
        "window": {"used_percent": used, "resets_at": now + 7200, "window_duration_mins": 300, **window},
        "weekly": {"used_percent": weekly, "resets_at": now + 4 * 86400}}}


def cli_payload(used=30, weekly=50, *, as_of=None, reset=None):
    now = time.time()
    return {"schemaVersion": 1, "reason": None, "allowance": {
        "tier": "opaque-tier-id", "asOfMs": (as_of or now) * 1000,
        "window": {"usedPercent": used, "resetsAtMs": (reset or now + 3600) * 1000, "windowDurationMins": 300},
        "weekly": {"usedPercent": weekly, "resetsAtMs": (now + 86400) * 1000}}}


# -- parser --------------------------------------------------------------------


def test_event_gives_both_windows():
    now = 1_800_000_000.0
    reading = muse_usage.parse_event(event(now=now), now=now)
    assert reading == muse_usage.Reading(now, (
        muse_usage.Window("5-hour", 12.0, now + 7200), muse_usage.Window("Weekly", 40.0, now + 4 * 86400)))


@pytest.mark.parametrize("broken", [None, [], "x", {}, {"type": "response.completed"},
                                    {"type": "response.subscription_usage"},
                                    {"type": "response.subscription_usage", "subscription": []},
                                    {"type": "response.subscription_usage", "subscription": {"window": 3}}])
def test_unusable_event_is_no_reading(broken):
    assert muse_usage.parse_event(broken) is None


@pytest.mark.parametrize("used", [None, "12", True, -1, float("nan"), float("inf"), 10**400])
def test_malformed_percent_drops_only_that_window(used):
    reading = muse_usage.parse_event(event(used))
    assert [w.label for w in reading.windows] == ["Weekly"]


def test_percent_over_100_is_capped_and_misread_reset_is_dropped():
    # Milliseconds where seconds belong would show a reset thousands of years away.
    reading = muse_usage.parse_event(event(130, resets_at=time.time() * 1000))
    assert reading.windows[0].used_percent == 100.0
    assert reading.windows[0].resets_at is None


@pytest.mark.parametrize("minutes,label", [(300, "5-hour"), (90, "90-minute"), (1440, "1-day"), (None, "Session"),
                                           ("300", "Session"), (0, "Session"), (1.5, "Session")])
def test_window_label_follows_its_length(minutes, label):
    assert muse_usage.parse_event(event(window_duration_mins=minutes)).windows[0].label == label


def test_cli_payload_uses_its_own_time_but_never_a_future_one():
    now = time.time()
    assert muse_usage.parse_cli(cli_payload(as_of=now - 600), now=now).observed_at == pytest.approx(now - 600, abs=0.01)
    assert muse_usage.parse_cli(cli_payload(as_of=now + 600), now=now).observed_at == now


@pytest.mark.parametrize("payload", [None, {}, {"schemaVersion": 2, "allowance": cli_payload()["allowance"]},
                                     {"schemaVersion": 1, "allowance": None, "reason": "no_usage"}])
def test_cli_without_allowance_is_no_reading(payload):
    assert muse_usage.parse_cli(payload) is None


# -- store ---------------------------------------------------------------------


def test_store_is_private_and_holds_only_figures(tmp_path):
    path = tmp_path / "cache" / "usage.json"
    muse_usage.observe(path, f"Bearer {KEY}", json.dumps(event()))
    assert muse_usage.load(path, KEY).windows[0].used_percent == 12.0
    text = path.read_text()
    assert KEY not in text and "opaque-tier-id" not in text
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not [p for p in path.parent.iterdir() if p != path]


def test_each_key_sees_only_its_own_reading(tmp_path):
    path = tmp_path / "usage.json"
    muse_usage.observe(path, f"Bearer {KEY}", json.dumps(event(12)))
    muse_usage.observe(path, f"bearer {OTHER}", json.dumps(event(71)))
    assert muse_usage.load(path, KEY).windows[0].used_percent == 12.0
    assert muse_usage.load(path, OTHER).windows[0].used_percent == 71.0
    assert muse_usage.load(path, "a-third-key") is None
    assert muse_usage.load(path, "") is None


def test_no_credential_or_other_scheme_is_not_stored(tmp_path):
    path = tmp_path / "usage.json"
    for header in ("", "Bearer ", "Basic abc"):
        muse_usage.observe(path, header, json.dumps(event()))
    assert not path.exists()


def test_older_reading_never_replaces_a_newer_one(tmp_path):
    path, now = tmp_path / "usage.json", time.time()
    muse_usage.save(path, KEY, muse_usage.parse_event(event(50), now=now))
    muse_usage.save(path, KEY, muse_usage.parse_event(event(10), now=now - 60))
    assert muse_usage.load(path, KEY).windows[0].used_percent == 50.0


def test_same_figures_are_not_rewritten_at_once(tmp_path):
    path, now = tmp_path / "usage.json", time.time()
    fixed = event(now=now)
    muse_usage.save(path, KEY, muse_usage.parse_event(fixed, now=now - 20))
    before = path.stat().st_mtime_ns
    muse_usage.save(path, KEY, muse_usage.parse_event(fixed, now=now))
    assert path.stat().st_mtime_ns == before
    muse_usage.save(path, KEY, muse_usage.parse_event(fixed, now=now + 20))
    assert muse_usage.load(path, KEY, now=now + 20).observed_at == pytest.approx(now + 20, abs=0.01)


def test_store_stays_small(tmp_path):
    path, now = tmp_path / "usage.json", time.time()
    muse_usage.save(path, "expired", muse_usage.parse_event(event(), now=now - 9 * 86400))
    for i in range(40):
        muse_usage.save(path, f"key-{i}", muse_usage.parse_event(event(i), now=now + i / 100))
    assert len(json.loads(path.read_text())["readings"]) == 32
    assert muse_usage.load(path, "expired") is None
    assert muse_usage.load(path, "key-39", now=now + 1).windows[0].used_percent == 39.0


@pytest.mark.parametrize("text", ["", "{", "[]", '{"version":9,"readings":{}}', '{"version":1,"readings":[]}',
                                  '{"version":1,"readings":{"x":{"observed_at":"now","windows":[]}}}', "x" * 70000])
def test_damaged_store_reads_as_empty_and_is_replaced(tmp_path, text):
    path = tmp_path / "usage.json"
    path.write_text(text)
    assert muse_usage.load(path, KEY) is None
    muse_usage.observe(path, f"Bearer {KEY}", json.dumps(event()))
    assert muse_usage.load(path, KEY) is not None


def test_reading_from_the_future_is_not_trusted(tmp_path):
    path, now = tmp_path / "usage.json", time.time()
    muse_usage.save(path, KEY, muse_usage.parse_event(event(), now=now + 3600))
    assert muse_usage.load(path, KEY) is None
    muse_usage.save(path, KEY, muse_usage.parse_event(event(22), now=now))
    assert muse_usage.load(path, KEY).windows[0].used_percent == 22.0


# -- adapter capture -----------------------------------------------------------


@pytest.fixture
def upstream():
    """A fake Meta that streams the frames in ``frames`` and counts requests."""
    state = types.SimpleNamespace(frames=[], posts=0)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            state.posts += 1
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for frame in state.frames:
                self.wfile.write(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n".encode())

    muse_adapter.stop_adapter()
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        state.url = f"http://127.0.0.1:{server.server_port}"
        yield state
        muse_adapter.stop_adapter()
        server.shutdown()


def ask(adapter, key=KEY):
    connection = http.client.HTTPConnection("127.0.0.1", adapter.port, timeout=5)
    connection.request("POST", "/v1/responses", json.dumps({"model": "muse-ember-1.1", "input": "x", "stream": True}),
                       {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    response = connection.getresponse()
    body = response.read().decode()
    connection.close()
    return response.status, body


def test_adapter_reports_quota_and_relays_the_answer_unchanged(upstream, tmp_path):
    path = tmp_path / "usage.json"
    upstream.frames = [event(33, 44), {"type": "response.completed", "response": {"id": "r"}}]
    running = muse_adapter.start_adapter(
        upstream=upstream.url, ports=(0,), usage_sink=lambda auth, data: muse_usage.observe(path, auth, data))
    status, with_sink = ask(running)
    running.close()
    assert status == 200
    assert [w.used_percent for w in muse_usage.load(path, KEY).windows] == [33.0, 44.0]
    plain = muse_adapter.start_adapter(upstream=upstream.url, ports=(0,))
    assert ask(plain)[1] == with_sink
    # One upstream request per question: the reading is never asked for separately.
    assert upstream.posts == 2


def test_failing_sink_never_breaks_the_answer_or_leaks(upstream):
    lines = []

    def sink(_auth, _data):
        raise RuntimeError(f"boom {KEY}")

    upstream.frames = [event(), {"type": "response.completed", "response": {"id": "r"}}]
    running = muse_adapter.start_adapter(upstream=upstream.url, ports=(0,), log=lines.append, usage_sink=sink)
    status, body = ask(running)
    assert status == 200 and "response.completed" in body and "upstream_stream_truncated" not in body
    assert any("RuntimeError" in line for line in lines)
    assert not any(KEY in line for line in lines)


def test_text_that_only_mentions_the_event_is_not_a_reading(upstream, tmp_path):
    path = tmp_path / "usage.json"
    upstream.frames = [{"type": "response.output_text.delta", "delta": json.dumps(event(99))},
                       {"type": "response.completed", "response": {"id": "r"}}]
    running = muse_adapter.start_adapter(
        upstream=upstream.url, ports=(0,), usage_sink=lambda auth, data: muse_usage.observe(path, auth, data))
    assert ask(running)[0] == 200
    assert not path.exists()


# -- official CLI --------------------------------------------------------------

posix_only = pytest.mark.skipif(os.name == "nt", reason="the fake CLI is a POSIX script")
HELP = "Usage: muse [prompt]\n\nCommands:\n  login     Sign in\n  usage     Show your usage\n\nOptions:\n  --json\n"
OLD_HELP = "Usage: muse [prompt]\n\nAsk about usage of a tool.\n\nCommands:\n  login     Sign in\n\nOptions:\n  usage\n"


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """A fake ``muse`` that logs each call. ``install(help, output, code)`` writes it."""
    home = tmp_path / "home"
    binary = home / ".local" / "bin" / "muse"
    calls = tmp_path / "calls"
    binary.parent.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("SYNTHETIC_SECRET", "do-not-pass")
    for name in ("XDG_CONFIG_HOME", "MUSE_AUTH_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(muse_usage, "_cli_last_try", {})
    monkeypatch.setattr(muse_usage, "_cli_supports", {})

    def install(help_text=HELP, output="", code=0, wait=0):
        (tmp_path / "help").write_text(help_text)
        (tmp_path / "out").write_text(output)
        binary.write_text(f"""#!/bin/sh
echo "$* secret=$SYNTHETIC_SECRET update=$MUSE_NO_AUTO_UPDATE" >> '{calls}'
if [ "$1" = --help ]; then cat '{tmp_path / "help"}'; exit 0; fi
sleep {wait}
echo 'token {KEY}' >&2
cat '{tmp_path / "out"}'; exit {code}
""")
        binary.chmod(0o755)

    def login(email="a@example.com", user="42"):
        path = home / ".config" / "muse" / "auth.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"providers": {"meta": {"user_email": email, "user_id": user}}}))

    return types.SimpleNamespace(
        install=install, login=login, calls=lambda: calls.read_text().splitlines() if calls.exists() else [])


ACCOUNT = ("a@example.com", "42")


@posix_only
@pytest.mark.parametrize("help_text", [HELP, "Commands:\r\n  muse login  Sign in\r\n  muse usage\r\n"])
def test_cli_of_the_same_account_is_asked_once(cli, tmp_path, help_text):
    cli.install(help_text=help_text, output=json.dumps(cli_payload()))
    cli.login()
    path = tmp_path / "usage.json"
    first = muse_usage.read(path, KEY, ACCOUNT)
    assert [w.used_percent for w in first.windows] == [30.0, 50.0]
    assert muse_usage.read(path, KEY, ACCOUNT).windows == first.windows
    assert [line.split(" secret=")[0] for line in cli.calls()] == ["--help", "usage --json"]
    assert all(line.endswith("secret= update=1") for line in cli.calls())


@posix_only
@pytest.mark.parametrize("help_text", [
    OLD_HELP,
    "Commands:\n  usage-report  Show reports\n",
    "Commands:\n  muse usage-stats  Show stats\n",
    "Commands:\n  login  Show account and\n         usage information\n",
])
def test_old_cli_is_never_given_the_word_as_a_prompt(cli, help_text):
    cli.install(help_text=help_text, output=json.dumps(cli_payload()))
    cli.login()
    assert muse_usage.read(None, KEY, ACCOUNT) is None
    assert [line.split()[0] for line in cli.calls()] == ["--help"]


@posix_only
@pytest.mark.parametrize("login", [("b@example.com", "43"), ("a@example.com", "43"), ("", "")])
def test_cli_of_another_account_is_not_even_started(cli, login):
    cli.install(output=json.dumps(cli_payload()))
    cli.login(*login)
    assert muse_usage.read(None, KEY, ACCOUNT) is None
    assert cli.calls() == []


@posix_only
def test_token_without_a_known_account_never_uses_the_cli(cli):
    cli.install(output=json.dumps(cli_payload()))
    cli.login()
    assert muse_usage.read(None, KEY) is None
    assert cli.calls() == []


@posix_only
@pytest.mark.parametrize("setup", [{"output": "not json"}, {"output": json.dumps(cli_payload()), "code": 1},
                                   {"output": "x" * 70000}, {"output": json.dumps(cli_payload()), "wait": 5}])
def test_cli_failure_is_no_reading_and_is_not_retried_at_once(cli, monkeypatch, setup):
    monkeypatch.setattr(muse_usage, "CLI_TIMEOUT_S", 1.5)
    cli.install(**setup)
    cli.login()
    assert muse_usage.read(None, KEY, ACCOUNT) is None
    count = len(cli.calls())
    assert muse_usage.read(None, KEY, ACCOUNT) is None
    assert len(cli.calls()) == count


@posix_only
def test_fresh_answer_makes_the_cli_unnecessary_and_a_newer_one_wins(cli, tmp_path):
    cli.install(output=json.dumps(cli_payload(as_of=time.time() - 3600)))
    cli.login()
    path = tmp_path / "usage.json"
    muse_usage.save(path, KEY, muse_usage.parse_event(event(12)))
    assert muse_usage.read(path, KEY, ACCOUNT).windows[0].used_percent == 12.0
    assert cli.calls() == []
    path.unlink()
    muse_usage.save(path, KEY, muse_usage.parse_event(event(13), now=time.time() - 600))
    assert muse_usage.read(path, KEY, ACCOUNT).windows[0].used_percent == 13.0
    assert len(cli.calls()) == 2


# -- profile hook --------------------------------------------------------------


@dataclass(frozen=True)
class _Window:
    label: str
    used_percent: float = None
    reset_at: object = None


@dataclass(frozen=True)
class _Snapshot:
    provider: str
    source: str
    fetched_at: object
    title: str = ""
    windows: tuple = ()
    details: tuple = ()
    unavailable_reason: str = None
    identity: str = None


@pytest.fixture
def profile(tmp_path, monkeypatch):
    usage = types.ModuleType("agent.account_usage")
    usage.AccountUsageSnapshot, usage.AccountUsageWindow = _Snapshot, _Window
    agent = types.ModuleType("agent")
    agent.account_usage = usage
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.account_usage", usage)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "hermes").mkdir()
    module, registered = _load_plugin()
    asked = []
    # The plugin imports its own copy of the module.
    monkeypatch.setattr(module.muse_usage, "read_cli", lambda account, now=None: asked.append(account))
    store = tmp_path / "hermes" / "cache" / muse_usage.STORE_FILENAME

    def login(key=KEY):
        cache = tmp_path / "hermes" / "muse-code-sub.json"
        cache.write_text(json.dumps({"apiKey": key, "accountId": "42", "email": "a@example.com"}))
        cache.chmod(0o600)

    return types.SimpleNamespace(module=module, hook=registered["muse-code"], store=store, login=login, asked=asked)


def test_recent_reading_is_a_gauge(profile):
    profile.login()
    now = time.time()
    muse_usage.save(profile.store, KEY, muse_usage.parse_event(event(12, 40), now=now - 300))
    snapshot = profile.hook.fetch_account_usage()
    assert [(w.label, w.used_percent) for w in snapshot.windows] == [("5-hour", 12.0), ("Weekly", 40.0)]
    assert snapshot.windows[0].reset_at.tzinfo is timezone.utc
    assert snapshot.fetched_at.timestamp() == pytest.approx(now - 300, abs=1)
    assert snapshot.identity is None and snapshot.unavailable_reason is None
    assert KEY not in repr(snapshot) and "example.com" not in repr(snapshot)


def test_old_reading_is_a_dated_line_never_a_gauge(profile):
    profile.login()
    muse_usage.save(profile.store, KEY, muse_usage.parse_event(event(12, 40), now=time.time() - 3600))
    snapshot = profile.hook.fetch_account_usage()
    assert snapshot.windows == ()
    assert "Last measured" in snapshot.details[0] and "5-hour 12% used, Weekly 40% used" in snapshot.details[0]


def test_window_that_rolled_over_is_dropped(profile):
    profile.login()
    now = time.time()
    muse_usage.save(profile.store, KEY, muse_usage.parse_event(event(100, 40, resets_at=now - 1), now=now - 60))
    assert [w.label for w in profile.hook.fetch_account_usage().windows] == ["Weekly"]


def test_no_reading_says_so_and_no_login_says_nothing(profile):
    assert profile.hook.fetch_account_usage() is None
    profile.login()
    snapshot = profile.hook.fetch_account_usage()
    assert snapshot.windows == () and "no current reading" in snapshot.unavailable_reason


def test_another_login_is_never_shown_the_old_quota(profile):
    profile.login()
    muse_usage.save(profile.store, KEY, muse_usage.parse_event(event()))
    profile.login(OTHER)
    assert profile.hook.fetch_account_usage().windows == ()
    # A session that still runs on the first key asks for that key.
    assert profile.hook.fetch_account_usage(api_key=KEY).windows


def test_cli_gets_the_account_of_the_login_but_not_for_a_token(profile, monkeypatch):
    profile.login()
    profile.hook.fetch_account_usage()
    monkeypatch.setenv("MUSE_CODE_SUB_TOKEN", "synthetic-env-token")
    profile.hook.fetch_account_usage()
    assert profile.asked == [ACCOUNT, ("", "")]


def test_login_is_listed_by_a_reference_without_the_key(profile):
    seed = profile.hook.seed_pool_credentials
    assert seed(suppressed_sources=frozenset(), explicitly_configured=False) == []
    profile.login()
    (row,) = seed(suppressed_sources=frozenset(), explicitly_configured=False)
    assert row["source"] == "device_code" and KEY not in json.dumps(row) and "example.com" not in json.dumps(row)
    assert profile.hook.prepare_pool_entry(None, row["access_token"]) == ""
    with pytest.raises(RuntimeError, match="profile-owned credential"):
        profile.hook.runtime_base_url(api_key=row["access_token"], default="", env_url="")
    profile.login(OTHER)
    assert seed(suppressed_sources=frozenset(), explicitly_configured=False)[0]["access_token"] != row["access_token"]
    assert seed(suppressed_sources=frozenset({"device_code"}), explicitly_configured=True) == []


def test_token_in_the_environment_needs_no_reference(profile, monkeypatch):
    profile.login()
    monkeypatch.setenv("MUSE_CODE_SUB_TOKEN", "synthetic-env-token")
    assert profile.hook.seed_pool_credentials(suppressed_sources=frozenset(), explicitly_configured=True) == []


def test_removed_row_says_that_the_login_stays(profile):
    sources, hints = profile.hook.remove_credential_source("device_code")
    assert sources == ("device_code",) and "still there" in hints[0]
    assert profile.hook.remove_credential_source("env:MUSE_CODE_SUB_TOKEN") is None


def test_new_login_lists_the_row_again(profile, monkeypatch):
    calls = []
    auth = types.ModuleType("hermes_cli.auth")
    auth.unsuppress_credential_source = lambda *args: calls.append(args)
    monkeypatch.setitem(sys.modules, "hermes_cli.auth", auth)
    monkeypatch.setattr(profile.module, "_run_browser_login", lambda **_kwargs: 0)
    assert profile.module._auth_handler("add", types.SimpleNamespace()) is True
    assert calls == [("muse-code", "device_code")]


def test_quota_is_read_on_demand_only(profile):
    assert profile.hook.account_usage_policy() == {"fetch_mode": "on_demand"}
