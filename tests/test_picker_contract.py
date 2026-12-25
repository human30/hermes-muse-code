"""Picker-row contract against an installed Hermes source checkout (offline, synthetic HOME).

Set HERMES_TEST_SOURCE to run. Each case runs in a subprocess with a temporary HOME/HERMES_HOME,
synthetic credentials only, and outbound connects denied.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not os.getenv("HERMES_TEST_SOURCE"), reason="requires installed Hermes runtime")

SCRIPT = r'''
import json, os, socket
from pathlib import Path
from unittest.mock import patch


def deny(*a, **k):
    raise OSError("offline")
socket.socket.connect = deny

home = Path(os.environ["HERMES_HOME"])
providers = json.loads(os.environ["PROBE_PROVIDERS"])
(home / "config.yaml").write_text(json.dumps(
    {"plugins": {"enabled": ["muse-code-subscription"]}, "providers": providers}))
from hermes_cli import model_switch_providers as m
from hermes_cli.auth import resolve_provider
assert resolve_provider("muse-code") == "muse-code"
with patch("agent.models_dev.fetch_models_dev", return_value={}), \
        patch.object(m, "_fetch_picker_live_models", return_value=None):
    rows = m.list_authenticated_providers(
        current_provider="other", user_providers=providers, for_picker=True,
        non_blocking_catalogs=True, probe_custom_providers=False)
print("ROWS=" + json.dumps({r["slug"]: [r.get("source"), r.get("models")] for r in rows}))
'''


def _rows(tmp_path, providers, **login):
    return _run(tmp_path, SCRIPT, providers, "ROWS=", **login)


def _run(tmp_path, script, providers, marker, *, env_token=False, cache=False):
    home = tmp_path / ".hermes"
    plugin = home / "plugins" / "muse-code-subscription"
    plugin.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[1]
    for path in (*repo.glob("*.py"), repo / "plugin.yaml"):
        shutil.copyfile(path, plugin / path.name)
    if cache:
        blob = home / "muse-code-sub.json"
        blob.write_text(json.dumps({"apiKey": "synthetic-cache"}))
        blob.chmod(0o600)
    source = os.environ["HERMES_TEST_SOURCE"]
    env = {k: os.environ[k] for k in ("PATH", "LANG", "TMPDIR") if k in os.environ}
    env.update(HOME=str(tmp_path), HERMES_HOME=str(home), PROBE_PROVIDERS=json.dumps(providers),
               PYTHONPATH=source + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if env_token:
        env["MUSE_CODE_SUB_TOKEN"] = "synthetic-token"
    done = subprocess.run([os.environ.get("HERMES_TEST_PYTHON", sys.executable), "-c", script], env=env, capture_output=True, text=True,
                          timeout=60, check=False, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    line = next(x for x in done.stdout.splitlines() if x.startswith(marker))
    return json.loads(line[len(marker):])


def test_dedicated_row_coexists_with_keyless_other_provider(tmp_path):
    rows = _rows(tmp_path, {"other": {"name": "Other", "models": ["x"]}}, env_token=True)
    assert rows["muse-code"][0] == "canonical"
    assert "muse-wonder-1.0" in rows["muse-code"][1]
    assert not any(m.startswith("muse-") for m in rows["other"][1])


def test_device_login_alone_gives_the_native_row(tmp_path):
    """The plugin seeds a reference without the key; core alone would omit the row."""
    rows = _rows(tmp_path, {"other": {"name": "Other"}}, cache=True)
    assert rows["muse-code"][0] == "canonical"
    assert "muse-wonder-1.0" in rows["muse-code"][1]
    # The key stays in the plugin's own file.
    assert [p.name for p in (tmp_path / ".hermes").rglob("*") if p.is_file() and b"synthetic-cache" in p.read_bytes()] == [
        "muse-code-sub.json"]


def test_no_login_gives_no_row(tmp_path):
    assert "muse-code" not in _rows(tmp_path, {"other": {"name": "Other"}})


def test_characterization_core_merges_keyless_user_provider_rows(tmp_path):
    # Characterises core grouping: no URL + no credential + no api_mode => one group, first slug wins.
    rows = _rows(tmp_path, {"alpha": {"name": "Alpha", "models": ["a1"]},
                            "muse-code": {"models": ["muse-spark-1.3"]}})
    assert "muse-code" not in rows
    assert rows["alpha"][1] == ["a1", "muse-spark-1.3"]


def test_native_row_replaces_the_former_config_row(tmp_path):
    """An existing ``providers.muse-code`` workaround neither merges nor adds a second row."""
    for i, settings in enumerate(({"models": ["muse-ember-1.1"]},
                                  {"api_mode": "codex_responses", "models": ["muse-ember-1.1"]})):
        rows = _rows(tmp_path / str(i), {"alpha": {"name": "Alpha", "models": ["a1"]}, "muse-code": settings}, cache=True)
        assert rows["alpha"][1] == ["a1"]
        assert rows["muse-code"][0] == "canonical"
        assert "muse-ember-1.1" in rows["muse-code"][1]


USAGE_SCRIPT = r'''
import json, os, shutil, socket, sys, time
from pathlib import Path
from unittest.mock import patch


def deny(*a, **k):
    raise OSError("offline")
socket.socket.connect = deny

root = Path(os.environ["HERMES_HOME"])
sys.path.insert(0, str(root / "plugins" / "muse-code-subscription"))
import muse_usage
now = time.time()
second = root / "profiles" / "second"
shutil.copytree(root / "plugins", second / "plugins")
(second / "muse-code-sub.json").write_text(json.dumps({"apiKey": "synthetic-second"}))
(second / "muse-code-sub.json").chmod(0o600)
for home in (root, second):
    (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["muse-code-subscription"]}}))
for key, used in (("synthetic-cache", 12), ("synthetic-second", 71)):
    muse_usage.observe(root / "cache" / muse_usage.STORE_FILENAME, "Bearer " + key, json.dumps({
        "type": "response.subscription_usage", "subscription": {
            "window": {"used_percent": used, "resets_at": now + 7200, "window_duration_mins": 300}}}))

from hermes_cli import inventory, model_switch_providers as m
from hermes_constants import set_hermes_home_override


def windows():
    """What an open Desktop picker draws: the catalog row, then its on-demand usage read."""
    with patch("agent.models_dev.fetch_models_dev", return_value={}), \
            patch.object(m, "_fetch_picker_live_models", return_value=None):
        ctx = inventory.load_picker_context()
        deadline = time.monotonic() + 10
        while True:
            payload = inventory.build_model_options_payload(ctx, explicit_only=True)
            (row,) = [r for r in payload["providers"] if r["slug"] == "muse-code"]
            assert not row.get("is_user_defined")
            usage = row.get("usage") or {}
            if usage.get("on_demand"):
                payload = inventory.build_model_options_payload(ctx, explicit_only=True, picker_usage=True)
                (row,) = [r for r in payload["providers"] if r["slug"] == "muse-code"]
                usage = row["usage"]
            if usage.get("windows") or time.monotonic() > deadline:
                return [(w["label"], w["used_percent"]) for w in usage.get("windows") or []]
            time.sleep(0.1)  # Older hosts refresh the row in the background.


first = windows()
set_hermes_home_override(second)
print("USAGE=" + json.dumps([first, windows()]))
'''


def test_desktop_picker_gets_the_quota_of_each_profile(tmp_path):
    line = _run(tmp_path, USAGE_SCRIPT, {}, "USAGE=", cache=True)
    assert line == [[["5-hour", 12.0]], [["5-hour", 71.0]]]
