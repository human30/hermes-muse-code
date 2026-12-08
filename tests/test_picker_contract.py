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


def _rows(tmp_path, providers, *, env_token=False, cache=False):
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
    done = subprocess.run([os.environ.get("HERMES_TEST_PYTHON", sys.executable), "-c", SCRIPT], env=env, capture_output=True, text=True,
                          timeout=60, check=False, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    line = next(x for x in done.stdout.splitlines() if x.startswith("ROWS="))
    return json.loads(line[5:])


def test_dedicated_row_coexists_with_keyless_other_provider(tmp_path):
    rows = _rows(tmp_path, {"other": {"name": "Other", "models": ["x"]}}, env_token=True)
    assert rows["muse-code"][0] == "canonical"
    assert "muse-wonder-1.0" in rows["muse-code"][1]
    assert not any(m.startswith("muse-") for m in rows["other"][1])


def test_characterization_core_omits_native_row_for_cache_only_auth(tmp_path):
    """Pins a current Hermes limitation; passing does not mean it is fixed."""
    rows = _rows(tmp_path, {"other": {"name": "Other"}}, cache=True)
    assert "muse-code" not in rows


def test_characterization_core_merges_keyless_user_provider_rows(tmp_path):
    # Characterises core grouping: no URL + no credential + no api_mode => one group, first slug wins.
    rows = _rows(tmp_path, {"alpha": {"name": "Alpha", "models": ["a1"]},
                            "muse-code": {"models": ["muse-spark-1.3"]}}, cache=True)
    assert "muse-code" not in rows
    assert rows["alpha"][1] == ["a1", "muse-spark-1.3"]


def test_explicit_api_mode_prevents_config_rows_from_merging(tmp_path):
    rows = _rows(tmp_path, {"alpha": {"name": "Alpha", "models": ["a1"]},
                            "muse-code": {"api_mode": "codex_responses", "models": ["muse-ember-1.1"]}}, cache=True)
    assert rows["alpha"][1] == ["a1"]
    assert rows["muse-code"] == ["user-config", ["muse-ember-1.1"]]
