"""Offline integration against an installed Hermes source checkout.

Set HERMES_TEST_SOURCE to run this test with the installed interpreter and its dependencies.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(not os.getenv("HERMES_TEST_SOURCE"), reason="requires installed Hermes runtime")
def test_installed_hermes_registry_credential_scope_and_responses(tmp_path):
    root = tmp_path / ".hermes"
    root.mkdir()
    (root / "config.yaml").write_text("{}\n")
    root_cache = root / "muse-code-sub.json"
    root_cache.write_text('{"apiKey":"synthetic-shared-only"}')
    root_cache.chmod(0o600)
    home = root / "profiles" / "synthetic-secondary"
    repo = Path(__file__).resolve().parents[1]
    plugin = home / "plugins" / "muse-code-subscription"
    plugin.mkdir(parents=True)
    for path in (*repo.glob("*.py"), repo / "plugin.yaml"):
        shutil.copyfile(path, plugin / path.name)
    (home / "config.yaml").write_text("plugins:\n  enabled: [muse-code-subscription]\n")
    script = r'''
import os
import socket
from pathlib import Path
from unittest.mock import patch
from agent.secret_scope import set_multiplex_context, set_secret_scope
from agent.transports.codex import ResponsesApiTransport
from hermes_cli.auth import get_api_key_provider_status, resolve_provider
from hermes_constants import set_hermes_home_override
from providers import get_provider_profile

def deny(*args, **kwargs):
    raise OSError("offline")

root = Path(os.environ["HERMES_HOME"])
home = root / "profiles" / "synthetic-secondary"
set_multiplex_context(True)
set_hermes_home_override(home)
set_secret_scope({}, profile_home=str(home))
with patch.object(socket.socket, "connect", deny), patch.object(socket.socket, "bind", deny):
    assert resolve_provider("muse-code") == "muse-code"
    profile = get_provider_profile("muse-code")
    assert profile and profile.secret_env_vars == ("MUSE_CODE_SUB_TOKEN",)
    assert profile.prepare_pool_entry(None, "synthetic-inherited") == ""
    assert profile.seed_pool_credentials(suppressed_sources=frozenset(), explicitly_configured=True) == []
    assert not get_api_key_provider_status("muse-code")["configured"]
    before = dict(os.environ)
    with (home / "config.yaml").open("a") as f:
        f.write("providers:\n  muse-code:\n    shared_credential_cache: root-device-cache\n")
    status = get_api_key_provider_status("muse-code")
    assert status["configured"] and status["key_source"] == "muse-code-root-device-cache"
    assert os.environ == before
    for requested, expected in (("minimal", "minimal"), ("high", "high"), ("max", "max")):
        payload = ResponsesApiTransport().build_kwargs("muse-ember-1.1", [], provider="muse-code",
            base_url=profile.base_url, reasoning_config={"effort": requested})
        assert payload["reasoning"]["effort"] == expected
    payload = ResponsesApiTransport().build_kwargs("muse-ember-1.1", [], provider="muse-code",
        base_url=profile.base_url)
    print("UNSET_RESPONSES_EFFORT", payload["reasoning"]["effort"])
'''
    env = {k: os.environ[k] for k in ("PATH", "PYTHONPATH", "LANG", "TMPDIR") if k in os.environ}
    source = os.environ["HERMES_TEST_SOURCE"]
    env.update(HOME=str(tmp_path), HERMES_HOME=str(root), PYTHONPATH=source + os.pathsep + env.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    print(result.stdout.strip())
