"""Offline integration against an installed Hermes source checkout.

Set HERMES_TEST_SOURCE to run this test with the installed interpreter and its dependencies.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_installed_hermes_registry_credential_scope_and_responses(tmp_path):
    source = os.getenv("HERMES_TEST_SOURCE")
    if not source and os.getenv("HERMES_REQUIRE_INSTALLED") != "1":
        pytest.skip("requires installed Hermes runtime")
    assert source and (Path(source) / "hermes_cli" / "auth.py").is_file(), "Hermes source required"
    expected_sha = os.getenv("HERMES_EXPECTED_SHA")
    if expected_sha:
        assert subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() == expected_sha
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
from agent.credential_pool import load_pool
from agent.transports.codex import ResponsesApiTransport
from hermes_cli.auth import get_api_key_provider_status, resolve_provider
from hermes_cli.runtime_provider import choose_pool_key
from hermes_constants import set_hermes_home_override
from providers import get_provider_profile

def deny(*args, **kwargs):
    raise OSError("offline")

root = Path(os.environ["HERMES_HOME"])
home = root / "profiles" / "synthetic-secondary"
set_multiplex_context(True)
set_hermes_home_override(home)
set_secret_scope({}, profile_home=str(home))
os.environ["MUSE_CODE_SUB_TOKEN"] = "synthetic-launch-only"
with patch.object(socket.socket, "connect", deny), patch.object(socket.socket, "bind", deny):
    assert resolve_provider("muse-code") == "muse-code"
    profile = get_provider_profile("muse-code")
    assert profile and profile.secret_env_vars == ("MUSE_CODE_SUB_TOKEN",)
    assert profile.prepare_pool_entry(None, "synthetic-inherited") == ""
    assert profile.seed_pool_credentials(suppressed_sources=frozenset(), explicitly_configured=True) == []
    assert not get_api_key_provider_status("muse-code")["configured"]
    assert choose_pool_key(load_pool("muse-code"), "muse-code") is None
    before = dict(os.environ)
    with (home / "config.yaml").open("a") as f:
        f.write("providers:\n  muse-code:\n    shared_credential_cache: root-device-cache\n")
    status = get_api_key_provider_status("muse-code")
    assert status["configured"] and status["key_source"] == "muse-code-root-device-cache"
    assert os.environ == before
    for base_url in (profile.base_url, "http://localhost:1/v1"):
        for requested in ("minimal", "high", "max", None):
            payload = ResponsesApiTransport().build_kwargs("muse-ember-1.1", [], provider="muse-code",
                base_url=base_url, reasoning_config={"effort": requested} if requested else None,
                request_overrides={"prompt_cache_retention": "in_memory"})
            assert payload["reasoning"]["effort"] == (requested or os.environ["HERMES_EXPECTED_UNSET"])
            assert payload["store"] is False
            assert payload["prompt_cache_retention"] == "in_memory"
'''
    env = {k: os.environ[k] for k in ("PATH", "PYTHONPATH", "LANG", "TMPDIR") if k in os.environ}
    env.update(HOME=str(tmp_path), HERMES_HOME=str(root), PYTHONPATH=source + os.pathsep + env.get("PYTHONPATH", ""),
               HERMES_EXPECTED_UNSET=os.getenv("HERMES_EXPECTED_UNSET", "medium"))
    result = subprocess.run([os.environ.get("HERMES_TEST_PYTHON", sys.executable), "-c", script], env=env, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    print(result.stdout.strip())


def test_saved_model_uses_current_process_adapter(tmp_path):
    """Exercise Hermes' precedence for model.base_url with a synthetic saved port."""
    source = os.getenv("HERMES_TEST_SOURCE")
    if not source and os.getenv("HERMES_REQUIRE_INSTALLED") != "1":
        pytest.skip("requires installed Hermes runtime")
    assert source
    root = tmp_path / ".hermes"
    plugin = root / "plugins" / "muse-code-subscription"
    plugin.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[1]
    for path in (*repo.glob("*.py"), repo / "plugin.yaml"):
        shutil.copyfile(path, plugin / path.name)
    script = r'''
import json, os, socket
from pathlib import Path

def deny(*args, **kwargs):
    raise OSError("offline")

socket.socket.connect = deny
with socket.socket() as busy:
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    saved = f"http://127.0.0.1:{busy.getsockname()[1]}/v1"
    config = {
        "plugins": {"enabled": ["muse-code-subscription"]},
        "model": {"provider": "muse-code", "default": "muse-ember-1.1", "base_url": saved},
    }
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(json.dumps(config))
    from hermes_cli.auth import resolve_provider
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from providers import get_provider_profile
    assert resolve_provider("muse-code") == "muse-code"
    profile = get_provider_profile("muse-code")
    try:
        resolve_runtime_provider(requested="muse-code", target_model="muse-ember-1.1")
    except RuntimeError as exc:
        assert "model.base_url" in str(exc)
    else:
        raise AssertionError("returned a route owned by another listener")

runtime = resolve_runtime_provider(requested="muse-code", target_model="muse-ember-1.1")
owned = profile.runtime_base_url(api_key=runtime["api_key"], default="", env_url="")
assert saved == runtime["base_url"] == owned
'''
    env = {k: os.environ[k] for k in ("PATH", "PYTHONPATH", "LANG", "TMPDIR") if k in os.environ}
    env.update(HOME=str(tmp_path), HERMES_HOME=str(root), MUSE_CODE_SUB_TOKEN="synthetic-test",
               PYTHONPATH=source + os.pathsep + env.get("PYTHONPATH", ""))
    run = subprocess.run([os.environ.get("HERMES_TEST_PYTHON", sys.executable), "-c", script], env=env, capture_output=True,
                         text=True, timeout=30, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
