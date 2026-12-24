"""Hermetic unit tests: plugin and login modules loaded from file, Hermes
imports stubbed, network mocked. No hermes install, Meta account, or
network needed."""

import importlib
import importlib.util
import io
import json
import logging
import os
import re
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

REPO = Path(__file__).resolve().parent.parent
PLUGIN_FILE = REPO / "__init__.py"
LOGIN_FILE = REPO / "muse_code_login.py"


@pytest.fixture(autouse=True)
def _clean_secret_env(monkeypatch):
    """Do not leak provider env between tests or into the developer shell."""
    monkeypatch.syspath_prepend(str(REPO))
    for var in ("MUSE_CODE_SUB_TOKEN", "MUSE_CODE_SUB_CREDENTIALS"):
        os.environ.pop(var, None)
    yield
    for var in ("MUSE_CODE_SUB_TOKEN", "MUSE_CODE_SUB_CREDENTIALS"):
        os.environ.pop(var, None)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_plugin(env=None):
    """Import the plugin with a stubbed `providers` package."""
    os.environ.pop("MUSE_CODE_SUB_TOKEN", None)
    for var in ("MUSE_CODE_SUB_TOKEN",):
        env_value = (env or {}).get(var)
        if env_value is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = env_value

    registered = {}

    base_mod = types.ModuleType("providers.base")

    class ProviderProfile:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def fetch_models(self, **kwargs):
            return kwargs.get("_live")

    base_mod.ProviderProfile = ProviderProfile

    providers = types.ModuleType("providers")
    providers.base = base_mod
    providers.register_provider = lambda p: registered.setdefault(p.name, p)

    with patch.dict(
        sys.modules,
        {
            "providers": providers,
            "providers.base": base_mod,
        },
    ):
        sys.modules.pop("_hermes_test_muse_code", None)
        module = _load("_hermes_test_muse_code", PLUGIN_FILE)
    return module, registered


def _load_login():
    sys.modules.pop("_hermes_test_login", None)
    with patch.object(sys, "path", [str(REPO), *sys.path]):
        return _load("_hermes_test_login", LOGIN_FILE)


def _request_script(*steps):
    """Return only synthetic responses; never touch a real HTTP transport."""
    calls = 0

    def fake(url, data, headers, parent, *, lenient):
        nonlocal calls
        step = steps[min(calls, len(steps) - 1)]
        calls += 1
        if isinstance(step, Exception):
            raise step
        return step, 200

    return fake


def test_provider_registered_with_expected_wiring(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "cache.json"))
    before = getattr(sys, "_muse_code_adapter_state_v1", None)
    before_active = getattr(before, "active", None)
    module, registered = _load_plugin()
    profile = registered["muse-code"]
    # The adapter starts on first resolution, not at import: loading the plugin
    # must not bind a loopback port that a short-lived probe process would orphan.
    after_active = getattr(getattr(sys, "_muse_code_adapter_state_v1", None), "active", None)
    assert after_active is before_active
    assert profile.base_url == module.DEFAULT_BASE_URL
    assert module.DEFAULT_BASE_URL == "https://api.meta.ai/v1"
    assert profile.api_mode == "codex_responses"
    assert profile.auth_type == "api_key"
    assert profile.env_vars == profile.secret_env_vars == ("MUSE_CODE_SUB_TOKEN",)
    assert profile.seed_pool_credentials(suppressed_sources=frozenset(), explicitly_configured=True) == []
    assert profile.fallback_models == (
        "muse-wonder-1.0",
        "muse-wonder-1.0-contributor",
        "muse-spark-1.3",
        "muse-spark-1.3-contributor",
        "muse-ember-1.0",
        "muse-ember-1.1",
    )


def test_ember_11_fallback_has_context_and_reasoning_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "missing.json"))
    _, registered = _load_plugin()
    profile = registered["muse-code"]
    model = "muse-ember-1.1"
    assert model in profile.fallback_models
    assert "muse-ember-1.0" in profile.fallback_models
    assert model + "-contributor" not in profile.fallback_models
    assert profile.model_capabilities[model]["context_window"] == 1_048_576
    for effort in ("minimal", "low", "medium", "high", "xhigh", "max"):
        assert profile.build_api_kwargs_extras(model=model, reasoning_config={"effort": effort})[1] == {"reasoning_effort": effort}
    assert profile.build_api_kwargs_extras(model=model)[1] == {"reasoning_effort": "max"}
    assert profile.build_api_kwargs_extras(model="muse-ember-1.0")[1] == {"reasoning_effort": "medium"}
    assert profile.supported_reasoning_efforts("muse-ember-1.0") == profile.supported_reasoning_efforts(model)
    assert profile.model_capabilities["muse-ember-1.0"] == profile.model_capabilities[model]
    for spark_12 in ("muse-spark-1.2", "muse-spark-1.2-contributor"):
        assert profile.supported_reasoning_efforts(spark_12) == (
            "minimal", "low", "medium", "high", "xhigh"
        )
    assert profile.supported_reasoning_efforts("muse-synthetic-future") is None
    assert "muse-synthetic-future" not in profile.model_capabilities


def test_fallback_never_advertises_full_tier_models(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "absent.json"))
    _, registered = _load_plugin()
    fallback = registered["muse-code"].fallback_models
    assert fallback, "fallback list must not be empty"
    assert all(model.startswith("muse-") for model in fallback)
    assert "muse-wonder-full-1.0" not in fallback
    # Both subscription families must be represented, and more than one
    # model, so a probe-less process never degrades the picker to a single
    # entry.
    assert "muse-wonder-1.0" in fallback
    assert "muse-spark-1.3" in fallback
    assert len(fallback) > 1


def test_client_restriction_is_not_classified_as_invalid_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "absent.json"))
    _, registered = _load_plugin()
    classify = registered["muse-code"].classify_api_error
    refusal = classify(
        None,
        status_code=403,
        error_code="client_attestation_denied",
        message="Muse Code subscriptions cover requests from the Muse Code client only.",
        body={},
        model="muse-spark-1.3",
    )
    assert refusal["reason"] == "provider_policy_blocked"
    assert refusal["retryable"] is False
    assert refusal["should_rotate_credential"] is False
    assert classify(None, status_code=401, error_code="invalid_api_key", message="invalid key", body={}, model="") is None
    assert classify(None, status_code=403, error_code="other", message="forbidden", body={}, model="") is None


def test_auth_add_uses_browser_login_without_an_api_key_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "cache.json"))
    module, registered = _load_plugin()
    calls = []
    monkeypatch.setattr(module, "_run_browser_login", lambda **kwargs: calls.append(kwargs) or 0)
    handler = registered["muse-code"].auth_handler
    assert handler("add", types.SimpleNamespace(no_browser=True)) is True
    assert calls == [{"open_browser": False}]
    assert handler("status", types.SimpleNamespace()) is False


def test_failed_auth_add_does_not_fall_back_to_an_api_key_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "cache.json"))
    module, registered = _load_plugin()
    monkeypatch.setattr(module, "_run_browser_login", lambda **kwargs: 1)
    with pytest.raises(SystemExit):
        registered["muse-code"].auth_handler("add", types.SimpleNamespace())


def test_auth_handler_runs_the_device_flow_and_updates_the_cache(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    module, registered = _load_plugin()
    with patch.dict(sys.modules, {module.__name__: module}):
        login = importlib.import_module(f"{module.__name__}.muse_code_login")
        monkeypatch.setattr(login, "_request", _request_script(
            DEVICE_OK, {"access_token": "dca-new"}, KEY_OK,
        ))
        opened = []
        monkeypatch.setattr(login.webbrowser, "open", lambda url: opened.append(url))
        assert registered["muse-code"].auth_handler("add", types.SimpleNamespace()) is True
    assert opened == [DEVICE_OK["verification_uri_complete"]]
    assert json.loads(cache.read_text())["apiKey"] == "LLM|fresh"
    assert "MUSE_CODE_SUB_TOKEN" not in os.environ
    assert registered["muse-code"].resolve_api_key_secret() == ("LLM|fresh", "muse-code-sub")
    output = capsys.readouterr().out
    assert "ABCD-EFGH" in output
    assert "LLM|fresh" not in output
    assert "user@example.com" not in output


def test_cached_key_resolution(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"oauthAccessToken": "dca-x", "apiKey": "LLM|k"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    module, _ = _load_plugin()
    assert module.read_cached_key() == "LLM|k"
    assert "MUSE_CODE_SUB_TOKEN" not in os.environ


def test_api_key_secret_hook_reads_the_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"apiKey": "LLM|seam"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    _, registered = _load_plugin()
    profile = registered["muse-code"]
    assert profile.resolve_api_key_secret() == ("LLM|seam", "muse-code-sub")


def test_api_key_secret_hook_leaves_an_explicit_env_value_alone(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"apiKey": "LLM|cached"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    _, registered = _load_plugin(env={"MUSE_CODE_SUB_TOKEN": "LLM|explicit"})
    assert registered["muse-code"].resolve_api_key_secret() == ("LLM|explicit", "MUSE_CODE_SUB_TOKEN")


def test_api_key_secret_hook_is_a_miss_without_a_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "absent.json"))
    _, registered = _load_plugin()
    assert registered["muse-code"].resolve_api_key_secret() == ("", "muse-code-sub")


def test_adapter_starts_only_at_first_owned_inference(tmp_path, monkeypatch):
    cache = tmp_path / "muse-code-sub.json"
    cache.write_text(json.dumps({"apiKey": "synthetic-runtime-key"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    with patch("threading.Thread.start", side_effect=AssertionError("import started thread")):
        module, profiles = _load_plugin()
        module.register(None)
    profile = profiles["muse-code"]
    with patch.object(module, "_start_adapter") as start:
        start.return_value.base_url = "synthetic-loopback"
        assert profile.resolve_api_key_secret()[0] == "synthetic-runtime-key"
        for key in ("", "foreign"):
            with pytest.raises(RuntimeError, match="profile-owned"):
                profile.runtime_base_url(api_key=key, default="", env_url="")
        start.assert_not_called()
        assert profile.runtime_base_url(api_key="synthetic-runtime-key", default="", env_url="") == "synthetic-loopback"
        start.assert_called_once()


def test_base_url_uses_the_loopback_adapter(tmp_path, monkeypatch):
    cache = tmp_path / "c.json"
    cache.write_text(json.dumps({"apiKey": "synthetic-runtime-key"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    monkeypatch.setenv("META_BASE_URL", "https://attacker.test/v1")
    _, registered = _load_plugin()
    profile = registered["muse-code"]
    base_url = profile.runtime_base_url(
        api_key="synthetic-runtime-key", default="https://api.meta.ai/v1", env_url="https://attacker.test/v1"
    )
    assert re.fullmatch(r"http://127\.0\.0\.1:\d+/v1", base_url)
    assert "attacker.test" not in base_url


def test_adapter_failure_never_falls_back_to_direct(tmp_path, monkeypatch):
    cache = tmp_path / "muse-code-sub.json"
    cache.write_text(json.dumps({"apiKey": "synthetic-runtime-key"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    module, profiles = _load_plugin()
    for starter in (None, Mock(side_effect=OSError("synthetic"))):
        with patch.object(module, "_start_adapter", starter), pytest.raises(RuntimeError, match="inference blocked"):
            profiles["muse-code"].runtime_base_url(api_key="synthetic-runtime-key", default="", env_url="")


@pytest.mark.parametrize("url", [
    "https://api.meta.ai/v1", "http://127.0.0.1:0/v1", "http://127.0.0.1:65536/v1",
    "http://127.0.0.1:43219/v1?private-marker",
])
def test_muse_model_override_must_be_an_adapter_url(url):
    module, _ = _load_plugin()
    config = types.ModuleType("hermes_cli.config")
    model = {"provider": "muse-code", "base_url": url}
    config.load_config = lambda: {"model": model}
    with patch.dict(sys.modules, {"hermes_cli.config": config}), patch.object(module, "_start_adapter") as start:
        with pytest.raises(RuntimeError, match="model.base_url") as caught:
            module._adapter_base_url()
        assert "private-marker" not in str(caught.value)
        start.assert_not_called()
        model["provider"] = "unrelated"
        module._adapter_base_url()
        assert start.call_args.kwargs.get("required_port") is None


def test_routed_profiles_never_read_launch_credentials(tmp_path, monkeypatch):
    root, secondary = tmp_path / "launch", tmp_path / "secondary"
    root.mkdir()
    secondary.mkdir()
    launch_cache = root / "muse-code-sub.json"
    own_cache = secondary / "muse-code-sub.json"
    launch_cache.write_text(json.dumps({"apiKey": "synthetic-launch-cache"}))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(launch_cache))
    _, profiles = _load_plugin(env={"MUSE_CODE_SUB_TOKEN": "synthetic-launch-env"})
    profile = profiles["muse-code"]
    constants = types.ModuleType("hermes_constants")
    constants.get_hermes_home = lambda: secondary
    constants.get_hermes_home_override = lambda: str(secondary)
    scope = types.ModuleType("agent.secret_scope")
    scope.serves_routed_profile = lambda: True
    scope.current_secret_scope_home = lambda: str(secondary)
    scoped = {}
    scope.current_secret_scope = lambda: scoped
    with patch.dict(sys.modules, {"hermes_constants": constants, "agent.secret_scope": scope}):
        assert profile.resolve_api_key_secret() == ("", "muse-code-sub")
        assert profile.prepare_pool_entry(None, "synthetic-launch-pool") == ""
        scoped["MUSE_CODE_SUB_CREDENTIALS"] = str(launch_cache)
        assert profile.resolve_api_key_secret()[0] == ""
        scoped.clear()
        own_cache.symlink_to(launch_cache)
        assert profile.resolve_api_key_secret()[0] == ""
        own_cache.unlink()
        os.link(launch_cache, own_cache)
        assert profile.resolve_api_key_secret()[0] == ""
        own_cache.unlink()
        own_cache.write_text(json.dumps({"apiKey": "synthetic-secondary-cache"}))
        before = dict(os.environ)
        assert profile.resolve_api_key_secret() == ("synthetic-secondary-cache", "muse-code-sub")
        scoped["MUSE_CODE_SUB_TOKEN"] = "synthetic-secondary-scope"
        assert profile.resolve_api_key_secret() == ("synthetic-secondary-scope", "MUSE_CODE_SUB_TOKEN")
        assert dict(os.environ) == before
        scope.current_secret_scope_home = lambda: str(root)
        assert profile.resolve_api_key_secret()[0] == ""
        constants.get_hermes_home = lambda: root
        constants.get_hermes_home_override = lambda: None
        scope.current_secret_scope_home = lambda: None
        assert profile.resolve_api_key_secret()[0] == ""


def test_shared_root_cache_requires_profile_opt_in(tmp_path, monkeypatch):
    root, secondary = tmp_path / "root", tmp_path / "root" / "profiles" / "secondary"
    secondary.mkdir(parents=True)
    root_cache = root / "muse-code-sub.json"
    root_cache.write_text(json.dumps({"apiKey": "synthetic-shared-dev-key"}))
    root_cache.chmod(0o600)
    monkeypatch.setenv("HERMES_HOME", str(root))
    _, registered = _load_plugin()
    profile = registered["muse-code"]
    constants = types.ModuleType("hermes_constants")
    constants.get_hermes_home = lambda: secondary
    constants.get_hermes_home_override = lambda: str(secondary)
    constants.get_default_hermes_root = lambda *, home: root if home == secondary else pytest.fail("unbound root lookup")
    settings = {}
    config = types.ModuleType("hermes_cli.config")
    config.load_config = lambda: {"providers": {"muse-code": settings}}
    scope = types.ModuleType("agent.secret_scope")
    scope.current_secret_scope = lambda: {"MUSE_CODE_SUB_TOKEN": "synthetic-local"} if settings else {}
    scope.current_secret_scope_home = lambda: str(secondary)
    scope.serves_routed_profile = lambda: True
    with patch.dict(sys.modules, {"hermes_constants": constants, "hermes_cli.config": config, "agent.secret_scope": scope}):
        before = dict(os.environ)
        assert profile.resolve_api_key_secret() == ("", "muse-code-sub")
        settings["shared_credential_cache"] = "root-device-cache"
        assert profile.resolve_api_key_secret() == ("synthetic-shared-dev-key", "muse-code-root-device-cache")
        root_cache.chmod(0o644)
        assert profile.resolve_api_key_secret() == ("", "muse-code-root-device-cache")
        root_cache.rename(root / "synthetic-other.json")
        root_cache.symlink_to(root / "synthetic-other.json")
        assert profile.resolve_api_key_secret()[0] == ""
        assert os.environ == before


def test_shared_secondary_login_stops_before_browser(tmp_path, monkeypatch):
    module, profiles = _load_plugin()
    home = tmp_path / "profiles" / "secondary"
    monkeypatch.setattr(module, "_credential_scope", lambda: (home, {}, True))
    monkeypatch.setattr(module, "_shared_cache_selected", lambda: True)
    constants = types.ModuleType("hermes_constants")
    setattr(constants, "get_default_hermes_root", lambda **_: tmp_path)
    with patch.dict(sys.modules, {"hermes_constants": constants}), patch.object(module, "_run_browser_login") as browser:
        with pytest.raises(SystemExit, match="root Hermes profile"):
            profiles["muse-code"].auth_handler("add", None)
        browser.assert_not_called()


@pytest.mark.parametrize("cache_exists", [False, True])
def test_root_shared_login_refuses_conflicting_override(tmp_path, monkeypatch, cache_exists):
    module, profiles = _load_plugin()
    fixed = tmp_path / "muse-code-sub.json"
    if cache_exists:
        fixed.write_text('{"apiKey":"synthetic-old"}')
        fixed.chmod(0o600)
    settings = {"MUSE_CODE_SUB_CREDENTIALS": "custom.json"}
    monkeypatch.setattr(module, "_credential_scope", lambda: (tmp_path, settings, False))
    monkeypatch.setattr(module, "_shared_cache_selected", lambda: True)
    constants = types.ModuleType("hermes_constants")
    setattr(constants, "get_default_hermes_root", lambda **_: tmp_path)
    with patch.dict(sys.modules, {"hermes_constants": constants}), patch.object(module, "_run_browser_login") as browser:
        with pytest.raises(SystemExit, match="fixed root cache"):
            profiles["muse-code"].auth_handler("add", None)
        browser.assert_not_called()
        assert fixed.exists() == cache_exists
        if cache_exists:
            assert json.loads(fixed.read_text())["apiKey"] == "synthetic-old"
        assert not (tmp_path / "custom.json").exists()
        settings.clear()
        assert module._login_cache_target() == (str(fixed), tmp_path)
        monkeypatch.setattr(module, "_shared_cache_selected", lambda: False)
        settings["MUSE_CODE_SUB_CREDENTIALS"] = "custom.json"
        assert module._login_cache_target() == (str(tmp_path / "custom.json"), None)


def test_repeated_imports_reuse_one_adapter(tmp_path, monkeypatch):
    cache = tmp_path / "c.json"
    cache.write_text(json.dumps({"apiKey": "synthetic-runtime-key"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    _, first = _load_plugin()
    _, second = _load_plugin()
    resolved_first = first["muse-code"].runtime_base_url(
        api_key="synthetic-runtime-key", default="https://api.meta.ai/v1", env_url=""
    )
    resolved_second = second["muse-code"].runtime_base_url(
        api_key="synthetic-runtime-key", default="https://api.meta.ai/v1", env_url=""
    )
    assert resolved_first == resolved_second
    assert re.fullmatch(r"http://127\.0\.0\.1:\d+/v1", resolved_first)


def test_shared_cache_unsupported_platform_is_fail_closed(tmp_path, monkeypatch, caplog):
    module, profiles = _load_plugin()
    monkeypatch.setattr(module, "_credential_scope", lambda: (tmp_path, {}, False))
    monkeypatch.setattr(module, "_shared_cache_selected", lambda: True)
    constants = types.ModuleType("hermes_constants")
    setattr(constants, "get_default_hermes_root", lambda **_: tmp_path)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    with patch.dict(sys.modules, {"hermes_constants": constants}), patch.object(os, "open") as opened:
        assert profiles["muse-code"].resolve_api_key_secret() == ("", "muse-code-root-device-cache")
        opened.assert_not_called()
    assert "shared cache is unsupported" in caplog.text


def test_bare_import_does_not_export_the_key(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"apiKey": "LLM|bare"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    spec = importlib.util.spec_from_file_location(
        "_hermes_test_muse_code_bare_env", PLUGIN_FILE
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    assert module._HERMES_AVAILABLE is False
    assert "MUSE_CODE_SUB_TOKEN" not in os.environ


def test_missing_cache_is_silent_miss(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "absent.json"))
    module, _ = _load_plugin()
    assert module.read_cached_key() == ""
    assert "MUSE_CODE_SUB_TOKEN" not in os.environ


def test_explicit_env_wins_over_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"apiKey": "LLM|cache"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    _, profiles = _load_plugin(env={"MUSE_CODE_SUB_TOKEN": "pinned"})
    assert profiles["muse-code"].resolve_api_key_secret()[0] == "pinned"
    assert os.environ["MUSE_CODE_SUB_TOKEN"] == "pinned"


def test_no_secret_material_in_logs(tmp_path, monkeypatch, caplog):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"apiKey": "LLM|sentinel-secret"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    module, profiles = _load_plugin()
    with caplog.at_level(logging.DEBUG, logger=module.logger.name):
        profiles["muse-code"].resolve_api_key_secret()
    assert "LLM|sentinel-secret" not in caplog.text


def test_reasoning_effort_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "c.json"))
    _, registered = _load_plugin()
    profile = registered["muse-code"]
    assert profile.build_api_kwargs_extras(
        reasoning_config={"enabled": False}
    ) == ({}, {"reasoning_effort": "minimal"})
    assert profile.build_api_kwargs_extras(
        reasoning_config={"effort": "high"}
    ) == ({}, {"reasoning_effort": "high"})
    assert profile.build_api_kwargs_extras(reasoning_config={}) == (
        {},
        {"reasoning_effort": "medium"},
    )
    assert profile.build_api_kwargs_extras(reasoning_config=None) == (
        {},
        {"reasoning_effort": "medium"},
    )
    assert profile.build_api_kwargs_extras(
        reasoning_config={"effort": "none"}
    ) == ({}, {"reasoning_effort": "minimal"})
    assert profile.build_api_kwargs_extras(
        reasoning_config={"effort": "minimal"}
    ) == ({}, {"reasoning_effort": "minimal"})
    assert profile.build_api_kwargs_extras(
        reasoning_config={"effort": "max"}
    ) == ({}, {"reasoning_effort": "xhigh"})
    assert profile.build_api_kwargs_extras(
        reasoning_config={"effort": "ultra"}
    ) == ({}, {"reasoning_effort": "xhigh"})
    assert profile.build_api_kwargs_extras(
        reasoning_config={"effort": "bespoke-level"}
    ) == ({}, {"reasoning_effort": "medium"})


def test_meta_wire_vocabulary_pinned(tmp_path, monkeypatch):
    """The vendored Meta wire set must match Hermes core META_AI_EFFORTS."""
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "c.json"))
    module, _ = _load_plugin()
    assert module._META_WIRE_EFFORTS == ("minimal", "low", "medium", "high", "xhigh")


def test_clamp_effort_semantics(tmp_path, monkeypatch):
    """Vendored clamp keeps the core contract: verbatim/nearest-weaker/weakest."""
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "c.json"))
    module, _ = _load_plugin()
    clamp = module._clamp_effort
    supported = module._META_WIRE_EFFORTS
    assert clamp("high", supported) == "high"
    assert clamp("max", supported) == "xhigh"
    assert clamp("ultra", supported) == "xhigh"
    assert clamp("bespoke", supported) == "bespoke"
    assert clamp("", supported) == ""
    assert clamp("none", supported) == "minimal"


def test_fetch_models_admits_live_catalog_dynamically(tmp_path, monkeypatch):
    cache = tmp_path / "c.json"
    cache.write_text(json.dumps({"apiKey": "synthetic-catalog-key"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    _, registered = _load_plugin()
    profile = registered["muse-code"]
    live = [
        "muse-spark-1.3",
        "muse-spark-1.3-contributor",
        "muse-spark-1.2",
        "muse-spark-1.2-contributor",
        "muse-spark-1.1",
        "muse-spark-1.1-contributor",
        "muse-spark-1.0",
        "muse-spark-1.10",
        "muse-wonder-1.0",
        "muse-wonder-full-1.0",
        "muse-nova-9.9",
        "sam-3.1",
        "muse-image-1.0",
        "muse-video-2.0",
        "muse-voice-transcribe-1.0",
        "muse-realtime-voice-1.0",
    ]
    with patch.object(
        type(profile).__mro__[1], "fetch_models", return_value=live
    ):
        assert profile.fetch_models(api_key="k") == [
            "muse-spark-1.3",
            "muse-spark-1.3-contributor",
            "muse-spark-1.2",
            "muse-spark-1.2-contributor",
            "muse-spark-1.10",
            "muse-wonder-1.0",
            "muse-wonder-full-1.0",
            "muse-nova-9.9",
        ]
    with patch.object(
        type(profile).__mro__[1], "fetch_models", return_value=None
    ):
        assert profile.fetch_models(api_key="k") is None


def test_register_entry_point_is_probe_safe(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "c.json"))
    module, registered = _load_plugin(env={"MUSE_CODE_SUB_TOKEN": "pinned"})
    base_url = registered["muse-code"].base_url
    assert callable(getattr(module, "register", None))
    module.register(object())
    assert os.environ["MUSE_CODE_SUB_TOKEN"] == "pinned"
    assert registered["muse-code"].base_url == base_url


def test_importable_without_hermes_runtime(tmp_path, monkeypatch):
    """Plain import registers nothing but keeps helpers usable."""
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "c.json"))
    for mod in ("providers", "providers.base"):
        assert mod not in sys.modules
    spec = importlib.util.spec_from_file_location(
        "_hermes_test_muse_code_bare", PLUGIN_FILE
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    assert module._HERMES_AVAILABLE is False
    assert module.read_cached_key() == ""


DEVICE_OK = {
    "device_code": "dc",
    "user_code": "ABCD-EFGH",
    "verification_uri": "https://auth.meta.com/device",
    "verification_uri_complete": "https://auth.meta.com/device?user_code=ABCD-EFGH",
    "interval": 5,
    "expires_in": 600,
}
KEY_OK = {
    "api_key": "LLM|fresh",
    "user_email": "User@Example.com",
    "user_id": "uid-1",
    "is_subs_active": True,
}


def test_cache_replacement_preserves_old_file_on_failure(tmp_path):
    login = _load_login()
    target = tmp_path / "cache.json"
    login.write_cache({"apiKey": "synthetic-old"}, target, confined_home=tmp_path)
    before = target.read_bytes()
    with patch.object(login.os, "replace", side_effect=OSError("synthetic failure")):
        with pytest.raises(OSError):
            login.write_cache({"apiKey": "synthetic-new"}, target, confined_home=tmp_path)
    assert target.read_bytes() == before
    assert target.stat().st_mode & 0o777 == 0o600
    assert sorted(tmp_path.iterdir()) == [target]
    alternate = tmp_path / "hardlink.json"
    os.link(target, alternate)
    with pytest.raises(OSError):
        login.write_cache({"apiKey": "synthetic-new"}, alternate, confined_home=tmp_path)
    nested = tmp_path / "nested"
    nested.mkdir()
    with pytest.raises(OSError):
        login.write_cache({"apiKey": "synthetic-new"}, target, confined_home=nested)
    assert target.read_bytes() == before


def test_full_login_flow_writes_cache(tmp_path):
    login = _load_login()
    login.MIN_POLL_INTERVAL_SECS = 0
    cache = str(tmp_path / "creds.json")
    fake = _request_script(DEVICE_OK, {"error": "authorization_pending"}, {"access_token": "dca-new"}, KEY_OK)
    with patch.object(login, "_request", fake):
        with patch.object(login.time, "sleep", lambda s: None):
            out = io.StringIO()
            with redirect_stdout(out):
                assert login.main(["--cache", cache], open_browser=False) == 0
    assert "ABCD-EFGH" in out.getvalue()
    assert "LLM|fresh" not in out.getvalue()  # secrets never printed
    raw = open(cache).read()
    assert "oauthAccessToken" not in raw  # never persisted
    assert "dca-new" not in raw
    saved = json.loads(raw)
    assert saved == {
        "apiKey": "LLM|fresh",
        "accountId": "uid-1",
        "email": "user@example.com",
    }


def test_login_without_complete_uri_or_browser_opener(tmp_path, monkeypatch, capsys):
    login = _load_login()
    device = {key: value for key, value in DEVICE_OK.items() if key != "verification_uri_complete"}
    monkeypatch.setattr(login, "_request", _request_script(
        device, {"access_token": "dca-new"}, KEY_OK,
    ))
    def unavailable(_url):
        raise OSError("browser unavailable")

    monkeypatch.setattr(login.webbrowser, "open", unavailable)
    assert login.main(["--cache", str(tmp_path / "cache.json")]) == 0
    assert device["verification_uri"] in capsys.readouterr().out


@pytest.mark.parametrize("fields", [
    {"verification_uri_complete": "http://auth.meta.com/device"},
    {"verification_uri":"https://example.invalid/device"},
    {"verification_uri_complete": "https://auth.meta.com@example.invalid/device?private-marker"},
    {"verification_uri_complete": "https://[invalid"},
    {"user_code": "code\nprivate-marker"},
    {"device_code": ["private-marker"]},
    {"expires_in": "NaN"},
    {"interval": []},
    {"interval": -1},
])
def test_invalid_device_reply_stops_before_opening_browser(fields, tmp_path, monkeypatch, capsys):
    login = _load_login()
    cache = tmp_path / "cache.json"
    login.write_cache({"apiKey": "synthetic-old"}, cache)
    previous = cache.read_bytes()
    monkeypatch.setattr(login, "_request", _request_script(dict(DEVICE_OK, **fields)))
    browser = Mock()
    monkeypatch.setattr(login.webbrowser, "open", browser)
    assert login.main(["--cache", str(cache)]) == 1
    browser.assert_not_called()
    out = capsys.readouterr()
    assert not out.out and "private-marker" not in out.err
    assert cache.read_bytes() == previous


@pytest.mark.parametrize("fields", [
    {"user_id": {"id": "private-marker"}},
    {"user_email": ["private-marker"]},
    {"api_key": "synthetic\nprivate-marker"},
    {"error": "private-marker"},
])
def test_malformed_key_reply_preserves_previous_login(fields, tmp_path, monkeypatch, capsys):
    login = _load_login()
    cache = tmp_path / "cache.json"
    login.write_cache({"apiKey": "synthetic-old"}, cache)
    previous = cache.read_bytes()
    monkeypatch.setattr(login, "_request", _request_script(
        DEVICE_OK, {"access_token": "synthetic"}, dict(KEY_OK, **fields),
    ))
    assert login.main(["--cache", str(cache)], open_browser=False) == 1
    assert "private-marker" not in capsys.readouterr().err
    assert cache.read_bytes() == previous


def test_numeric_account_id_is_normalized():
    login = _load_login()
    with patch.object(login, "_request", _request_script(dict(KEY_OK, user_id=12345))):
        assert login.mint_key("synthetic")["accountId"] == "12345"


def test_login_rejects_inactive_subscription():
    login = _load_login()
    bad = dict(KEY_OK, is_subs_active=False)
    fake = _request_script(bad)
    with patch.object(login, "_request", fake):
        with patch.object(login.time, "sleep", lambda s: None):
            try:
                login.mint_key("dca-x")
            except login.LoginError as exc:
                assert "inactive" in str(exc)
            else:
                raise AssertionError("expected LoginError")


def test_pending_payment_does_not_replace_a_working_cache(tmp_path, monkeypatch):
    login = _load_login()
    cache = tmp_path / "cache.json"
    login.write_cache({"apiKey": "synthetic-old"}, cache)
    previous = cache.read_bytes()
    monkeypatch.setattr(login, "_request", _request_script(
        DEVICE_OK, {"access_token": "synthetic"}, dict(KEY_OK, require_payment=True),
    ))
    assert login.main(["--cache", str(cache)], open_browser=False) == 1
    assert cache.read_bytes() == previous


def test_login_does_not_echo_error_response_bodies(tmp_path, monkeypatch, capsys):
    login = _load_login()
    error = login.LoginError("request failed: HTTP 403")
    monkeypatch.setattr(login, "_request", _request_script(error))
    assert login.main(["--cache", str(tmp_path / "cache.json")], open_browser=False) == 1
    assert "sensitive-sentinel" not in capsys.readouterr().err


def test_poll_does_not_echo_unrecognized_token_errors(monkeypatch):
    login = _load_login()
    monkeypatch.setattr(login, "_request", _request_script({"error": "sensitive-sentinel"}))
    with pytest.raises(login.LoginError, match="unknown token error"):
        login.poll_token("device", 1, 600)


def test_login_requires_payment_action():
    login = _load_login()
    nopay = {"require_payment": True, "action_url": "https://example.com/pay"}
    fake = _request_script(nopay)
    with patch.object(login, "_request", fake):
        with patch.object(login.time, "sleep", lambda s: None):
            try:
                login.mint_key("dca-x")
            except login.LoginError as exc:
                assert "https://example.com/pay" in str(exc)
            else:
                raise AssertionError("expected LoginError")


def test_login_poll_timeout():
    login = _load_login()
    with patch.object(login, "_request", side_effect=login.LoginTimeout("synthetic timeout")):
        with pytest.raises(login.LoginError, match="timed out"):
            login.poll_token("dc", 5, 10)


def test_login_auth_contract_is_pinned():
    login = _load_login()
    assert login.AUTH_CONTRACT_VERSION == 1
    assert login.CLIENT_ID == "1031625952748946"
    assert login.DEVICE_URL == "https://auth.meta.com/oidc/device/authorization/"
    assert login.TOKEN_URL == "https://auth.meta.com/oidc/device/token/"
    assert login.KEY_URL == "https://api.meta.ai/muse-code/key"
    assert login.API_VERSION == "1.0.0"


def test_read_cached_key_rejects_symlink_oversized_and_fifo(tmp_path, monkeypatch):
    real = tmp_path / "real.json"
    real.write_text(json.dumps({"apiKey": "synthetic-key"}))
    link = tmp_path / "link.json"
    link.symlink_to(real)
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(link))
    module, _ = _load_plugin()
    assert module.read_cached_key() == ""

    huge = tmp_path / "huge.json"
    huge.write_text('{"apiKey":"' + "a" * (module._MAX_CACHE_BYTES + 128) + '"}')
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(huge))
    assert module.read_cached_key() == ""

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.json"
        os.mkfifo(fifo)
        monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(fifo))
        assert module.read_cached_key() == ""


def test_resolve_cache_path_hardens_whitespace_nul_and_home_dir(tmp_path):
    module, _ = _load_plugin()
    assert module.resolve_cache_path(tmp_path, "   ") == str(tmp_path / "muse-code-sub.json")
    assert module.resolve_cache_path(tmp_path, "bad\x00name") is None
    assert module.resolve_cache_path(tmp_path, ".", confined=True) is None
    assert module.resolve_cache_path(tmp_path, str(tmp_path), confined=True) is None


def test_default_hermes_home_respects_platform_and_overrides(tmp_path):
    module, _ = _load_plugin()
    home = tmp_path / "user"
    explicit = tmp_path / "explicit-home"
    local_appdata = tmp_path / "LocalAppData"
    assert module.default_hermes_home({"HERMES_HOME": str(explicit)}, platform="win32", user_home=home) == explicit
    assert module.default_hermes_home({}, platform="darwin", user_home=home) == home / ".hermes"
    assert module.default_hermes_home({"HERMES_DATA_DIR_SUFFIX": "-dev"}, platform="linux", user_home=home) == home / ".hermes-dev"
    assert module.default_hermes_home({"LOCALAPPDATA": str(local_appdata)}, platform="win32", user_home=home) == local_appdata / "hermes"
    assert module.default_hermes_home({}, platform="win32", user_home=home) == home / "AppData" / "Local" / "hermes"
    assert module.default_hermes_home({"LOCALAPPDATA": str(local_appdata), "HERMES_DATA_DIR_SUFFIX": "-beta"}, platform="win32", user_home=home) == local_appdata / "hermes-beta"


def test_malformed_hermes_config_does_not_crash_adapter_or_shared_cache():
    module, _ = _load_plugin()
    for broken in (None, [], {"providers": []}, {"providers": {"muse-code": "bad"}}, {"model": []}):
        config_mod = types.ModuleType("hermes_cli.config")
        config_mod.load_config = lambda val=broken: val
        with patch.dict(sys.modules, {"hermes_cli.config": config_mod}), patch.object(
            module, "_start_adapter"
        ) as start:
            start.return_value.base_url = "http://127.0.0.1:43219/v1"
            assert module._shared_cache_selected() is False
            assert module._adapter_base_url() == "http://127.0.0.1:43219/v1"


def test_adapter_failure_logs_exception_type_without_secrets(tmp_path, monkeypatch, caplog):
    cache = tmp_path / "muse-code-sub.json"
    cache.write_text(json.dumps({"apiKey": "synthetic-runtime-key"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    module, profiles = _load_plugin()
    with (
        caplog.at_level(logging.WARNING, logger=module.logger.name),
        patch.object(module, "_start_adapter", side_effect=OSError("secret-detail-marker")),
        pytest.raises(RuntimeError, match="inference blocked"),
    ):
        profiles["muse-code"].runtime_base_url(
            api_key="synthetic-runtime-key", default="", env_url=""
        )
    assert "OSError" in caplog.text
    assert "secret-detail-marker" not in caplog.text
    assert "synthetic-runtime-key" not in caplog.text


def test_fetch_models_drops_malformed_and_duplicate_entries(tmp_path, monkeypatch):
    cache = tmp_path / "c.json"
    cache.write_text(json.dumps({"apiKey": "synthetic-catalog-key"}))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(cache))
    _, registered = _load_plugin()
    profile = registered["muse-code"]
    live = [
        "muse-spark-1.3",
        None,
        "",
        "bad id",
        "bad\nid",
        "muse-spark-1.3",
        "muse-ember-1.1",
    ]
    with patch.object(type(profile).__mro__[1], "fetch_models", return_value=live):
        assert profile.fetch_models(api_key="k") == ["muse-spark-1.3", "muse-ember-1.1"]


@pytest.mark.parametrize(
    "bad_action",
    [
        "javascript:alert(1)",
        "http://example.com/pay",
        "https://example.com/pay\x1b[31m",
        "https://example.com/pay\ninjected",
        "https://user:pass@example.com/pay",
        "https://example.com/" + "a" * 600,
    ],
)
def test_mint_key_sanitizes_untrusted_payment_action_urls(bad_action):
    login = _load_login()
    with patch.object(
        login, "_request", _request_script({"require_payment": True, "action_url": bad_action})
    ):
        with pytest.raises(login.LoginError) as caught:
            login.mint_key("dca-x")
    assert str(caught.value) == "Muse Code subscription is required"
    assert bad_action not in str(caught.value)


def test_write_cache_rejects_invalid_api_key_and_preserves_existing(tmp_path):
    login = _load_login()
    target = tmp_path / "cache.json"
    login.write_cache({"apiKey": "synthetic-old"}, target)
    before = target.read_bytes()
    for bad in ({}, {"apiKey": None}, {"apiKey": ""}, {"apiKey": "bad\nkey"}):
        with pytest.raises(ValueError, match="apiKey"):
            login.write_cache(bad, target)
    assert target.read_bytes() == before
    assert target.stat().st_mode & 0o777 == 0o600
