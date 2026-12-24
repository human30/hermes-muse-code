"""Muse Code subscription provider — Muse chat models billed to the monthly sub.

No third-party CLI required. Authentication is a Meta device-code login
(performed once via ``muse_code_login.py``): the device flow mints a
stable, account-bound inference key that this provider reads from a local
credential cache. The flow parameters are compatible with the published
behavior of oh-my-pi (MIT-licensed; see NOTICE).

Resolution order: an explicitly configured ``MUSE_CODE_SUB_TOKEN`` wins;
otherwise the cached key from the login step. Any failure is a silent
miss (provider simply shows as unconfigured); misses are debug-logged
without secret material.

Credential cache: ``$HERMES_HOME/muse-code-sub.json`` (override with
``MUSE_CODE_SUB_CREDENTIALS``).

Inference goes through a loopback wire adapter (``muse_adapter.py``): Meta
refuses subscription requests whose flat tool names collide with Muse Code's
builtin names, so the adapter aliases exactly those names on the wire and
restores them in the response. If the adapter cannot bind a loopback port,
inference is blocked to preserve the model-specific consent policy.

The Hermes imports are guarded: outside the Hermes runtime (pytest
collection, linters) the module stays importable and registers nothing.
"""

import hmac
import json
import logging
import os
import re
import stat
from pathlib import Path

if __package__:
    from .cache_path import default_hermes_home, resolve_cache_path
else:
    from cache_path import default_hermes_home, resolve_cache_path

logger = logging.getLogger(__name__)

ENV_VAR = "MUSE_CODE_SUB_TOKEN"
CREDENTIALS_ENV_VAR = "MUSE_CODE_SUB_CREDENTIALS"
CREDENTIALS_FILENAME = "muse-code-sub.json"
# Direct catalog endpoint; inference must pass through the consent adapter.
DEFAULT_BASE_URL = "https://api.meta.ai/v1"
_MAX_CACHE_BYTES = 64 * 1024

try:
    from providers import register_provider
    from providers.base import ProviderProfile
except ImportError:
    _HERMES_AVAILABLE = False
    _start_adapter = None
else:
    _HERMES_AVAILABLE = True
    try:
        from .muse_adapter import start_adapter as _start_adapter
    except ImportError:  # pragma: no cover - only a broken install layout
        _start_adapter = None


def _credential_scope():
    """The routed profile, never the gateway launch environment on a scope miss."""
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


def default_credentials_path(explicit=None) -> str | None:
    """Resolve a cache contained in the bound profile for routed execution."""
    home, scope, routed = _credential_scope()
    override = explicit or str(scope.get(CREDENTIALS_ENV_VAR, "")).strip()
    return resolve_cache_path(home, override, confined=routed)


def _login_cache_target(explicit=None):
    """Return the same fixed cache read by the resolver in shared mode."""
    home, scope, routed = _credential_scope()
    if home is None:
        raise ValueError("Muse Code login requires a bound Hermes profile.")
    if not _shared_cache_selected():
        return default_credentials_path(explicit), home if routed else None

    from hermes_constants import get_default_hermes_root

    root = get_default_hermes_root(home=home).resolve()
    if home.resolve() != root:
        raise ValueError("Renew the shared Muse Code login in the root Hermes profile.")
    fixed = root / CREDENTIALS_FILENAME
    for override in (scope.get(CREDENTIALS_ENV_VAR), explicit):
        if override:
            candidate = resolve_cache_path(root, str(override).strip(), confined=True)
            if candidate is None or Path(os.path.normpath(candidate)) != fixed:
                raise ValueError("Shared Muse Code login requires the fixed root cache; remove the conflicting cache override.")
    return str(fixed), root


def _cache_key(blob) -> str:
    key = blob.get("apiKey", "") if isinstance(blob, dict) else ""
    return key.strip() if isinstance(key, str) else ""


def _muse_code_settings(config) -> dict:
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


def _read_bounded_json_fd(fd: int):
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


def _read_root_device_cache(home: Path) -> str:
    from hermes_constants import get_default_hermes_root

    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK") and hasattr(os, "geteuid")):
        logger.warning("Muse Code shared cache is unsupported on this platform: cannot verify ownership and safe file access")
        return ""
    path = get_default_hermes_root(home=home) / CREDENTIALS_FILENAME
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077 or info.st_nlink != 1:
            os.close(fd)
            return ""
    except Exception:
        os.close(fd)
        raise
    return _cache_key(_read_bounded_json_fd(fd))


def read_cached_key() -> str:
    """Read the profile-local cache without publishing its key to the environment."""
    try:
        path = default_credentials_path()
        if path is None:
            return ""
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


def _explicit_env_key() -> str:
    _, scope, _ = _credential_scope()
    value = str(scope.get(ENV_VAR, "")).strip()
    return "" if value.startswith("op://") else value


def _saved_adapter_port(model) -> int | None:
    """Hermes can give a persisted model.base_url priority over runtime_base_url."""
    if not isinstance(model, dict) or str(model.get("provider") or "").strip().lower() != "muse-code":
        return None
    url = str(model.get("base_url") or "").strip()
    if not url:
        return None
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1/?", url)
    if not match or int(match[1]) > 65535:
        raise RuntimeError("Invalid Muse Code adapter address. Clear model.base_url and restart Hermes.")
    return int(match[1])


def _adapter_base_url() -> str:
    """Start the loopback wire adapter once and return the provider base URL.

    Meta refuses subscription requests whose flat tool names collide with Muse
    Code's builtin names; ``muse_adapter`` aliases exactly those names on the
    wire and restores them in the response. Starting is idempotent, so repeated
    imports and registrations reuse the same server. Never fall back to a direct
    inference URL: it would bypass the request-level consent policy.

    Called lazily, never at import: a short-lived process that only loads the
    plugin (the admission probe, ``hermes plugins validate``, a linter) must not
    bind a loopback port. Each process owns its adapter on the first free port,
    so an adapter left behind by another process is never adopted as this one's.
    """
    if _start_adapter is None:
        raise RuntimeError("Muse Code consent adapter unavailable; inference blocked")
    retention = None
    saved_port = None
    try:
        from hermes_cli.config import load_config
    except ImportError:
        pass
    else:
        config = load_config()
        saved_port = _saved_adapter_port(config.get("model") if isinstance(config, dict) else None)
        settings = _muse_code_settings(config)
        value = settings.get("prompt_cache_retention")
        if value in ("in_memory", "24h"):
            retention = value
        elif value is not None:
            logger.warning("Ignoring unsupported Muse Code prompt_cache_retention")
    try:
        adapter = _start_adapter(
            log=logger.debug, error_log=logger.warning, prompt_cache_retention=retention,
            required_port=saved_port,
        )
    except Exception as error:
        if saved_port is not None:
            logger.warning(
                "Saved Muse Code adapter port unavailable (%s); inference blocked",
                type(error).__name__,
            )
            raise RuntimeError(
                "Cannot bind the saved Muse Code adapter port. Clear model.base_url and restart Hermes."
            ) from None
        logger.warning(
            "Muse Code consent adapter unavailable (%s); inference blocked",
            type(error).__name__,
        )
        raise RuntimeError("Muse Code consent adapter unavailable; inference blocked") from None
    return adapter.base_url


def register(ctx) -> None:
    """Provider registration already ran; discovery must not activate the adapter."""


# Meta Model API (Muse) wire vocabulary, vendored from Hermes core
# (agent/reasoning_effort.py, META_AI_EFFORTS @ Hermes v0.22.0): Meta
# rejects ``none``. Catalog rule 9 forbids third-party plugins from
# importing private core modules, so the two names the bundled meta-ai
# profile imports are copied here instead of imported. Like base_url and
# api_mode below, this is a Meta wire fact the plugin already pins; if
# Meta's accepted levels ever change, update this tuple (and the pin test).
_META_WIRE_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
_EMBER_11 = "muse-ember-1.1"
_EMBER_EFFORTS = (*_META_WIRE_EFFORTS, "max")
_SPARK_12_MODELS = frozenset({"muse-spark-1.2", "muse-spark-1.2-contributor"})
# Official limits: https://dev.meta.ai/docs/muse-ember. The provider's per-request
# output budget and supported input transport stay narrower than these model limits.
_EMBER_CAPABILITIES = {
    model: {
        "context_window": 1_048_576,
        "supports_reasoning": True,
        "supports_vision": True,
        "supports_tools": True,
    }
    for model in ("muse-ember-1.0", _EMBER_11)
}

# Canonical low→high ladder, vendored alongside the tuple above: clamp
# targets resolve against this ordering.
_EFFORT_LADDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")


def _clamp_effort(effort, supported):
    """Clamp a requested effort onto a wire's supported levels.

    Same contract as Hermes core ``clamp_effort`` for this call shape
    (no vendor overrides on the Meta wire): verbatim when supported,
    unknown, or empty; else the nearest weaker supported level, never
    escalating cost; else the weakest supported level. ``none`` is
    never a degradation target.
    """
    requested = str(effort or "").strip().lower()
    if not requested or not supported:
        return effort
    supported_norm = [lvl for lvl in (str(s).strip().lower() for s in supported) if lvl in _EFFORT_LADDER]
    if not supported_norm or requested in supported_norm:
        return effort
    if requested not in _EFFORT_LADDER:
        return effort
    candidates = [level for level in supported_norm if level != "none"]
    if not candidates:
        return effort
    requested_idx = _EFFORT_LADDER.index(requested)
    below = [level for level in candidates if _EFFORT_LADDER.index(level) < requested_idx]
    return max(below, key=_EFFORT_LADDER.index) if below else min(candidates, key=_EFFORT_LADDER.index)


def _classify_client_restriction(error, *, status_code, error_code, message, body, model):
    """Distinguish Meta's client restriction from a revoked credential."""
    if status_code != 403:
        return None
    text = str(message or "").lower()
    if error_code == "client_attestation_denied" or (
        "muse code subscriptions cover requests from the muse code client only" in text
    ):
        return {
            "reason": "provider_policy_blocked",
            "retryable": False,
            "should_rotate_credential": False,
        }
    return None


def _run_browser_login(*, open_browser=True):
    from .muse_code_login import main

    return main([], open_browser=open_browser)


def _auth_handler(action, args):
    if action != "add":
        return False
    try:
        target, _ = _login_cache_target()
        if target is None:
            raise ValueError("Muse Code cache must belong to the active Hermes profile.")
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if _run_browser_login(open_browser=not getattr(args, "no_browser", False)) != 0:
        raise SystemExit("Muse Code login failed.")
    return True


if _HERMES_AVAILABLE:
    # Intentional parity copy of the bundled `meta-ai` provider profile: the
    # wire quirks below (Responses API, reasoning_effort mapping, vision
    # limits) must stay in sync with it; do not "simplify" them away.
    # The effort clamp is vendored above (catalog rule 9 forbids importing
    # it); keep it in sync with agent/reasoning_effort.py too.
    class MuseCodeSubscriptionProfile(ProviderProfile):
        """Meta Model API via the Muse Code subscription."""

        # Filter non-chat families and older versions unavailable to Muse Code.
        # Compare Spark versions exactly so 1.1 cannot hide a future 1.10.
        _NON_CHAT_PREFIXES = (
            "sam-",
            "muse-image-",
            "muse-video-",
            "muse-voice-",
            "muse-realtime-voice-",
            "assetgen-",
        )
        _UNAVAILABLE_SPARK = frozenset({"muse-spark-1.0", "muse-spark-1.1"})

        def runtime_base_url(
            self, *, api_key: str, default: str, env_url: str
        ) -> str | None:
            """Start the adapter only when resolving an owned inference key."""
            owned, _ = self.resolve_api_key_secret()
            if not owned or not isinstance(api_key, str) or not hmac.compare_digest(api_key, owned):
                raise RuntimeError("Muse Code inference requires a profile-owned credential")
            return _adapter_base_url()

        def resolve_api_key_secret(self) -> tuple[str, str]:
            """Own even a miss; None would fall back to Hermes' shared credential pool."""
            home, _, _ = _credential_scope()
            if home is None:
                return "", "muse-code-sub"
            try:
                if _shared_cache_selected():
                    return _read_root_device_cache(home), "muse-code-root-device-cache"
            except (OSError, ValueError, RuntimeError, ImportError):
                return "", "muse-code-root-device-cache"
            explicit = _explicit_env_key()
            if explicit:
                return explicit, ENV_VAR
            return read_cached_key(), "muse-code-sub"

        def prepare_pool_entry(self, entry, api_key: str) -> str:
            """Reject legacy rows, including those inherited from the root pool."""
            return ""

        def seed_pool_credentials(self, *, suppressed_sources, explicitly_configured):
            """Do not seed the generic pool with a profile-owned subscription key."""
            return []

        def fetch_models(
            self,
            *,
            api_key: str | None = None,
            base_url: str | None = None,
            timeout: float = 8.0,
        ) -> list[str] | None:
            owned, _ = self.resolve_api_key_secret()
            if not owned:
                return None
            live = super().fetch_models(
                api_key=owned, base_url=DEFAULT_BASE_URL, timeout=timeout
            )
            if live is None:
                return None
            return list(
                dict.fromkeys(
                    m
                    for m in live
                    if isinstance(m, str)
                    and m
                    and m.isprintable()
                    and not any(c.isspace() for c in m)
                    and not m.startswith(self._NON_CHAT_PREFIXES)
                    and m.removesuffix("-contributor") not in self._UNAVAILABLE_SPARK
                )
            )

        def supported_reasoning_efforts(self, model):
            if model in _EMBER_CAPABILITIES:
                return _EMBER_EFFORTS
            if model in self.fallback_models or model in _SPARK_12_MODELS:
                return _META_WIRE_EFFORTS
            return None

        def build_api_kwargs_extras(
            self,
            *,
            reasoning_config: dict | None = None,
            supports_reasoning: bool = False,
            **context,
        ):
            rc = reasoning_config or {}
            effort = str(rc.get("effort") or "").strip().lower()
            ember_11 = context.get("model") == _EMBER_11
            supported = self.supported_reasoning_efforts(context.get("model")) or _META_WIRE_EFFORTS
            if rc.get("enabled") is False or effort == "none":
                mapped = "minimal"
            else:
                clamped = _clamp_effort(effort, supported)
                mapped = clamped if clamped in supported else ("max" if ember_11 else "medium")
            return {}, {"reasoning_effort": mapped}

    muse_code = MuseCodeSubscriptionProfile(
        name="muse-code",
        display_name="Muse Code (subscription)",
        description="Muse chat models billed to the local Muse Code monthly login",
        signup_url="https://github.com/TheStreamCode/hermes-muse-code#login-once",
        env_vars=(ENV_VAR,),
        secret_env_vars=(ENV_VAR,),
        base_url=DEFAULT_BASE_URL,  # Catalog discovery does not need the wire adapter.
        auth_type="api_key",
        auth_handler=_auth_handler,
        classify_api_error=_classify_client_restriction,
        # Responses API engages Muse prompt caching; same wire as meta-ai.
        api_mode="codex_responses",
        supports_vision=True,
        supports_vision_tool_messages=False,
        default_max_tokens=16384,
        # default_aux_model intentionally unset (= main model): the bundled
        # profile's contributor-tier default would silently opt background
        # compression into data training.
        # Static fallback mirroring the chat ids GET /v1/models returns on a
        # standard subscription. When the live catalog probe cannot run in a
        # process, the picker shows only these ids, so any subscription model
        # missing here is unselectable there; when the probe succeeds, Hermes
        # prepends this curated list ahead of the live results.
        # muse-wonder-full-1.0 (Power/Maximum tier) is excluded so the
        # fallback never advertises a model most subscribers cannot use.
        fallback_models=(
            "muse-wonder-1.0",
            "muse-wonder-1.0-contributor",
            "muse-spark-1.3",
            "muse-spark-1.3-contributor",
            "muse-ember-1.0",
            _EMBER_11,
        ),
        model_capabilities=_EMBER_CAPABILITIES,
    )

    register_provider(muse_code)
