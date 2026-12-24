"""Common device cache location for plugin lookup and standalone login."""
import os
import sys
from pathlib import Path

CREDENTIALS_FILENAME = "muse-code-sub.json"
CREDENTIALS_ENV_VAR = "MUSE_CODE_SUB_CREDENTIALS"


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


def resolve_cache_path(home, override=None, *, confined=False):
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
