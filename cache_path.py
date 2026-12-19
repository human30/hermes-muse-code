"""Common device cache location for plugin lookup and standalone login."""
from pathlib import Path

CREDENTIALS_FILENAME = "muse-code-sub.json"
CREDENTIALS_ENV_VAR = "MUSE_CODE_SUB_CREDENTIALS"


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
