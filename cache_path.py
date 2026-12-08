"""Common device cache location for plugin lookup and standalone login."""
from pathlib import Path

CREDENTIALS_FILENAME = "muse-code-sub.json"
CREDENTIALS_ENV_VAR = "MUSE_CODE_SUB_CREDENTIALS"


def resolve_cache_path(home, override=None, *, confined=False):
    if home is None:
        return None
    home = Path(home).expanduser().absolute()
    requested = Path(str(override or CREDENTIALS_FILENAME)).expanduser()
    candidate = requested if requested.is_absolute() else home / requested
    if confined and not candidate.resolve().is_relative_to(home.resolve()):
        return None
    return str(candidate)
