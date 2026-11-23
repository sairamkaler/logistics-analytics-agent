"""Load MCP server specs from YAML and resolve their auth tokens."""
import os
from pathlib import Path

import yaml
from dotenv import dotenv_values, find_dotenv

from .models import ServerSpec


def load_server_specs(path: Path) -> list[ServerSpec]:
    """Load and check the server list from a YAML file.

    Args:
        path: YAML file with a top-level `servers` list.

    Returns:
        One ServerSpec per entry, in file order.

    Raises:
        ValueError: If two servers share a name or no servers are defined.
    """
    raw = yaml.safe_load(Path(path).read_text()) or {}
    specs = [ServerSpec(**entry) for entry in raw.get("servers", [])]
    names = [s.name for s in specs]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate server names in {path}")
    if not specs:
        raise ValueError(f"No servers defined in {path}")
    return specs


def resolve_token(env_name: str | None) -> str | None:
    """Return the token stored in the variable `env_name`, or None.

    Look in the process environment first, then the nearest .env file.

    Args:
        env_name: Name of the variable that holds the token. None or empty means no auth.

    Returns:
        The token, or None if the name is unset or the value is empty.
    """
    if not env_name:
        return None
    if value := os.environ.get(env_name):
        return value
    dotenv_path = find_dotenv(usecwd=True)
    return (dotenv_values(dotenv_path).get(env_name) or None) if dotenv_path else None
