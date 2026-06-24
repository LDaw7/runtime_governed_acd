"""Small helpers for auditing YAML configuration contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping for config-audit use."""

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config root must be a mapping: {source}")
    return data


def require_keys(config: dict[str, Any], keys: Iterable[str]) -> list[str]:
    """Return required keys that are absent from ``config``."""

    return [key for key in keys if key not in config]


def warn_unknown_keys(config: dict[str, Any], allowed_keys: Iterable[str]) -> list[str]:
    """Return keys that are not in the allowed-key set."""

    allowed = set(allowed_keys)
    return sorted(str(key) for key in config if key not in allowed)


def validate_output_dir(config: dict[str, Any]) -> list[str]:
    """Return output-dir validation warnings/errors for simple config contracts."""

    output_dir = config.get("output_dir")
    if output_dir in (None, ""):
        return ["output_dir missing"]
    if not isinstance(output_dir, (str, Path)):
        return ["output_dir must be a string path"]
    path = Path(output_dir)
    if path == Path("."):
        return ["output_dir must not be project root"]
    if any(part == ".." for part in path.parts):
        return ["output_dir must not contain path traversal"]
    return []


def config_audit_summary(
    config: dict[str, Any],
    required_keys: Iterable[str],
    allowed_keys: Iterable[str],
) -> dict[str, Any]:
    """Return a compact config contract summary without mutating the config."""

    missing = require_keys(config, required_keys)
    unknown = warn_unknown_keys(config, allowed_keys)
    output_dir_errors = validate_output_dir(config) if "output_dir" in set(allowed_keys) else []
    return {
        "valid": not missing and not output_dir_errors,
        "missing_required_keys": missing,
        "unknown_keys": unknown,
        "output_dir_errors": output_dir_errors,
    }

