"""Portable path and packaged-default resource resolution for both repo checkouts and installed wheels."""

from __future__ import annotations

import json
import os
from importlib import resources
from pathlib import Path
from typing import Any

from local_ai_router.exceptions import ConfigError


def find_repo_root() -> Path | None:
    """Return the repository root when running from a source checkout, else None (installed wheel)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() and (candidate / "config").is_dir():
        return candidate
    return None


def get_data_root() -> Path:
    """Return the writable base directory for user memory vaults and learned examples."""
    env_home = os.environ.get("PAI_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()

    repo = find_repo_root()
    if repo is not None:
        return repo

    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return (base / "pai").resolve()


def get_cache_root() -> Path:
    """Return the writable cache directory for ONNX models, SQLite indexes, and review queues."""
    env_cache = os.environ.get("PAI_CACHE_DIR", "").strip()
    if env_cache:
        return Path(env_cache).expanduser().resolve()

    repo = find_repo_root()
    if repo is not None:
        return repo / ".cache"

    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache).expanduser() if xdg_cache else (Path.home() / ".cache")
    return (base / "pai").resolve()


def get_default_config_path(filename: str) -> Path:
    """Return the preferred repo config path if in a checkout, else the packaged resource path."""
    repo = find_repo_root()
    if repo is not None:
        return repo / "config" / filename
    return Path(__file__).resolve().parent / "defaults" / filename


def load_default_json_resource(filename: str) -> tuple[dict[str, Any], str]:
    """Load a default JSON config from repo `config/` (if checkout) or packaged `defaults/`."""
    repo = find_repo_root()
    if repo is not None:
        repo_file = repo / "config" / filename
        if repo_file.is_file():
            try:
                return json.loads(repo_file.read_text(encoding="utf-8")), str(repo_file)
            except (json.JSONDecodeError, OSError) as exc:
                raise ConfigError(f"Failed to load '{repo_file}': {exc}") from exc

    try:
        pkg_file = resources.files("local_ai_router.defaults").joinpath(filename)
        raw_text = pkg_file.read_text(encoding="utf-8")
        return json.loads(raw_text), f"package://local_ai_router/defaults/{filename}"
    except (FileNotFoundError, ModuleNotFoundError, json.JSONDecodeError, OSError) as exc:
        raise ConfigError(f"Packaged default configuration '{filename}' could not be loaded: {exc}") from exc
