"""Strict loader and validator for `config/memory.json`."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_ai_router.exceptions import ConfigError
from local_ai_router.models import Priority
from local_ai_router.paths import (
    find_repo_root,
    get_cache_root,
    get_data_root,
    get_default_config_path,
    load_default_json_resource,
)

REPO_ROOT = find_repo_root() or get_data_root()
DEFAULT_MEMORY_CONFIG_PATH = get_default_config_path("memory.json")


@dataclass(frozen=True)
class RollingSummaryConfig:
    enabled: bool = True
    trigger_overflow_turns: int = 2
    max_summary_chars: int = 900


@dataclass(frozen=True)
class MemoryConfig:
    version: str
    enabled: bool
    vault_dir: Path
    index_db_path: Path
    profile_file: str
    profile_max_tokens: int
    top_k: int
    min_relevance_score: float
    conflict_similarity_threshold: float
    graph_hops: int
    recency_half_life_days: int
    tier_token_budgets: dict[Priority, int]
    rolling_summary: RollingSummaryConfig
    source_path: str = "<in-memory>"


def _resolve_path(raw_path: str, base_dir: Path) -> Path:
    expanded = Path(raw_path).expanduser()
    if expanded.is_absolute():
        return expanded
    return (base_dir / expanded).resolve()


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"Field '{name}' must be a JSON object.")
    return value


def _require_int(data: dict[str, Any], name: str, default: int, *, min_value: int = 0) -> int:
    val = data.get(name, default)
    if isinstance(val, bool) or not isinstance(val, int) or val < min_value:
        raise ConfigError(f"Field '{name}' must be an integer >= {min_value}.")
    return val


def _require_float(
    data: dict[str, Any],
    name: str,
    default: float,
    *,
    min_value: float = 0.0,
    max_value: float = 1.0,
) -> float:
    val = data.get(name, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigError(f"Field '{name}' must be a number.")
    fval = float(val)
    if not (min_value <= fval <= max_value):
        raise ConfigError(f"Field '{name}' must be between {min_value} and {max_value}.")
    return fval


def load_memory_config_from_dict(
    raw: dict[str, Any],
    *,
    base_dir: Path = REPO_ROOT,
    source_path: str = "<in-memory>",
) -> MemoryConfig:
    """Validate and construct a MemoryConfig from a dictionary."""
    data = _require_dict(raw, "root")
    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError("Field 'enabled' must be a boolean.")

    vault_raw = data.get("vault_dir", "memory")
    if not isinstance(vault_raw, str) or not vault_raw.strip():
        raise ConfigError("Field 'vault_dir' must be a non-empty string.")

    db_raw = data.get("index_db_path", ".cache/memory_index.db")
    if not isinstance(db_raw, str) or not db_raw.strip():
        raise ConfigError("Field 'index_db_path' must be a non-empty string.")

    profile_file = data.get("profile_file", "profile.md")
    if not isinstance(profile_file, str) or not profile_file.strip():
        raise ConfigError("Field 'profile_file' must be a non-empty string.")

    budgets_raw = _require_dict(data.get("tier_token_budgets", {}), "tier_token_budgets")
    default_budgets = {
        Priority.LOW: 450,
        Priority.MEDIUM: 800,
        Priority.HIGH: 1200,
    }
    tier_budgets: dict[Priority, int] = {}
    for priority in Priority:
        tier_budgets[priority] = _require_int(
            budgets_raw,
            priority.value,
            default_budgets[priority],
            min_value=64,
        )

    rs_raw = _require_dict(data.get("rolling_summary", {}), "rolling_summary")
    rs_enabled = rs_raw.get("enabled", True)
    if not isinstance(rs_enabled, bool):
        raise ConfigError("Field 'rolling_summary.enabled' must be a boolean.")
    rolling = RollingSummaryConfig(
        enabled=rs_enabled,
        trigger_overflow_turns=_require_int(rs_raw, "trigger_overflow_turns", 2, min_value=1),
        max_summary_chars=_require_int(rs_raw, "max_summary_chars", 900, min_value=120),
    )

    return MemoryConfig(
        version=str(data.get("version", "1.0")),
        enabled=enabled,
        vault_dir=_resolve_path(vault_raw.strip(), base_dir),
        index_db_path=_resolve_path(db_raw.strip(), base_dir),
        profile_file=profile_file.strip(),
        profile_max_tokens=_require_int(data, "profile_max_tokens", 160, min_value=32),
        top_k=_require_int(data, "top_k", 3, min_value=1),
        min_relevance_score=_require_float(data, "min_relevance_score", 0.42),
        conflict_similarity_threshold=_require_float(data, "conflict_similarity_threshold", 0.78),
        graph_hops=_require_int(data, "graph_hops", 1, min_value=0),
        recency_half_life_days=_require_int(data, "recency_half_life_days", 90, min_value=1),
        tier_token_budgets=tier_budgets,
        rolling_summary=rolling,
        source_path=source_path,
    )


def load_memory_config(
    path: str | Path | None = None,
    *,
    vault_dir_override: str | Path | None = None,
) -> MemoryConfig:
    """Load and validate `memory.json` from disk or packaged defaults with optional vault_dir override."""
    if path is None:
        raw, source_path = load_default_json_resource("memory.json")
    else:
        target = Path(path)
        if not target.is_file():
            raise ConfigError(f"Memory configuration file not found: {target}")
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON in '{target}': {exc}") from exc
        except OSError as exc:
            raise ConfigError(f"Failed to read '{target}': {exc}") from exc
        source_path = str(target)

    base_root = find_repo_root() or get_data_root()
    raw = dict(raw)
    if vault_dir_override is not None:
        raw["vault_dir"] = str(vault_dir_override)

    # When running from an installed wheel outside a repo, keep default `.cache/...` inside user cache root
    if find_repo_root() is None:
        raw_db = str(raw.get("index_db_path", ".cache/memory_index.db")).strip()
        if raw_db.startswith(".cache/"):
            raw["index_db_path"] = str(get_cache_root() / raw_db[len(".cache/") :])

    default_vault = (base_root / "memory").resolve()
    configured_vault = _resolve_path(str(raw.get("vault_dir", "memory")).strip(), base_root)
    if configured_vault != default_vault:
        base_db = _resolve_path(str(raw.get("index_db_path", ".cache/memory_index.db")).strip(), base_root)
        vault_hash = hashlib.sha256(str(configured_vault).encode("utf-8")).hexdigest()[:12]
        if not base_db.stem.endswith(f"_{vault_hash}"):
            raw["index_db_path"] = str(base_db.with_name(f"{base_db.stem}_{vault_hash}{base_db.suffix}"))

    return load_memory_config_from_dict(raw, base_dir=base_root, source_path=source_path)
