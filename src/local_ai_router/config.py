"""Strict loader and validator for router JSON configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_ai_router.exceptions import ConfigError
from local_ai_router.models import Priority, RouteTarget
from local_ai_router.paths import get_default_config_path, load_default_json_resource

DEFAULT_CONFIG_PATH = get_default_config_path("rules.json")


@dataclass(frozen=True)
class Thresholds:
    medium_min: int
    high_min: int


@dataclass(frozen=True)
class StructuralWeights:
    medium_length_chars: int
    medium_length_points: int
    long_length_chars: int
    long_length_points: int
    multi_question_min: int
    multi_question_points: int
    multi_step_min: int
    multi_step_points: int
    code_block_points: int
    stack_trace_points: int
    structured_data_points: int
    error_code_points: int = 22
    quantitative_points: int = 24
    deductive_points: int = 30


@dataclass(frozen=True)
class RuleGroup:
    weight: int
    max_contribution: int
    terms: tuple[str, ...]


@dataclass(frozen=True)
class RouterConfig:
    version: str
    max_input_chars: int
    thresholds: Thresholds
    structural_weights: StructuralWeights
    low_signals: RuleGroup
    medium_signals: RuleGroup
    high_signals: RuleGroup
    urgency_signals: RuleGroup
    routes: dict[Priority, RouteTarget]
    source_path: str = "<in-memory>"


def _require_dict(data: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ConfigError(f"Field '{field_name}' must be a JSON object.")
    return data


def _require_int(data: dict[str, Any], field_name: str, *, min_value: int | None = None) -> int:
    value = data.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Field '{field_name}' must be an integer.")
    if min_value is not None and value < min_value:
        raise ConfigError(f"Field '{field_name}' must be >= {min_value}.")
    return value


def _optional_int(
    data: dict[str, Any],
    field_name: str,
    default: int,
    *,
    min_value: int | None = None,
) -> int:
    if field_name not in data:
        return default
    return _require_int(data, field_name, min_value=min_value)


def _parse_rule_group(rules_data: dict[str, Any], name: str, *, allow_negative: bool = False) -> RuleGroup:
    raw = _require_dict(rules_data.get(name), f"rules.{name}")
    weight = _require_int(raw, "weight")
    max_contribution = _require_int(raw, "max_contribution")

    if not allow_negative and (weight < 0 or max_contribution < 0):
        raise ConfigError(f"'{name}' does not allow negative weights.")
    if allow_negative and (weight > 0 or max_contribution > 0):
        raise ConfigError(f"'{name}' must use weights <= 0.")

    raw_terms = raw.get("terms")
    if not isinstance(raw_terms, list) or not all(isinstance(t, str) and t.strip() for t in raw_terms):
        raise ConfigError(f"'rules.{name}.terms' must be a list of non-empty strings.")

    return RuleGroup(
        weight=weight,
        max_contribution=max_contribution,
        terms=tuple(t.strip() for t in raw_terms),
    )


def _parse_routes(raw_routes: Any) -> dict[Priority, RouteTarget]:
    routes_dict = _require_dict(raw_routes, "routes")
    parsed: dict[Priority, RouteTarget] = {}
    for priority in Priority:
        entry = _require_dict(routes_dict.get(priority.value), f"routes.{priority.value}")
        route_id = entry.get("route_id")
        profile = entry.get("profile")
        description = entry.get("description")
        if not all(isinstance(v, str) and v.strip() for v in (route_id, profile, description)):
            raise ConfigError(
                f"Route '{priority.value}' must define valid 'route_id', 'profile', and 'description'."
            )
        parsed[priority] = RouteTarget(
            route_id=route_id.strip(),
            profile=profile.strip(),
            description=description.strip(),
        )
    return parsed


def load_config_from_dict(raw: dict[str, Any], source_path: str = "<in-memory>") -> RouterConfig:
    """Build and validate a RouterConfig instance from a dictionary."""
    data = _require_dict(raw, "root")
    version = str(data.get("version", "1.0"))
    max_input_chars = _require_int(data, "max_input_chars", min_value=100)

    thresholds_raw = _require_dict(data.get("thresholds"), "thresholds")
    medium_min = _require_int(thresholds_raw, "medium_min", min_value=1)
    high_min = _require_int(thresholds_raw, "high_min", min_value=2)
    if not (0 < medium_min < high_min <= 100):
        raise ConfigError(
            "Thresholds must satisfy: 0 < thresholds.medium_min < thresholds.high_min <= 100."
        )

    sw_raw = _require_dict(data.get("structural_weights"), "structural_weights")
    structural = StructuralWeights(
        medium_length_chars=_require_int(sw_raw, "medium_length_chars", min_value=1),
        medium_length_points=_require_int(sw_raw, "medium_length_points", min_value=0),
        long_length_chars=_require_int(sw_raw, "long_length_chars", min_value=2),
        long_length_points=_require_int(sw_raw, "long_length_points", min_value=0),
        multi_question_min=_require_int(sw_raw, "multi_question_min", min_value=1),
        multi_question_points=_require_int(sw_raw, "multi_question_points", min_value=0),
        multi_step_min=_require_int(sw_raw, "multi_step_min", min_value=1),
        multi_step_points=_require_int(sw_raw, "multi_step_points", min_value=0),
        code_block_points=_require_int(sw_raw, "code_block_points", min_value=0),
        stack_trace_points=_require_int(sw_raw, "stack_trace_points", min_value=0),
        structured_data_points=_require_int(sw_raw, "structured_data_points", min_value=0),
        error_code_points=_optional_int(sw_raw, "error_code_points", 22, min_value=0),
        quantitative_points=_optional_int(sw_raw, "quantitative_points", 24, min_value=0),
        deductive_points=_optional_int(sw_raw, "deductive_points", 30, min_value=0),
    )
    if structural.long_length_chars <= structural.medium_length_chars:
        raise ConfigError("structural_weights.long_length_chars must be greater than medium_length_chars.")

    rules_raw = _require_dict(data.get("rules"), "rules")
    return RouterConfig(
        version=version,
        max_input_chars=max_input_chars,
        thresholds=Thresholds(medium_min=medium_min, high_min=high_min),
        structural_weights=structural,
        low_signals=_parse_rule_group(rules_raw, "low_signals", allow_negative=True),
        medium_signals=_parse_rule_group(rules_raw, "medium_signals"),
        high_signals=_parse_rule_group(rules_raw, "high_signals"),
        urgency_signals=_parse_rule_group(rules_raw, "urgency_signals"),
        routes=_parse_routes(data.get("routes")),
        source_path=source_path,
    )


def load_config(path: str | Path | None = None) -> RouterConfig:
    """Load and validate JSON router configuration from disk or packaged defaults."""
    if path is None:
        raw, source = load_default_json_resource("rules.json")
        return load_config_from_dict(raw, source_path=source)

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in '{config_path}': {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Failed to read '{config_path}': {exc}") from exc

    return load_config_from_dict(raw, source_path=str(config_path))
