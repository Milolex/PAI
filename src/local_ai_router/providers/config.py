"""Strict loader and validator for `config/providers.json`."""

from __future__ import annotations

import ipaddress
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from local_ai_router.exceptions import ConfigError
from local_ai_router.models import Priority
from local_ai_router.paths import get_default_config_path, load_default_json_resource

DEFAULT_PROVIDERS_CONFIG_PATH = get_default_config_path("providers.json")


@dataclass(frozen=True)
class OllamaTierConfig:
    enabled: bool
    model: str
    fallback_models: tuple[str, ...]
    keep_alive: str
    temperature: float
    num_ctx: int
    max_tokens: int
    system_prompt: str


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    timeout_seconds: int
    default_keep_alive: str
    tiers: dict[Priority, OllamaTierConfig]
    max_history_turns: int = 6
    allow_remote_host: bool = False
    single_resident_model: bool = True


@dataclass(frozen=True)
class ProvidersConfig:
    version: str
    default_provider: str
    ollama: OllamaConfig
    source_path: str = "<in-memory>"


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"Field '{name}' must be a JSON object.")
    return value


def _require_str(data: dict[str, Any], name: str) -> str:
    value = data.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Field '{name}' must be a non-empty string.")
    return value.strip()


def _parse_tier(raw: Any, priority: Priority, default_keep_alive: str) -> OllamaTierConfig:
    data = _require_dict(raw, f"ollama.tiers.{priority.value}")
    enabled = data.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError(f"'ollama.tiers.{priority.value}.enabled' must be a boolean.")

    model = _require_str(data, "model")
    raw_fallbacks = data.get("fallback_models", [])
    if not isinstance(raw_fallbacks, list) or not all(
        isinstance(m, str) and m.strip() for m in raw_fallbacks
    ):
        raise ConfigError(
            f"'ollama.tiers.{priority.value}.fallback_models' must be a list of non-empty strings."
        )

    keep_alive = str(data.get("keep_alive", default_keep_alive)).strip() or default_keep_alive

    temperature = data.get("temperature", 0.2)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not (0.0 <= float(temperature) <= 2.0):
        raise ConfigError(f"'ollama.tiers.{priority.value}.temperature' must be between 0.0 and 2.0.")

    num_ctx = data.get("num_ctx", 2048)
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx < 256:
        raise ConfigError(f"'ollama.tiers.{priority.value}.num_ctx' must be an integer >= 256.")

    max_tokens = data.get("max_tokens", 512)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 16:
        raise ConfigError(f"'ollama.tiers.{priority.value}.max_tokens' must be an integer >= 16.")
    if num_ctx - max_tokens < 96:
        raise ConfigError(
            f"'ollama.tiers.{priority.value}.num_ctx' ({num_ctx}) must exceed "
            f"'max_tokens' ({max_tokens}) by at least 96 tokens."
        )

    system_prompt = _require_str(data, "system_prompt")

    return OllamaTierConfig(
        enabled=enabled,
        model=model,
        fallback_models=tuple(m.strip() for m in raw_fallbacks),
        keep_alive=keep_alive,
        temperature=float(temperature),
        num_ctx=num_ctx,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
    )


def _is_loopback_host(hostname: str) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def load_providers_config_from_dict(
    raw: dict[str, Any],
    source_path: str = "<in-memory>",
) -> ProvidersConfig:
    """Validate and construct a ProvidersConfig from a dictionary."""
    data = _require_dict(raw, "root")
    version = str(data.get("version", "1.0"))
    default_provider = str(data.get("default_provider", "dry-run")).strip().lower()
    if default_provider not in {"dry-run", "ollama"}:
        raise ConfigError("Field 'default_provider' must be 'dry-run' or 'ollama'.")

    ollama_raw = _require_dict(data.get("ollama"), "ollama")
    base_url = _require_str(ollama_raw, "base_url").rstrip("/")
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ConfigError("Field 'ollama.base_url' must be a valid http:// or https:// URL.")

    allow_remote_host = ollama_raw.get("allow_remote_host", False)
    if not isinstance(allow_remote_host, bool):
        raise ConfigError("Field 'ollama.allow_remote_host' must be a boolean.")
    if not allow_remote_host and not _is_loopback_host(parsed.hostname):
        raise ConfigError(
            f"Refusing non-loopback Ollama host '{parsed.hostname}' in local-only mode. "
            "Use 127.0.0.1/localhost or explicitly set `ollama.allow_remote_host: true`."
        )

    single_resident_model = ollama_raw.get("single_resident_model", True)
    if not isinstance(single_resident_model, bool):
        raise ConfigError("Field 'ollama.single_resident_model' must be a boolean.")

    timeout_seconds = ollama_raw.get("timeout_seconds", 90)
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or timeout_seconds < 1:
        raise ConfigError("Field 'ollama.timeout_seconds' must be an integer >= 1.")

    default_keep_alive = str(ollama_raw.get("default_keep_alive", "2m")).strip() or "2m"
    max_history_turns = ollama_raw.get("max_history_turns", 6)
    if isinstance(max_history_turns, bool) or not isinstance(max_history_turns, int) or max_history_turns < 0:
        raise ConfigError("Field 'ollama.max_history_turns' must be an integer >= 0.")

    tiers_raw = _require_dict(ollama_raw.get("tiers"), "ollama.tiers")
    tiers: dict[Priority, OllamaTierConfig] = {}
    for priority in Priority:
        tiers[priority] = _parse_tier(tiers_raw.get(priority.value), priority, default_keep_alive)

    return ProvidersConfig(
        version=version,
        default_provider=default_provider,
        ollama=OllamaConfig(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            default_keep_alive=default_keep_alive,
            tiers=tiers,
            max_history_turns=max_history_turns,
            allow_remote_host=allow_remote_host,
            single_resident_model=single_resident_model,
        ),
        source_path=source_path,
    )


def load_providers_config(path: str | Path | None = None) -> ProvidersConfig:
    """Load and validate `providers.json` from disk or packaged defaults."""
    if path is None:
        raw, source = load_default_json_resource("providers.json")
        return load_providers_config_from_dict(raw, source_path=source)

    target = Path(path)
    if not target.is_file():
        raise ConfigError(f"Providers configuration file not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in '{target}': {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Failed to read '{target}': {exc}") from exc
    return load_providers_config_from_dict(raw, source_path=str(target))
