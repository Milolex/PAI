"""100% local Ollama HTTP provider (stdlib-only, streaming, RAM-aware fallback)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

from local_ai_router.exceptions import ProviderError
from local_ai_router.models import ChatMessage, Priority, ProviderResponse, RouteTarget, RoutingDecision
from local_ai_router.providers.base import RouteProvider, TokenCallback
from local_ai_router.providers.config import (
    OllamaConfig,
    OllamaTierConfig,
    _is_loopback_host,
    load_providers_config,
)
from local_ai_router.providers.context import ContextAssembler, TokenCounter, sanitize_memory_context

UrlOpenFn = Callable[..., Any]

_HEAVY_MODEL_SIZE_RE = re.compile(r":(?:[7-9]|[1-9]\d)b(?:\b|-)", flags=re.IGNORECASE)


def _is_heavy_model(model_name: str) -> bool:
    """Return True for >= 7B models where background summarization should fall back to extractive."""
    return bool(_HEAVY_MODEL_SIZE_RE.search(model_name.strip()))


class _LocalSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent HTTP redirects from escaping loopback when allow_remote_host is False."""

    def __init__(self, *, allow_remote_host: bool) -> None:
        super().__init__()
        self._allow_remote_host = allow_remote_host

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urlparse(newurl)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ProviderError(f"Refusing invalid HTTP redirect target '{newurl}'.")
        if not self._allow_remote_host and not _is_loopback_host(parsed.hostname):
            raise ProviderError(
                f"Refusing HTTP {code} redirect to non-loopback host '{parsed.hostname}' in local-only mode."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_safe_urlopen(urlopen_fn: UrlOpenFn | None, *, allow_remote_host: bool) -> UrlOpenFn:
    """Ensure urllib OpenerDirector transports enforce the local-only redirect policy."""
    safe_redirect = _LocalSafeRedirectHandler(allow_remote_host=allow_remote_host)
    if urlopen_fn is None:
        return urllib.request.build_opener(safe_redirect).open

    owner = getattr(urlopen_fn, "__self__", None)
    if isinstance(owner, urllib.request.OpenerDirector):
        opener = urllib.request.OpenerDirector()
        for handler in owner.handlers:
            if isinstance(handler, urllib.request.HTTPRedirectHandler):
                continue
            opener.add_handler(handler)
        opener.add_handler(safe_redirect)
        return opener.open

    return urlopen_fn


def _normalize_model_name(name: str) -> str:
    cleaned = name.strip().lower()
    if ":" not in cleaned:
        return f"{cleaned}:latest"
    return cleaned


class OllamaProvider(RouteProvider):
    """Local Ollama provider connecting to `http://127.0.0.1:11434` with zero external deps."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        *,
        urlopen_fn: UrlOpenFn | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self._config = config or load_providers_config().ollama
        self._urlopen: UrlOpenFn = _build_safe_urlopen(
            urlopen_fn,
            allow_remote_host=self._config.allow_remote_host,
        )
        self._assembler = ContextAssembler(token_counter=token_counter)
        self._last_loaded_model: str | None = None

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def config(self) -> OllamaConfig:
        return self._config

    @property
    def status(self) -> str:
        enabled_tiers = [p.name for p, tier in self._config.tiers.items() if tier.enabled]
        tiers_str = ",".join(enabled_tiers) if enabled_tiers else "none"
        return f"local-ollama ({self._config.base_url} | enabled: {tiers_str})"

    def list_installed_models(self, *, timeout: float = 2.0) -> list[str]:
        """Query local Ollama `/api/tags` to discover installed models."""
        url = f"{self._config.base_url}/api/tags"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except ProviderError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise ProviderError(
                f"Local Ollama server is not reachable at {self._config.base_url}. "
                "Start Ollama first (or use `--provider dry-run`)."
            ) from exc

        models = payload.get("models", [])
        if not isinstance(models, list):
            return []
        return [
            str(entry["name"]).strip()
            for entry in models
            if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        ]

    def is_available(self) -> bool:
        try:
            self.list_installed_models(timeout=2.0)
            return True
        except ProviderError:
            return False

    def prepare_dispatch(self, context: str, target: RouteTarget) -> str:
        return f"ollama://{self._config.base_url}/{target.route_id}"

    def _resolve_model(self, tier: OllamaTierConfig, installed: list[str]) -> tuple[str, bool]:
        installed_norm = {_normalize_model_name(m): m for m in installed}

        primary_norm = _normalize_model_name(tier.model)
        if primary_norm in installed_norm:
            return installed_norm[primary_norm], False

        for fallback in tier.fallback_models:
            fb_norm = _normalize_model_name(fallback)
            if fb_norm in installed_norm:
                return installed_norm[fb_norm], True

        candidates = ", ".join((tier.model, *tier.fallback_models))
        raise ProviderError(
            f"None of the configured models ({candidates}) are installed in local Ollama. "
            f"Install the primary model with: `ollama pull {tier.model}`"
        )

    def generate(
        self,
        context: str,
        decision: RoutingDecision,
        *,
        history: Sequence[ChatMessage] | None = None,
        memory_context: str | None = None,
        on_token: TokenCallback | None = None,
    ) -> ProviderResponse:
        tier = self._config.tiers[decision.priority]
        if not tier.enabled:
            return ProviderResponse(
                content=(
                    f"[{decision.priority.value} generation is not enabled yet in providers.json "
                    f"(planned model: {tier.model}). Enable it in config/providers.json when ready.]"
                ),
                model=tier.model,
                provider_name="ollama (tier-disabled)",
                elapsed_ms=0.0,
                skipped=True,
            )

        installed = self.list_installed_models(timeout=3.0)
        selected_model, used_fallback = self._resolve_model(tier, installed)

        # Unified global context budget: guarantees system + user + delimited memory + history
        # fit inside `num_ctx - max_tokens` without silent truncation by Ollama.
        assembled = self._assembler.assemble(
            system_prompt=tier.system_prompt,
            user_prompt=context,
            num_ctx=tier.num_ctx,
            max_tokens=tier.max_tokens,
            history=history,
            max_history_turns=self._config.max_history_turns,
            memory_context=memory_context,
        )
        messages = list(assembled.messages)

        stream_enabled = on_token is not None
        body = {
            "model": selected_model,
            "stream": stream_enabled,
            "keep_alive": tier.keep_alive,
            "messages": messages,
            "options": {
                "temperature": tier.temperature,
                "num_ctx": tier.num_ctx,
                "num_predict": tier.max_tokens,
            },
        }

        url = f"{self._config.base_url}/api/chat"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start_time = time.perf_counter()
        chunks: list[str] = []
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        done_reason: str | None = None
        received_done = False

        try:
            with self._urlopen(req, timeout=self._config.timeout_seconds) as resp:
                if stream_enabled:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8").strip()
                        if not line:
                            continue
                        event = json.loads(line)
                        if event.get("error"):
                            raise ProviderError(f"Ollama error: {event['error']}")
                        msg = event.get("message") or {}
                        token = msg.get("content", "")
                        if token:
                            chunks.append(token)
                            if on_token is not None:
                                on_token(token)
                        if event.get("done") is True:
                            received_done = True
                            if isinstance(event.get("prompt_eval_count"), int):
                                prompt_tokens = event["prompt_eval_count"]
                            if isinstance(event.get("eval_count"), int):
                                completion_tokens = event["eval_count"]
                            if isinstance(event.get("done_reason"), str) and event["done_reason"].strip():
                                done_reason = event["done_reason"].strip()
                            break
                    if not received_done:
                        raise ProviderError(
                            f"Local Ollama stream ({selected_model}) ended before completion (`done: true` missing)."
                        )
                else:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if payload.get("error"):
                        raise ProviderError(f"Ollama error: {payload['error']}")
                    if payload.get("done") is not True:
                        raise ProviderError(
                            f"Local Ollama response ({selected_model}) returned incomplete payload (`done: true` missing)."
                        )
                    msg = payload.get("message") or {}
                    content = str(msg.get("content", ""))
                    chunks.append(content)
                    if isinstance(payload.get("prompt_eval_count"), int):
                        prompt_tokens = payload["prompt_eval_count"]
                    if isinstance(payload.get("eval_count"), int):
                        completion_tokens = payload["eval_count"]
                    if isinstance(payload.get("done_reason"), str) and payload["done_reason"].strip():
                        done_reason = payload["done_reason"].strip()
        except ProviderError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise ProviderError(
                f"Failed to generate response from local Ollama ({selected_model}): {exc}"
            ) from exc

        self._last_loaded_model = selected_model
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return ProviderResponse(
            content="".join(chunks).strip(),
            model=selected_model,
            provider_name=self.name,
            elapsed_ms=elapsed_ms,
            used_fallback=used_fallback,
            skipped=False,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            done_reason=done_reason,
            context_budget=assembled.to_dict(),
        )

    def summarize_turns(
        self,
        previous_summary: str,
        messages: Sequence[ChatMessage],
    ) -> str:
        """Condense overflowed conversation turns without loading a second concurrent model in RAM."""
        if not messages:
            return ""

        tier = self._config.tiers[Priority.LOW]
        selected_model: str | None = None
        keep_alive = self._config.default_keep_alive

        if self._config.single_resident_model and self._last_loaded_model is not None:
            # 8 GB RAM guardrail: never load a second model alongside an active session model.
            # If the resident model is heavy (>=7B), return "" so SessionMemory uses zero-RAM extractive fallback.
            if _is_heavy_model(self._last_loaded_model):
                return ""
            selected_model = self._last_loaded_model
        else:
            if not tier.enabled:
                return ""
            installed = self.list_installed_models(timeout=2.0)
            selected_model, _ = self._resolve_model(tier, installed)
            keep_alive = tier.keep_alive

        transcript_lines = [
            f"{'User' if m.role == 'user' else 'PAI'}: {m.content.strip()}"
            for m in messages
            if m.content.strip()
        ]
        prompt_parts: list[str] = []
        if previous_summary.strip():
            prompt_parts.append(f"Existing summary:\n{previous_summary.strip()}")
        prompt_parts.append("New conversation turns to merge:\n" + "\n".join(transcript_lines))
        prompt_parts.append(
            "Produce a concise bullet-point summary (max 5 bullets) preserving key facts, "
            "decisions, user preferences, and technical names. Reply in the same language as the conversation."
        )

        assembled = self._assembler.assemble(
            system_prompt="You condense conversation history into crisp factual bullets. Never invent details.",
            user_prompt="\n\n".join(prompt_parts),
            num_ctx=2048,
            max_tokens=220,
        )

        body = {
            "model": selected_model,
            "stream": False,
            "keep_alive": keep_alive,
            "messages": list(assembled.messages),
            "options": {
                "temperature": 0.1,
                "num_ctx": 2048,
                "num_predict": 220,
            },
        }

        url = f"{self._config.base_url}/api/chat"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._urlopen(req, timeout=min(30, self._config.timeout_seconds)) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if payload.get("done") is not True:
            return ""
        msg = payload.get("message") or {}
        return str(msg.get("content", "")).strip()
