"""Provider contract for future AI backends and disconnected local dry-run adapter."""

from __future__ import annotations

from abc import ABC, abstractmethod

from local_ai_router.models import RouteTarget


class RouteProvider(ABC):
    """Interface for plugging real AI providers later (Ollama, Gemini, OpenAI, Anthropic, etc.)."""

    @property
    @abstractmethod
    def status(self) -> str:
        """Human-readable connection status of the provider."""

    @abstractmethod
    def prepare_dispatch(self, context: str, target: RouteTarget) -> str:
        """Prepare or validate routing dispatch (no external side-effects in local-only mode)."""


class LocalDryRunProvider(RouteProvider):
    """100% local no-op provider: makes no network calls and connects to no external APIs."""

    @property
    def status(self) -> str:
        return "disconnected (local-only)"

    def prepare_dispatch(self, context: str, target: RouteTarget) -> str:
        return f"local-dry-run://{target.route_id}/{target.profile}"
