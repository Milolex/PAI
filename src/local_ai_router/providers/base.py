"""Provider contract for AI backends and disconnected local dry-run adapter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Sequence

from local_ai_router.models import ChatMessage, ProviderResponse, RouteTarget, RoutingDecision

TokenCallback = Callable[[str], None]


class RouteProvider(ABC):
    """Interface for plugging local or external AI backends (Ollama, Gemini, OpenAI, etc.)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier of the provider."""

    @property
    @abstractmethod
    def status(self) -> str:
        """Human-readable connection status of the provider."""

    def is_available(self) -> bool:
        """Check whether the provider backend is reachable."""
        return True

    @abstractmethod
    def prepare_dispatch(self, context: str, target: RouteTarget) -> str:
        """Prepare or validate routing dispatch (no external side-effects in local-only mode)."""

    @abstractmethod
    def generate(
        self,
        context: str,
        decision: RoutingDecision,
        *,
        history: Sequence[ChatMessage] | None = None,
        memory_context: str | None = None,
        on_token: TokenCallback | None = None,
    ) -> ProviderResponse:
        """Generate a response for the routed context (with optional history, memory, and streaming)."""


class LocalDryRunProvider(RouteProvider):
    """100% local no-op provider: makes no network calls and connects to no AI backend."""

    @property
    def name(self) -> str:
        return "dry-run"

    @property
    def status(self) -> str:
        return "disconnected (local-only)"

    def prepare_dispatch(self, context: str, target: RouteTarget) -> str:
        return f"local-dry-run://{target.route_id}/{target.profile}"

    def generate(
        self,
        context: str,
        decision: RoutingDecision,
        *,
        history: Sequence[ChatMessage] | None = None,
        memory_context: str | None = None,
        on_token: TokenCallback | None = None,
    ) -> ProviderResponse:
        return ProviderResponse(
            content="",
            model="none",
            provider_name=self.name,
            elapsed_ms=0.0,
            skipped=True,
        )
