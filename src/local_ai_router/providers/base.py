"""Contrato para futuros proveedores de IA y adaptador local desconectado."""

from __future__ import annotations

from abc import ABC, abstractmethod

from local_ai_router.models import RouteTarget


class RouteProvider(ABC):
    """Interfaz para conectar proveedores reales más adelante (OpenAI, Gemini, Ollama, etc.)."""

    @property
    @abstractmethod
    def status(self) -> str:
        """Descripción del estado de conexión del proveedor."""

    @abstractmethod
    def prepare_dispatch(self, context: str, target: RouteTarget) -> str:
        """Prepara o valida el envío hacia una ruta (sin side-effects externos en modo local)."""


class LocalDryRunProvider(RouteProvider):
    """Proveedor nulo 100% local: no realiza llamadas de red ni conecta APIs externas."""

    @property
    def status(self) -> str:
        return "disconnected (local-only)"

    def prepare_dispatch(self, context: str, target: RouteTarget) -> str:
        return f"local-dry-run://{target.route_id}/{target.profile}"
