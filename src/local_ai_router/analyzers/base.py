"""Contrato base para analizadores de contexto (Strategy Pattern)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from local_ai_router.models import ClassificationResult


class ContextAnalyzer(ABC):
    """Interfaz que debe implementar cualquier clasificador local o futuro modelo."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identificador legible del analizador."""

    @abstractmethod
    def analyze(self, context: str) -> ClassificationResult:
        """Analiza el contexto recibido y retorna una clasificación con prioridad."""
