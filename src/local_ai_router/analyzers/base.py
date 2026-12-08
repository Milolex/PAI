"""Base contract for context analyzers (Strategy Pattern)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from local_ai_router.models import ClassificationResult


class ContextAnalyzer(ABC):
    """Interface implemented by any local classifier or future model-based analyzer."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of the analyzer."""

    @abstractmethod
    def analyze(self, context: str) -> ClassificationResult:
        """Analyze the given context and return a priority classification result."""
