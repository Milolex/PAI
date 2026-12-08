"""Modelos de dominio inmutables del enrutador local."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Priority(str, Enum):
    """Niveles de prioridad soportados por el enrutador."""

    LOW = "BAJA PRIORIDAD"
    MEDIUM = "MEDIANA PRIORIDAD"
    HIGH = "ALTA PRIORIDAD"


@dataclass(frozen=True)
class Signal:
    """Evidencia individual detectada durante el análisis del contexto."""

    name: str
    category: str
    score: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "score": self.score,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ClassificationResult:
    """Resultado completo del analizador local."""

    priority: Priority
    score: int
    raw_score: int
    confidence: float
    analyzer_name: str
    elapsed_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)
    signals: tuple[Signal, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "priority": self.priority.value,
            "score": self.score,
            "raw_score": self.raw_score,
            "confidence": round(self.confidence, 3),
            "analyzer": self.analyzer_name,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "metrics": dict(self.metrics),
            "signals": [signal.to_dict() for signal in self.signals],
        }


@dataclass(frozen=True)
class RouteTarget:
    """Destino configurado para una prioridad (sin proveedor externo conectado)."""

    route_id: str
    profile: str
    description: str

    def to_dict(self) -> dict[str, str]:
        return {
            "route_id": self.route_id,
            "profile": self.profile,
            "description": self.description,
        }


@dataclass(frozen=True)
class RoutingDecision:
    """Decisión final producida por el enrutador."""

    priority: Priority
    classification: ClassificationResult
    target: RouteTarget
    provider_status: str = "disconnected (local-only)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "priority": self.priority.value,
            "provider_status": self.provider_status,
            "target": self.target.to_dict(),
            "classification": self.classification.to_dict(),
        }
