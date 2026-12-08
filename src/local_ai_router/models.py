"""Immutable domain models for the local AI router."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Priority(str, Enum):
    """Priority tiers supported by the router."""

    LOW = "LOW PRIORITY"
    MEDIUM = "MEDIUM PRIORITY"
    HIGH = "HIGH PRIORITY"


@dataclass(frozen=True)
class Signal:
    """Individual piece of evidence detected during context analysis."""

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
    """Complete result produced by a local context analyzer."""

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
    """Configured routing destination for a priority tier."""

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
    """Final routing decision emitted by AIRouter."""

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
