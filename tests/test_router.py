"""Unit tests for the AIRouter orchestrator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.analyzers.base import ContextAnalyzer
from local_ai_router.exceptions import ConfigError
from local_ai_router.models import ClassificationResult, Priority
from local_ai_router.router import AIRouter


class _StubHighAnalyzer(ContextAnalyzer):
    @property
    def name(self) -> str:
        return "stub-high"

    def analyze(self, context: str) -> ClassificationResult:
        return ClassificationResult(
            priority=Priority.HIGH,
            score=95,
            raw_score=95,
            confidence=0.99,
            analyzer_name=self.name,
            elapsed_ms=0.1,
        )


class TestAIRouter(unittest.TestCase):
    def test_routes_priorities_to_local_tiers(self) -> None:
        router = AIRouter(mode="heuristic", auto_capture_uncertain=False)

        low = router.route("Hello, thanks")
        self.assertEqual(low.priority, Priority.LOW)
        self.assertEqual(low.target.route_id, "local-tier-1")
        self.assertEqual(low.provider_status, "disconnected (local-only)")

        medium = router.route("Compare and summarize these two technical approaches.")
        self.assertEqual(medium.priority, Priority.MEDIUM)
        self.assertEqual(medium.target.route_id, "local-tier-2")

        high = router.route("Critical production incident: service outage with error 500.")
        self.assertEqual(high.priority, Priority.HIGH)
        self.assertEqual(high.target.route_id, "local-tier-3")

    def test_supports_custom_analyzer_injection(self) -> None:
        router = AIRouter(analyzer=_StubHighAnalyzer(), auto_capture_uncertain=False)
        decision = router.route("Hello")
        self.assertEqual(decision.priority, Priority.HIGH)
        self.assertEqual(decision.classification.analyzer_name, "stub-high")

    def test_rejects_invalid_mode(self) -> None:
        with self.assertRaises(ConfigError):
            AIRouter(mode="invalid-mode")


if __name__ == "__main__":
    unittest.main()
