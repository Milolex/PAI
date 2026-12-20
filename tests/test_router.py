"""Unit tests for the AIRouter orchestrator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.analyzers.base import ContextAnalyzer
from local_ai_router.exceptions import ConfigError
from local_ai_router.models import ChatMessage, ClassificationResult, Priority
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

    def test_followup_routing_uses_prior_objective_without_distorting_closings(self) -> None:
        router = AIRouter(mode="heuristic", auto_capture_uncertain=False, enable_memory=False)
        history = [
            ChatMessage(
                role="user",
                content="Critical production incident: distributed architecture outage with error 500.",
            ),
            ChatMessage(role="assistant", content="Here is the baseline triage plan..."),
        ]

        # Without history, bare follow-up looks LOW in heuristic mode
        bare = router.route("Now scale it for 5M users")
        self.assertEqual(bare.priority, Priority.LOW)

        # With history, short anaphoric follow-up inherits prior objective
        followup = router.route("Now scale it for 5M users", history=history)
        self.assertTrue(followup.classification.metrics.get("followup_context_used"))
        self.assertEqual(followup.priority, Priority.HIGH)

        # Standalone polite closing or simple translation must NOT be distorted by prior HIGH topic
        closing = router.route("Gracias!", history=history)
        self.assertFalse(closing.classification.metrics.get("followup_context_used", False))
        self.assertEqual(closing.priority, Priority.LOW)

        simple_tr = router.route("En inglés por favor", history=history)
        self.assertFalse(simple_tr.classification.metrics.get("followup_context_used", False))
        self.assertEqual(simple_tr.priority, Priority.LOW)

        short_title = router.route("Dame un título de 3 palabras para esto", history=history)
        self.assertFalse(short_title.classification.metrics.get("followup_context_used", False))
        self.assertEqual(short_title.priority, Priority.LOW)


if __name__ == "__main__":
    unittest.main()
