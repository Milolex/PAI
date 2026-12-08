"""Unit tests for the semantic analyzer, disk index cache, and hybrid fusion."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.analyzers.embeddings import EmbeddingBackend, l2_normalize
from local_ai_router.analyzers.heuristic import HeuristicAnalyzer
from local_ai_router.analyzers.hybrid import HybridAnalyzer
from local_ai_router.analyzers.semantic import (
    SemanticAnalyzer,
    load_semantic_config_from_dict,
)
from local_ai_router.config import load_config
from local_ai_router.exceptions import ConfigError
from local_ai_router.models import Priority


class _FakeSemanticBackend(EmbeddingBackend):
    """Deterministic 3D backend to test cosine similarity and disk caching without ONNX."""

    def __init__(self) -> None:
        self.calls: int = 0

    @property
    def model_name(self) -> str:
        return "fake/unit-test-embedder"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            if any(w in low for w in ("hello", "hola", "capital", "joke", "trivial")):
                vec = [1.0, 0.05, 0.0]
            elif any(w in low for w in ("email", "summary", "compare", "plan", "medium")):
                vec = [0.05, 1.0, 0.1]
            else:
                vec = [0.0, 0.1, 1.0]
            vectors.append(l2_normalize(vec))
        return vectors


def _sample_semantic_dict() -> dict:
    return {
        "version": "1.0",
        "model_name": "fake/unit-test-embedder",
        "top_k": 2,
        "centroid_weight": 0.3,
        "temperature": 0.1,
        "examples": {
            "LOW PRIORITY": ["Hello, how are you?", "What is the capital of Peru?"],
            "MEDIUM PRIORITY": ["Draft a professional email", "Write a short summary of this doc"],
            "HIGH PRIORITY": [
                "Customers are losing transactions under high traffic load",
                "Silent failure duplicating charges in the billing system",
            ],
        },
    }


class TestSemanticAndHybrid(unittest.TestCase):
    def setUp(self) -> None:
        self.router_config = load_config()
        self.semantic_config = load_semantic_config_from_dict(_sample_semantic_dict())

    def test_semantic_classifies_three_levels_and_uses_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "semantic_index.json"
            backend = _FakeSemanticBackend()
            analyzer = SemanticAnalyzer(
                semantic_config=self.semantic_config,
                backend=backend,
                index_cache_path=cache_file,
            )

            low = analyzer.analyze("Tell me a quick joke please")
            self.assertEqual(low.priority, Priority.LOW)
            self.assertTrue(cache_file.is_file())
            self.assertEqual(backend.calls, 2)  # 1 to index examples + 1 for query

            # Second instance reuses cached index without re-embedding reference examples
            backend2 = _FakeSemanticBackend()
            analyzer2 = SemanticAnalyzer(
                semantic_config=self.semantic_config,
                backend=backend2,
                index_cache_path=cache_file,
            )
            high = analyzer2.analyze("Balances are duplicating during concurrent checkout retries")
            self.assertEqual(high.priority, Priority.HIGH)
            self.assertEqual(backend2.calls, 1)  # Query only

    def test_hybrid_trusts_semantic_when_heuristic_has_no_keywords(self) -> None:
        backend = _FakeSemanticBackend()
        semantic = SemanticAnalyzer(
            semantic_config=self.semantic_config,
            backend=backend,
            index_cache_path=None,
        )
        hybrid = HybridAnalyzer(
            config=self.router_config,
            heuristic_analyzer=HeuristicAnalyzer(self.router_config),
            semantic_analyzer=semantic,
        )

        # Prompt without explicit rules.json keywords -> heuristic returns 0,
        # but semantic layer recognizes high complexity and must not be dragged down.
        result = hybrid.analyze("Charges duplicate whenever many buyers submit orders together.")
        self.assertEqual(result.priority, Priority.HIGH)
        self.assertEqual(result.metrics["heuristic_weight"], 0.0)

    def test_hybrid_structure_only_never_drags_down_high_semantic(self) -> None:
        backend = _FakeSemanticBackend()
        semantic = SemanticAnalyzer(
            semantic_config=self.semantic_config,
            backend=backend,
            index_cache_path=None,
        )
        hybrid = HybridAnalyzer(
            config=self.router_config,
            heuristic_analyzer=HeuristicAnalyzer(self.router_config),
            semantic_analyzer=semantic,
        )

        # Prompt > 220 chars without keywords -> heuristic emits only medium_context (+12),
        # which must never downgrade a HIGH semantic classification.
        long_prompt = (
            "We need to coordinate incompatible weekly shifts across several staff members "
            "while respecting mandatory rest windows, weekend exclusions, and minimum shift "
            "quotas without scheduling two specific people on the same calendar day."
        )
        result = hybrid.analyze(long_prompt)
        self.assertEqual(result.priority, Priority.HIGH)
        self.assertGreaterEqual(result.score, result.metrics["semantic_score"])

    def test_hybrid_enforces_urgency_safety_floor(self) -> None:
        class _AlwaysLowBackend(EmbeddingBackend):
            @property
            def model_name(self) -> str:
                return "fake/always-low"

            def embed(self, texts: Sequence[str]) -> list[list[float]]:
                out = []
                for t in texts:
                    if "Hello" in t or "capital" in t or "Urgent" in t:
                        out.append(l2_normalize([1.0, 0.0, 0.0]))
                    elif "email" in t or "summary" in t:
                        out.append(l2_normalize([0.0, 1.0, 0.0]))
                    else:
                        out.append(l2_normalize([0.0, 0.0, 1.0]))
                return out

        semantic = SemanticAnalyzer(
            semantic_config=self.semantic_config,
            backend=_AlwaysLowBackend(),
            index_cache_path=None,
        )
        hybrid = HybridAnalyzer(
            config=self.router_config,
            heuristic_analyzer=HeuristicAnalyzer(self.router_config),
            semantic_analyzer=semantic,
        )

        result = hybrid.analyze("Urgent: production down with error 500 outage.")
        self.assertEqual(result.priority, Priority.HIGH)
        signal_names = {s.name for s in result.signals}
        self.assertIn("urgency_safety_floor", signal_names)

    def test_rejects_invalid_semantic_config(self) -> None:
        bad = _sample_semantic_dict()
        bad["examples"]["HIGH PRIORITY"] = []
        with self.assertRaises(ConfigError):
            load_semantic_config_from_dict(bad)


if __name__ == "__main__":
    unittest.main()
