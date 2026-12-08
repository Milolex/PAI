"""Unit tests for incremental learning (LearningStore), Active Learning, and CLI."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.analyzers.embeddings import EmbeddingBackend, l2_normalize
from local_ai_router.analyzers.heuristic import HeuristicAnalyzer
from local_ai_router.analyzers.hybrid import HybridAnalyzer
from local_ai_router.analyzers.semantic import SemanticAnalyzer, load_semantic_config_from_dict
from local_ai_router.cli import main, run_interactive
from local_ai_router.config import load_config
from local_ai_router.learning import LearningStore, parse_priority_alias
from local_ai_router.models import Priority
from local_ai_router.router import AIRouter


class _KeywordVectorBackend(EmbeddingBackend):
    """Deterministic 4D backend for testing incremental learning and semantic dedup."""

    @property
    def model_name(self) -> str:
        return "fake/learning-embedder"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            low = text.lower()
            if "greeting" in low or "hello" in low:
                v = [1.0, 0.0, 0.0, 0.0]
            elif "email" in low or "summary" in low:
                v = [0.0, 1.0, 0.0, 0.0]
            elif "crisis" in low or "architecture" in low:
                v = [0.0, 0.0, 1.0, 0.0]
            elif "custom_domain" in low:
                # Novel topic initially closer to LOW (0.25) to verify hot learning flip
                v = [0.25, 0.1, 0.0, 0.96]
            else:
                v = [0.4, 0.35, 0.3, 0.1]
            out.append(l2_normalize(v))
        return out


def _base_semantic_config():
    return load_semantic_config_from_dict(
        {
            "version": "1.0",
            "model_name": "fake/learning-embedder",
            "top_k": 1,
            "centroid_weight": 0.2,
            "temperature": 0.08,
            "examples": {
                "LOW PRIORITY": ["Hello, quick greeting"],
                "MEDIUM PRIORITY": ["Draft an email and summary"],
                "HIGH PRIORITY": ["Severe architecture crisis"],
            },
        }
    )


class TestIncrementalLearning(unittest.TestCase):
    def test_parse_priority_aliases(self) -> None:
        self.assertEqual(parse_priority_alias("1"), Priority.LOW)
        self.assertEqual(parse_priority_alias("low"), Priority.LOW)
        self.assertEqual(parse_priority_alias("baja"), Priority.LOW)
        self.assertEqual(parse_priority_alias("medium"), Priority.MEDIUM)
        self.assertEqual(parse_priority_alias("media"), Priority.MEDIUM)
        self.assertEqual(parse_priority_alias("3"), Priority.HIGH)
        self.assertEqual(parse_priority_alias("high"), Priority.HIGH)
        self.assertEqual(parse_priority_alias("alta"), Priority.HIGH)

    def test_learning_store_persists_moves_and_caps_fifo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "learned.json"
            store = LearningStore(store_path, max_per_priority=10)

            for i in range(12):
                store.add(f"example number {i}", Priority.HIGH)
            self.assertEqual(store.counts()[Priority.HIGH], 10)

            # Move an existing example to another priority (correction)
            store.add("example number 11", Priority.LOW)
            self.assertEqual(store.counts()[Priority.LOW], 1)
            self.assertEqual(store.counts()[Priority.HIGH], 9)

            # Reload from disk
            reloaded = LearningStore(store_path)
            self.assertEqual(reloaded.counts()[Priority.LOW], 1)
            self.assertEqual(reloaded.counts()[Priority.HIGH], 9)

    def test_hot_learn_updates_prediction_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            learned_path = Path(tmpdir) / "learned.json"
            cache_path = Path(tmpdir) / "index.json"
            store = LearningStore(learned_path, dedup_threshold=0.94)
            semantic = SemanticAnalyzer(
                semantic_config=_base_semantic_config(),
                backend=_KeywordVectorBackend(),
                index_cache_path=cache_path,
                learning_store=store,
            )

            # Before teaching: "custom_domain" falls into LOW
            before = semantic.analyze("New custom_domain inquiry")
            self.assertEqual(before.priority, Priority.LOW)

            # Hot-learn as HIGH
            outcome = semantic.learn("New custom_domain inquiry", Priority.HIGH)
            self.assertTrue(outcome.added)
            self.assertEqual(outcome.total_learned_in_class, 1)

            # Without restarting, next query immediately classifies as HIGH
            after = semantic.analyze("Another custom_domain question")
            self.assertEqual(after.priority, Priority.HIGH)

            # Semantic deduplication prevents storing near-identical duplicates
            dup = semantic.learn("Very similar custom_domain query", Priority.HIGH)
            self.assertFalse(dup.added)

    def test_active_learning_captures_uncertain_and_review_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = load_config()
            learned_path = Path(tmpdir) / "learned.json"
            queue_path = Path(tmpdir) / "review_queue.jsonl"
            store = LearningStore(learned_path)
            semantic = SemanticAnalyzer(
                semantic_config=_base_semantic_config(),
                backend=_KeywordVectorBackend(),
                index_cache_path=None,
                learning_store=store,
            )
            hybrid = HybridAnalyzer(
                config=cfg,
                heuristic_analyzer=HeuristicAnalyzer(cfg),
                semantic_analyzer=semantic,
            )
            router = AIRouter(
                config=cfg,
                analyzer=hybrid,
                learned_path=learned_path,
                review_queue_path=queue_path,
                auto_capture_uncertain=True,
                review_confidence_threshold=0.75,
            )

            # Ambiguous prompt -> automatically queued for Active Learning review
            router.route("Unprecedented custom_domain edge case")
            self.assertTrue(router.last_queued_for_review)
            pending = router.pending_reviews()
            self.assertEqual(len(pending), 1)

            # Interactive review (:review) assigning [3] HIGH
            inp = io.StringIO(":review\n3\n:stats\n:quit\n")
            out = io.StringIO()
            err = io.StringIO()
            code = run_interactive(router, stdin=inp, stdout=out, stderr=err)
            self.assertEqual(code, 0)
            self.assertEqual(router.review_queue.count(), 0)
            self.assertEqual(store.counts()[Priority.HIGH], 1)
            self.assertIn("Review finished: 1 learned", out.getvalue())

    def test_cli_stats_and_teach_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            learned_path = Path(tmpdir) / "learned.json"
            out = io.StringIO()
            err = io.StringIO()

            code_teach = main(
                ["--mode", "heuristic", "--learned", str(learned_path), "--teach", "high", "Custom critical case"],
                stdout=out,
                stderr=err,
            )
            self.assertEqual(code_teach, 0)
            self.assertIn("HIGH PRIORITY", out.getvalue())

            out2 = io.StringIO()
            code_stats = main(
                ["--mode", "heuristic", "--learned", str(learned_path), "--stats"],
                stdout=out2,
                stderr=err,
            )
            self.assertEqual(code_stats, 0)
            self.assertIn("Learned memory   : 1 examples", out2.getvalue())


if __name__ == "__main__":
    unittest.main()
