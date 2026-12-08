"""Main orchestrator for the local AI router with incremental Active Learning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from local_ai_router.analyzers.base import ContextAnalyzer
from local_ai_router.analyzers.embeddings import is_fastembed_available
from local_ai_router.analyzers.heuristic import HeuristicAnalyzer
from local_ai_router.analyzers.hybrid import HybridAnalyzer
from local_ai_router.analyzers.semantic import SemanticAnalyzer, load_semantic_config
from local_ai_router.config import RouterConfig, load_config
from local_ai_router.exceptions import ConfigError, RouterError
from local_ai_router.learning import (
    LearningStore,
    LearnOutcome,
    ReviewItem,
    ReviewQueue,
)
from local_ai_router.models import ChatMessage, Priority, ProviderResponse, RoutingDecision
from local_ai_router.providers.base import LocalDryRunProvider, RouteProvider, TokenCallback
from local_ai_router.providers.config import load_providers_config
from local_ai_router.providers.ollama import OllamaProvider

VALID_MODES = ("auto", "hybrid", "semantic", "heuristic")
VALID_PROVIDERS = ("dry-run", "ollama")


class AIRouter:
    """Coordinate local analysis, priority routing, incremental learning, and review queue."""

    def __init__(
        self,
        config: RouterConfig | None = None,
        analyzer: ContextAnalyzer | None = None,
        provider: RouteProvider | None = None,
        *,
        mode: str = "auto",
        provider_name: str | None = None,
        providers_config_path: str | Path | None = None,
        examples_path: str | Path | None = None,
        learned_path: str | Path | None = None,
        review_queue_path: str | Path | None = None,
        auto_capture_uncertain: bool = True,
        review_confidence_threshold: float = 0.70,
        review_similarity_threshold: float = 0.38,
    ) -> None:
        self._config = config or load_config()
        self._provider = provider or self._build_provider(
            provider_name=provider_name,
            providers_config_path=providers_config_path,
        )
        self._learning_store = LearningStore(learned_path)
        self._review_queue = ReviewQueue(review_queue_path)
        self._auto_capture_uncertain = auto_capture_uncertain
        self._review_confidence_threshold = review_confidence_threshold
        self._review_similarity_threshold = review_similarity_threshold
        self._fallback_notice: str | None = None
        self._last_queued_for_review: bool = False

        if analyzer is not None:
            self._analyzer = analyzer
            self._mode = "custom"
        else:
            self._analyzer, self._mode, self._fallback_notice = self._build_analyzer(
                mode=mode,
                examples_path=examples_path,
            )

    def _build_provider(
        self,
        *,
        provider_name: str | None,
        providers_config_path: str | Path | None,
    ) -> RouteProvider:
        selected = (provider_name or "dry-run").strip().lower()
        if selected not in VALID_PROVIDERS:
            raise ConfigError(
                f"Invalid provider '{provider_name}'. Valid options: {', '.join(VALID_PROVIDERS)}."
            )
        if selected == "dry-run":
            return LocalDryRunProvider()
        providers_cfg = load_providers_config(providers_config_path)
        return OllamaProvider(config=providers_cfg.ollama)

    def _build_analyzer(
        self,
        *,
        mode: str,
        examples_path: str | Path | None,
    ) -> tuple[ContextAnalyzer, str, str | None]:
        normalized_mode = mode.strip().lower()
        if normalized_mode not in VALID_MODES:
            raise ConfigError(
                f"Invalid mode '{mode}'. Valid options: {', '.join(VALID_MODES)}."
            )

        if normalized_mode == "heuristic":
            return HeuristicAnalyzer(self._config), "heuristic", None

        if normalized_mode == "auto" and not is_fastembed_available():
            notice = (
                "Notice: 'fastembed' is not installed in this interpreter; "
                "falling back to heuristic mode. For hybrid ONNX mode, run `.venv/bin/python main.py`."
            )
            return HeuristicAnalyzer(self._config), "heuristic", notice

        semantic_cfg = load_semantic_config(examples_path)
        semantic = SemanticAnalyzer(
            semantic_config=semantic_cfg,
            learning_store=self._learning_store,
            max_input_chars=self._config.max_input_chars,
        )

        if normalized_mode == "semantic":
            return semantic, "semantic", None

        heuristic = HeuristicAnalyzer(self._config)
        return (
            HybridAnalyzer(
                config=self._config,
                heuristic_analyzer=heuristic,
                semantic_analyzer=semantic,
            ),
            "hybrid",
            None,
        )

    @classmethod
    def from_config_file(
        cls,
        path: str | Path | None = None,
        *,
        mode: str = "auto",
        provider_name: str | None = None,
        providers_config_path: str | Path | None = None,
        examples_path: str | Path | None = None,
        learned_path: str | Path | None = None,
        review_queue_path: str | Path | None = None,
        auto_capture_uncertain: bool = True,
    ) -> AIRouter:
        """Create a router from a custom JSON rules configuration file."""
        cfg = load_config(path) if path is not None else load_config()
        return cls(
            config=cfg,
            mode=mode,
            provider_name=provider_name,
            providers_config_path=providers_config_path,
            examples_path=examples_path,
            learned_path=learned_path,
            review_queue_path=review_queue_path,
            auto_capture_uncertain=auto_capture_uncertain,
        )

    @property
    def config(self) -> RouterConfig:
        return self._config

    @property
    def analyzer(self) -> ContextAnalyzer:
        return self._analyzer

    @property
    def provider(self) -> RouteProvider:
        return self._provider

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def fallback_notice(self) -> str | None:
        return self._fallback_notice

    @property
    def learning_store(self) -> LearningStore:
        return self._learning_store

    @property
    def review_queue(self) -> ReviewQueue:
        return self._review_queue

    @property
    def last_queued_for_review(self) -> bool:
        return self._last_queued_for_review

    def warmup(self) -> None:
        """Preload active analyzer resources (ONNX model and semantic index if enabled)."""
        warmup_fn = getattr(self._analyzer, "warmup", None)
        if callable(warmup_fn):
            warmup_fn()

    def route(self, context: str) -> RoutingDecision:
        """Analyze context locally, resolve route target, and capture uncertain items for review."""
        classification = self._analyzer.analyze(context)
        target = self._config.routes[classification.priority]
        self._provider.prepare_dispatch(context, target)

        self._last_queued_for_review = False
        if self._auto_capture_uncertain and self._should_queue_for_review(context, classification):
            max_sim = classification.metrics.get("max_similarity")
            self._last_queued_for_review = self._review_queue.enqueue(
                text=context,
                predicted_priority=classification.priority,
                score=classification.score,
                confidence=classification.confidence,
                max_similarity=float(max_sim) if isinstance(max_sim, (int, float)) else None,
            )

        return RoutingDecision(
            priority=classification.priority,
            classification=classification,
            target=target,
            provider_status=self._provider.status,
        )

    def execute(
        self,
        context: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        on_token: TokenCallback | None = None,
    ) -> tuple[RoutingDecision, ProviderResponse]:
        """Route the context and invoke the active provider to generate a response."""
        decision = self.route(context)
        response = self._provider.generate(
            context,
            decision,
            history=history,
            on_token=on_token,
        )
        return decision, response

    def _should_queue_for_review(self, context: str, classification: Any) -> bool:
        if self._learning_store.has_exact(context):
            return False
        if classification.confidence < self._review_confidence_threshold:
            return True
        max_sim = classification.metrics.get("max_similarity")
        if isinstance(max_sim, (int, float)) and max_sim < self._review_similarity_threshold:
            return True
        return False

    def learn(
        self,
        context: str,
        priority: Priority,
        *,
        source: str = "teach",
        review_item_id: str | None = None,
    ) -> LearnOutcome:
        """Teach a validated example to the router (hot-updated in memory for ONNX modes)."""
        learn_fn = getattr(self._analyzer, "learn", None)
        if callable(learn_fn):
            outcome = learn_fn(context, priority, source=source)
        elif self._mode == "heuristic":
            added = self._learning_store.add(context, priority, source=source)
            outcome = LearnOutcome(
                added=added,
                priority=priority,
                reason=(
                    f"Saved to '{self._learning_store.path.name}' for future hybrid/semantic runs."
                    if added
                    else f"Example already exists in {priority.value}."
                ),
                total_learned_in_class=self._learning_store.counts()[priority],
            )
        else:
            raise RouterError("The active analyzer does not support incremental learning.")

        if review_item_id is not None:
            self._review_queue.remove(review_item_id)
        return outcome

    def pending_reviews(self) -> list[ReviewItem]:
        return self._review_queue.pending()

    def dismiss_review(self, item_id: str) -> bool:
        return self._review_queue.remove(item_id)

    def learning_stats(self) -> dict[str, Any]:
        learned_counts = {p.value: c for p, c in self._learning_store.counts().items()}
        return {
            "mode": self._mode,
            "analyzer": self._analyzer.name,
            "learned_file": str(self._learning_store.path),
            "learned_counts": learned_counts,
            "learned_total": self._learning_store.total_count(),
            "max_per_priority": self._learning_store.max_per_priority,
            "dedup_threshold": self._learning_store.dedup_threshold,
            "pending_reviews": self._review_queue.count(),
            "review_queue_file": str(self._review_queue.path),
        }
