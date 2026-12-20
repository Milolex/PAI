"""Main orchestrator for the local AI router with Active Learning and Obsidian-style memory."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from local_ai_router.analyzers.base import ContextAnalyzer
from local_ai_router.analyzers.embeddings import EmbeddingBackend, is_fastembed_available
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
from local_ai_router.memory import (
    DEFAULT_MEMORY_CONFIG_PATH,
    MemoryConfig,
    MemoryRetrievalResult,
    MemoryStore,
    RememberResult,
    SQLiteMemoryStore,
    SyncStats,
    load_memory_config,
)
from local_ai_router.models import ChatMessage, Priority, ProviderResponse, RoutingDecision
from local_ai_router.providers.base import LocalDryRunProvider, RouteProvider, TokenCallback
from local_ai_router.providers.config import DEFAULT_PROVIDERS_CONFIG_PATH, load_providers_config
from local_ai_router.providers.ollama import OllamaProvider

VALID_MODES = ("auto", "hybrid", "semantic", "heuristic")
VALID_PROVIDERS = ("dry-run", "ollama")

_STANDALONE_SIMPLE_FOLLOWUP_RE = re.compile(
    r"^\s*(?:"
    r"hola|hello|hi|hey|ok|okay|listo|vale|genial|perfecto|entendido|gracias|muchas gracias|"
    r"thanks|thank you|bye|adios|adiós|chao|salir|"
    r"(?:ahora\s+)?(?:traduce(?:lo|la)?|translate(?:\s+it)?|p[aá]salo|ponlo)\s+(?:al|a|to|in|en)\s+(?:ingl[eé]s|espa[nñ]ol|english|spanish)"
    r"|(?:en\s+ingl[eé]s|en\s+espa[nñ]ol|in\s+english|in\s+spanish)(?:\s+por\s+favor|\s+please)?"
    r"|(?:dame|ponle|genera|sugiere|escribe|give\s+me|write|suggest)\s+(?:un\s+|a\s+)?(?:t[ií]tulo|title|asunto|subject)\b.*"
    r"|(?:res[uú]melo|summarize\s+it|hazlo|make\s+it)\s+(?:en\s+(?:una\s+(?:frase|l[ií]nea)|vi[nñ]etas|\d+\s+palabras)|in\s+(?:one\s+(?:sentence|line)|bullet\s+points|\d+\s+words))\b.*"
    r")\b[\s.!?,]*$",
    flags=re.IGNORECASE,
)

_FOLLOWUP_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:ahora|eso|esto|ese|esa|lo\s+mismo|mismo|misma|hazlo|esc[aá]lalo|aj[uú]stalo|"
    r"optim[ií]zalo|agr[eé]galo|a[nñ][aá]delo|refactor[ií]zalo|c[aá]mbialo|mej[oó]ralo|"
    r"[uú]salo|pru[eé]balo|expl[ií]calo|corr[ií]gelo|con\s+eso|sin\s+eso|y\s+si|y\s+para|"
    r"now|that|this|same|instead|what\s+about|how\s+about|"
    r"scale\s+it|make\s+it|refactor\s+it|optimize\s+it|add\s+it|change\s+it|test\s+it|"
    r"explain\s+it|fix\s+it|extend\s+it|adapt\s+it)\b"
    r")",
    flags=re.IGNORECASE,
)


def _resolve_routing_context(
    context: str,
    history: Sequence[ChatMessage] | None,
) -> tuple[str, bool]:
    """Enrich short anaphoric follow-ups with the most recent user objective without distorting standalone turns."""
    if not history:
        return context, False

    stripped = context.strip()
    if not stripped or len(stripped) > 120 or len(stripped.split()) > 20:
        return context, False

    if _STANDALONE_SIMPLE_FOLLOWUP_RE.match(stripped):
        return context, False

    if not _FOLLOWUP_CUE_RE.search(stripped):
        return context, False

    prev_user = ""
    for msg in reversed(history):
        if msg.role == "user" and msg.content.strip():
            prev_user = " ".join(msg.content.strip().split())
            break

    if not prev_user:
        return context, False

    snippet = prev_user[:180].rstrip() + ("..." if len(prev_user) > 180 else "")
    return f"{stripped} (Follow-up to: {snippet})", True


class AIRouter:
    """Coordinate local analysis, priority routing, Active Learning, and persistent memory vault."""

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
        use_learned_examples: bool = True,
        review_queue_path: str | Path | None = None,
        auto_capture_uncertain: bool = True,
        review_confidence_threshold: float = 0.70,
        review_similarity_threshold: float = 0.38,
        enable_memory: bool = True,
        memory_store: MemoryStore | None = None,
        memory_config_path: str | Path | None = None,
        memory_dir: str | Path | None = None,
        allow_model_download: bool = False,
    ) -> None:
        self._config = config or load_config()
        self._provider = provider or self._build_provider(
            provider_name=provider_name,
            providers_config_path=providers_config_path,
        )
        self._use_learned_examples = bool(use_learned_examples)
        self._learning_store = LearningStore(learned_path)
        self._review_queue = ReviewQueue(review_queue_path)
        self._auto_capture_uncertain = auto_capture_uncertain
        self._review_confidence_threshold = review_confidence_threshold
        self._review_similarity_threshold = review_similarity_threshold
        self._fallback_notice: str | None = None
        self._last_queued_for_review: bool = False
        self._last_memory_retrieval: MemoryRetrievalResult | None = None

        if analyzer is not None:
            self._analyzer = analyzer
            self._mode = "custom"
        else:
            self._analyzer, self._mode, self._fallback_notice = self._build_analyzer(
                mode=mode,
                examples_path=examples_path,
                allow_model_download=allow_model_download,
            )

        self._memory_config: MemoryConfig | None = None
        self._memory_store: MemoryStore | None = self._build_memory_store(
            enable_memory=enable_memory,
            memory_store=memory_store,
            memory_config_path=memory_config_path,
            memory_dir=memory_dir,
        )

    def _build_provider(
        self,
        *,
        provider_name: str | None,
        providers_config_path: str | Path | None,
    ) -> RouteProvider:
        providers_cfg = None
        if provider_name is None:
            cfg_target = (
                Path(providers_config_path)
                if providers_config_path is not None
                else DEFAULT_PROVIDERS_CONFIG_PATH
            )
            if providers_config_path is not None or cfg_target.is_file():
                providers_cfg = load_providers_config(cfg_target)
                selected = providers_cfg.default_provider
            else:
                selected = "dry-run"
        else:
            selected = provider_name.strip().lower()

        if selected not in VALID_PROVIDERS:
            raise ConfigError(
                f"Invalid provider '{provider_name}'. Valid options: {', '.join(VALID_PROVIDERS)}."
            )
        if selected == "dry-run":
            return LocalDryRunProvider()
        if providers_cfg is None:
            providers_cfg = load_providers_config(providers_config_path)
        return OllamaProvider(config=providers_cfg.ollama)

    def _build_analyzer(
        self,
        *,
        mode: str,
        examples_path: str | Path | None,
        allow_model_download: bool = False,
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
            learning_store=self._learning_store if self._use_learned_examples else None,
            max_input_chars=self._config.max_input_chars,
            allow_model_download=allow_model_download,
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

    def _build_memory_store(
        self,
        *,
        enable_memory: bool,
        memory_store: MemoryStore | None,
        memory_config_path: str | Path | None,
        memory_dir: str | Path | None,
    ) -> MemoryStore | None:
        if memory_store is not None:
            if hasattr(memory_store, "config") and isinstance(memory_store.config, MemoryConfig):
                self._memory_config = memory_store.config
            return memory_store

        if not enable_memory:
            return None

        cfg_path = Path(memory_config_path) if memory_config_path is not None else DEFAULT_MEMORY_CONFIG_PATH
        if not cfg_path.is_file():
            return None

        mem_cfg = load_memory_config(cfg_path, vault_dir_override=memory_dir)
        self._memory_config = mem_cfg
        if not mem_cfg.enabled:
            return None

        # Share the exact same ONNX EmbeddingBackend already created by the analyzer (saves ~220 MB RAM)
        shared_backend: EmbeddingBackend | None = getattr(self._analyzer, "embedding_backend", None)
        return SQLiteMemoryStore(mem_cfg, embedding_backend=shared_backend)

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
        use_learned_examples: bool = True,
        review_queue_path: str | Path | None = None,
        auto_capture_uncertain: bool = True,
        enable_memory: bool = True,
        memory_config_path: str | Path | None = None,
        memory_dir: str | Path | None = None,
        allow_model_download: bool = False,
    ) -> AIRouter:
        """Create a router from custom JSON configuration files."""
        cfg = load_config(path) if path is not None else load_config()
        return cls(
            config=cfg,
            mode=mode,
            provider_name=provider_name,
            providers_config_path=providers_config_path,
            examples_path=examples_path,
            learned_path=learned_path,
            use_learned_examples=use_learned_examples,
            review_queue_path=review_queue_path,
            auto_capture_uncertain=auto_capture_uncertain,
            enable_memory=enable_memory,
            memory_config_path=memory_config_path,
            memory_dir=memory_dir,
            allow_model_download=allow_model_download,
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
    def memory_store(self) -> MemoryStore | None:
        return self._memory_store

    @property
    def memory_config(self) -> MemoryConfig | None:
        return self._memory_config

    @property
    def last_queued_for_review(self) -> bool:
        return self._last_queued_for_review

    @property
    def last_memory_retrieval(self) -> MemoryRetrievalResult | None:
        return self._last_memory_retrieval

    def warmup(self) -> None:
        """Preload active analyzer resources and incrementally sync the memory vault."""
        warmup_fn = getattr(self._analyzer, "warmup", None)
        if callable(warmup_fn):
            warmup_fn()
        if self._memory_store is not None:
            self._memory_store.sync_vault()

    def route(
        self,
        context: str,
        *,
        history: Sequence[ChatMessage] | None = None,
    ) -> RoutingDecision:
        """Analyze context locally, resolve route target, and capture uncertain items for review."""
        routing_input, used_followup = _resolve_routing_context(context, history)
        classification = self._analyzer.analyze(routing_input)
        if used_followup:
            classification = replace(
                classification,
                metrics={**classification.metrics, "followup_context_used": True},
            )
        target = self._config.routes[classification.priority]
        self._provider.prepare_dispatch(context, target)

        self._last_queued_for_review = False
        if (
            self._auto_capture_uncertain
            and not used_followup
            and self._should_queue_for_review(context, classification)
        ):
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

    def retrieve_memory(
        self,
        context: str,
        priority: Priority = Priority.MEDIUM,
    ) -> MemoryRetrievalResult | None:
        """Query the Obsidian-style memory vault within the priority tier's token budget."""
        if self._memory_store is None:
            self._last_memory_retrieval = None
            return None
        result = self._memory_store.retrieve(context, priority=priority)
        self._last_memory_retrieval = result
        return result

    def execute(
        self,
        context: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        extra_memory_context: str | None = None,
        on_token: TokenCallback | None = None,
    ) -> tuple[RoutingDecision, ProviderResponse]:
        """Route context, retrieve relevant vault memory within budget, and invoke provider."""
        decision = self.route(context, history=history)
        memory_blocks: list[str] = []

        if extra_memory_context and extra_memory_context.strip():
            memory_blocks.append(extra_memory_context.strip())

        retrieval = self.retrieve_memory(context, decision.priority)
        if retrieval is not None and retrieval.formatted_context:
            memory_blocks.append(retrieval.formatted_context)

        combined_memory = "\n\n".join(memory_blocks) if memory_blocks else None
        response = self._provider.generate(
            context,
            decision,
            history=history,
            memory_context=combined_memory,
            on_token=on_token,
        )
        return decision, response

    def remember(
        self,
        content: str,
        *,
        title: str | None = None,
        folder: str = "notes",
        tags: Sequence[str] = (),
        links: Sequence[str] = (),
        update_note_id: str | None = None,
        force_new: bool = False,
    ) -> RememberResult:
        """Save or update a note in the local Markdown memory vault."""
        if self._memory_store is None:
            raise RouterError("Memory vault is disabled. Remove `--no-memory` or enable it in config/memory.json.")
        return self._memory_store.remember(
            content,
            title=title,
            folder=folder,
            tags=tags,
            links=links,
            update_note_id=update_note_id,
            force_new=force_new,
        )

    def sync_memory(self) -> SyncStats:
        if self._memory_store is None:
            raise RouterError("Memory vault is disabled.")
        return self._memory_store.sync_vault()

    def memory_stats(self) -> dict[str, Any] | None:
        if self._memory_store is None:
            return None
        return self._memory_store.stats()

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
