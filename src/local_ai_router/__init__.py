"""PAI Local AI Router: 100% local hybrid router, Obsidian memory vault, and native Ollama."""

from local_ai_router.analyzers import (
    ContextAnalyzer,
    EmbeddingBackend,
    FastEmbedBackend,
    HeuristicAnalyzer,
    HybridAnalyzer,
    SemanticAnalyzer,
    SemanticConfig,
    load_semantic_config,
)
from local_ai_router.config import RouterConfig, load_config
from local_ai_router.exceptions import ConfigError, InvalidInputError, ProviderError, RouterError
from local_ai_router.learning import (
    LearningStore,
    LearnOutcome,
    ReviewItem,
    ReviewQueue,
    parse_priority_alias,
)
from local_ai_router.memory import (
    MemoryConfig,
    MemoryHit,
    MemoryRetrievalResult,
    MemoryStore,
    RememberResult,
    RollingSummaryConfig,
    SQLiteMemoryStore,
    SessionMemory,
    SyncStats,
    load_memory_config,
)
from local_ai_router.models import (
    ChatMessage,
    ClassificationResult,
    Priority,
    ProviderResponse,
    RouteTarget,
    RoutingDecision,
    Signal,
)
from local_ai_router.providers import (
    LocalDryRunProvider,
    OllamaConfig,
    OllamaProvider,
    OllamaTierConfig,
    ProvidersConfig,
    RouteProvider,
    load_providers_config,
)
from local_ai_router.router import AIRouter

__all__ = [
    "AIRouter",
    "ChatMessage",
    "ClassificationResult",
    "ConfigError",
    "ContextAnalyzer",
    "EmbeddingBackend",
    "FastEmbedBackend",
    "HeuristicAnalyzer",
    "HybridAnalyzer",
    "InvalidInputError",
    "LearnOutcome",
    "LearningStore",
    "LocalDryRunProvider",
    "MemoryConfig",
    "MemoryHit",
    "MemoryRetrievalResult",
    "MemoryStore",
    "OllamaConfig",
    "OllamaProvider",
    "OllamaTierConfig",
    "Priority",
    "ProviderError",
    "ProviderResponse",
    "ProvidersConfig",
    "RememberResult",
    "ReviewItem",
    "ReviewQueue",
    "RollingSummaryConfig",
    "RouteProvider",
    "RouteTarget",
    "RouterConfig",
    "RouterError",
    "RoutingDecision",
    "SQLiteMemoryStore",
    "SemanticAnalyzer",
    "SemanticConfig",
    "SessionMemory",
    "Signal",
    "SyncStats",
    "load_config",
    "load_memory_config",
    "load_providers_config",
    "load_semantic_config",
    "parse_priority_alias",
]

__version__ = "0.5.0"
