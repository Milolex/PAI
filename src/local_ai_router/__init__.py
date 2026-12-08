"""Local AI Router: enrutador local, híbrido (heurística + embeddings ONNX) con aprendizaje incremental."""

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
from local_ai_router.exceptions import ConfigError, InvalidInputError, RouterError
from local_ai_router.learning import (
    LearningStore,
    LearnOutcome,
    ReviewItem,
    ReviewQueue,
    parse_priority_alias,
)
from local_ai_router.models import (
    ClassificationResult,
    Priority,
    RouteTarget,
    RoutingDecision,
    Signal,
)
from local_ai_router.router import AIRouter

__all__ = [
    "AIRouter",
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
    "Priority",
    "ReviewItem",
    "ReviewQueue",
    "RouteTarget",
    "RouterConfig",
    "RouterError",
    "RoutingDecision",
    "SemanticAnalyzer",
    "SemanticConfig",
    "Signal",
    "load_config",
    "load_semantic_config",
    "parse_priority_alias",
]

__version__ = "0.3.0"
