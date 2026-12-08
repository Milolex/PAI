"""Analizadores locales de contexto (heurístico, semántico ONNX e híbrido)."""

from local_ai_router.analyzers.base import ContextAnalyzer
from local_ai_router.analyzers.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddingBackend,
    FastEmbedBackend,
    is_fastembed_available,
)
from local_ai_router.analyzers.heuristic import HeuristicAnalyzer
from local_ai_router.analyzers.hybrid import HybridAnalyzer
from local_ai_router.analyzers.semantic import (
    DEFAULT_SEMANTIC_EXAMPLES_PATH,
    SemanticAnalyzer,
    SemanticConfig,
    load_semantic_config,
)

__all__ = [
    "ContextAnalyzer",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_SEMANTIC_EXAMPLES_PATH",
    "EmbeddingBackend",
    "FastEmbedBackend",
    "HeuristicAnalyzer",
    "HybridAnalyzer",
    "SemanticAnalyzer",
    "SemanticConfig",
    "is_fastembed_available",
    "load_semantic_config",
]
