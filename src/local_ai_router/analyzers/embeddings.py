"""Local embedding backends (100% open-source, CPU-first via ONNX)."""

from __future__ import annotations

import math
import os
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

from local_ai_router.exceptions import RouterError
from local_ai_router.paths import get_cache_root

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CACHE_DIR = get_cache_root() / "models"


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """L2-normalize a vector so dot product equals cosine similarity."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 1e-12:
        return [0.0 for _ in vector]
    return [float(v / norm) for v in vector]


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dot product between two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b))


def is_fastembed_available() -> bool:
    """Return True if optional fastembed dependency is installed in this interpreter."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*OpenSSL.*")
            import fastembed  # noqa: F401
        return True
    except ImportError:
        return False


class EmbeddingBackend(ABC):
    """Contract for generating local vector embeddings."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the embedding model."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into L2-normalized embedding vectors."""


class FastEmbedBackend(EmbeddingBackend):
    """100% local, open-source ONNX backend powered by FastEmbed (Apache 2.0)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        cache_dir: str | Path | None = None,
        threads: int | None = None,
        allow_download: bool = False,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self._threads = threads
        self._allow_download = bool(allow_download)
        self._model: Any | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                warnings.filterwarnings("ignore", message=".*OpenSSL.*")
                from fastembed import TextEmbedding
        except ImportError as exc:
            raise RouterError(
                "Semantic/hybrid mode requires 'fastembed'. "
                "Run with `.venv/bin/python main.py` or install via `pip install fastembed`."
            ) from exc

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        download_allowed = self._allow_download or (
            os.environ.get("PAI_ALLOW_MODEL_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                try:
                    # Strictly offline by default: never make silent network calls.
                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=str(self._cache_dir),
                        threads=self._threads,
                        local_files_only=True,
                    )
                except Exception as offline_exc:
                    if not download_allowed:
                        raise RouterError(
                            f"ONNX model '{self._model_name}' is not available in local cache '{self._cache_dir}' "
                            f"(offline-strict mode: {offline_exc}). "
                            "Re-run once with `--download-model` (or `PAI_ALLOW_MODEL_DOWNLOAD=1`) to download it."
                        ) from offline_exc
                    # Explicit first-time setup: download model weights once into local cache.
                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=str(self._cache_dir),
                        threads=self._threads,
                        local_files_only=False,
                    )
        except RouterError:
            raise
        except Exception as exc:
            raise RouterError(
                f"Failed to initialize ONNX model '{self._model_name}': {exc}"
            ) from exc
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        raw_vectors = model.embed(list(texts))
        return [l2_normalize(vec.tolist() if hasattr(vec, "tolist") else list(vec)) for vec in raw_vectors]
