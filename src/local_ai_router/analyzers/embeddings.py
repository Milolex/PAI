"""Backends de embeddings locales (100% open source, CPU-first vía ONNX)."""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

from local_ai_router.exceptions import RouterError

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[3] / ".cache" / "models"


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Normaliza un vector con norma L2 para que el producto punto sea similitud coseno."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 1e-12:
        return [0.0 for _ in vector]
    return [float(v / norm) for v in vector]


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Producto punto entre dos vectores de igual dimensión."""
    return sum(x * y for x, y in zip(a, b))


def is_fastembed_available() -> bool:
    """Verifica si el backend opcional fastembed está disponible en el entorno actual."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*OpenSSL.*")
            import fastembed  # noqa: F401
        return True
    except ImportError:
        return False


class EmbeddingBackend(ABC):
    """Contrato para generar embeddings vectoriales locales."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Nombre del modelo de embeddings."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Convierte una lista de textos en vectores L2-normalizados."""


class FastEmbedBackend(EmbeddingBackend):
    """Backend ONNX 100% local y open source basado en FastEmbed (Apache 2.0)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        cache_dir: str | Path | None = None,
        threads: int | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self._threads = threads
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
                "El modo semántico/híbrido requiere 'fastembed'. "
                "Ejecuta con `.venv/bin/python main.py` o instala `pip install fastembed`."
            ) from exc

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                try:
                    # 100% offline primero: evita peticiones a red cuando el modelo ya está en caché.
                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=str(self._cache_dir),
                        threads=self._threads,
                        local_files_only=True,
                    )
                except Exception:
                    # Primera ejecución: descarga una sola vez al caché local.
                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=str(self._cache_dir),
                        threads=self._threads,
                        local_files_only=False,
                    )
        except Exception as exc:
            raise RouterError(
                f"No se pudo inicializar el modelo ONNX '{self._model_name}': {exc}"
            ) from exc
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        raw_vectors = model.embed(list(texts))
        return [l2_normalize(vec.tolist() if hasattr(vec, "tolist") else list(vec)) for vec in raw_vectors]
