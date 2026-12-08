"""Pruebas unitarias para el analizador semántico, caché en disco y fusión híbrida."""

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
    """Backend determinista 3D para probar similitud coseno y caché sin cargar ONNX."""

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
            if any(w in low for w in ("hola", "saludo", "capital", "chiste", "trivial")):
                vec = [1.0, 0.05, 0.0]
            elif any(w in low for w in ("correo", "resumen", "compara", "plan", "medio")):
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
            "BAJA PRIORIDAD": ["Hola, ¿cómo estás?", "Cuál es la capital de Perú"],
            "MEDIANA PRIORIDAD": ["Redacta un correo profesional", "Resume este documento"],
            "ALTA PRIORIDAD": [
                "Los clientes pierden transacciones bajo carga alta",
                "Falla silenciosa duplicando cobros en el sistema financiero",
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

            low = analyzer.analyze("Un chiste rápido por favor")
            self.assertEqual(low.priority, Priority.LOW)
            self.assertTrue(cache_file.is_file())
            self.assertEqual(backend.calls, 2)  # 1 para indexar ejemplos + 1 para consulta

            # Segunda instancia reutiliza el índice cacheado sin re-embedear los ejemplos
            backend2 = _FakeSemanticBackend()
            analyzer2 = SemanticAnalyzer(
                semantic_config=self.semantic_config,
                backend=backend2,
                index_cache_path=cache_file,
            )
            high = analyzer2.analyze("Los saldos se están duplicando en cobros concurrentes")
            self.assertEqual(high.priority, Priority.HIGH)
            self.assertEqual(backend2.calls, 1)  # Solo la consulta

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

        # Frase sin palabras clave explícitas de rules.json -> heurística da 0,
        # pero la capa semántica reconoce alta complejidad y no debe ser arrastrada a BAJA.
        result = hybrid.analyze("Los cobros se duplican cuando entran muchos compradores al tiempo.")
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

        # Prompt > 220 chars sin keywords -> heurística solo emite medium_context (+12),
        # lo cual nunca debe rebajar una clasificación semántica ALTA.
        long_prompt = (
            "Necesitamos coordinar múltiples turnos incompatibles entre varios colaboradores "
            "durante toda la semana cumpliendo descansos mínimos, restricciones de días libres "
            "y cuotas obligatorias sin que dos personas específicas coincidan el mismo día."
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
                # Devuelve el mismo vector para las consultas que para los ejemplos LOW
                out = []
                for t in texts:
                    if "Hola" in t or "capital" in t or "Urgente" in t:
                        out.append(l2_normalize([1.0, 0.0, 0.0]))
                    elif "correo" in t or "Resume" in t:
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

        result = hybrid.analyze("Urgente: servicio caído en producción con error 500.")
        self.assertEqual(result.priority, Priority.HIGH)
        signal_names = {s.name for s in result.signals}
        self.assertIn("urgency_safety_floor", signal_names)

    def test_rejects_invalid_semantic_config(self) -> None:
        bad = _sample_semantic_dict()
        bad["examples"]["ALTA PRIORIDAD"] = []
        with self.assertRaises(ConfigError):
            load_semantic_config_from_dict(bad)


if __name__ == "__main__":
    unittest.main()
