"""Analizador híbrido en cascada: Capa 1 Heurística + Capa 2 Semántica ONNX."""

from __future__ import annotations

import time

from local_ai_router.analyzers.base import ContextAnalyzer
from local_ai_router.analyzers.heuristic import HeuristicAnalyzer
from local_ai_router.analyzers.semantic import SemanticAnalyzer
from local_ai_router.config import RouterConfig
from local_ai_router.learning import LearnOutcome
from local_ai_router.models import ClassificationResult, Priority, Signal


class HybridAnalyzer(ContextAnalyzer):
    """Combina reglas/estructura deterministas con comprensión semántica ONNX local."""

    def __init__(
        self,
        config: RouterConfig,
        heuristic_analyzer: HeuristicAnalyzer | None = None,
        semantic_analyzer: SemanticAnalyzer | None = None,
        max_heuristic_weight: float = 0.42,
    ) -> None:
        self._config = config
        self._heuristic = heuristic_analyzer or HeuristicAnalyzer(config)
        self._semantic = semantic_analyzer or SemanticAnalyzer(
            max_input_chars=config.max_input_chars
        )
        self._max_heuristic_weight = max_heuristic_weight

    @property
    def name(self) -> str:
        return f"local-hybrid ({self._heuristic.name} + {self._semantic.name})"

    def warmup(self) -> None:
        """Precarga el índice y modelo ONNX de la capa semántica."""
        self._semantic.warmup()

    def learn(self, text: str, priority: Priority, *, source: str = "teach") -> LearnOutcome:
        """Actualiza en caliente la capa semántica con un nuevo ejemplo validado."""
        return self._semantic.learn(text, priority, source=source)

    def analyze(self, context: str) -> ClassificationResult:
        start_time = time.perf_counter()

        h_res = self._heuristic.analyze(context)
        s_res = self._semantic.analyze(context)

        h_signal_names = {sig.name for sig in h_res.signals}
        has_urgency = "urgency_terms" in h_signal_names
        has_stack_trace = "stack_trace_detected" in h_signal_names
        has_code = "code_detected" in h_signal_names

        # Peso adaptativo:
        # - Si la heurística no tiene señales, la semántica decide al 100%.
        # - Si la heurística solo tiene señales estructurales (ej. longitud media),
        #   estas actúan como un ajuste positivo leve y nunca arrastran hacia abajo a la semántica.
        only_structure = bool(h_res.signals) and all(
            sig.category == "structure" for sig in h_res.signals
        )
        if only_structure:
            h_weight = 0.0
            structural_boost = min(8, round(h_res.score * 0.25))
            blended_score = min(100, s_res.score + structural_boost)
        else:
            h_weight = self._compute_heuristic_weight(h_res)
            blended_score = round(((1.0 - h_weight) * s_res.score) + (h_weight * h_res.score))
            high_confirming = {
                "high_complexity_terms",
                "urgency_terms",
                "quantitative_reasoning",
                "deductive_reasoning",
            }
            if s_res.priority == Priority.HIGH and (h_signal_names & high_confirming):
                # Evidencia confirmatoria de alta complejidad en ambas capas nunca debe diluir el puntaje.
                blended_score = max(blended_score, s_res.score)

        # Salvaguarda crítica: emergencias explícitas en producción o stack traces graves
        # nunca se degradan por debajo de su piso operativo.
        safety_notes: list[Signal] = []
        final_score = blended_score
        if has_urgency and h_res.score >= self._config.thresholds.high_min:
            floor = max(self._config.thresholds.high_min, h_res.score)
            if final_score < floor:
                final_score = floor
                safety_notes.append(
                    Signal(
                        name="urgency_safety_floor",
                        category="hybrid",
                        score=final_score - blended_score,
                        reason="Salvaguarda de urgencia crítica activada por la capa heurística.",
                    )
                )
        elif has_stack_trace and has_code and final_score < self._config.thresholds.medium_min:
            final_score = self._config.thresholds.medium_min
            safety_notes.append(
                Signal(
                    name="technical_trace_floor",
                    category="hybrid",
                    score=final_score - blended_score,
                    reason="Salvaguarda técnica activada (código + traza de error).",
                )
            )

        final_score = max(0, min(100, final_score))
        priority = self._resolve_priority(final_score)

        # Confianza combinada (alta si ambas capas aportan señales y coinciden)
        if h_weight > 0.0:
            agreement_bonus = 0.08 if h_res.priority == s_res.priority else -0.05
        else:
            agreement_bonus = 0.0
        base_conf = ((1.0 - h_weight) * s_res.confidence) + (h_weight * h_res.confidence)
        confidence = round(max(0.50, min(0.99, base_conf + agreement_bonus)), 3)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        fusion_signal = Signal(
            name="hybrid_fusion",
            category="hybrid",
            score=final_score,
            reason=(
                f"Fusión híbrida: semántico={s_res.score} (peso {int((1 - h_weight) * 100)}%) + "
                f"heurístico={h_res.score} (peso {int(h_weight * 100)}%)."
            ),
        )

        combined_signals = (
            fusion_signal,
            *s_res.signals,
            *h_res.signals,
            *safety_notes,
        )

        combined_metrics = {
            **h_res.metrics,
            "semantic_score": s_res.score,
            "heuristic_score": h_res.score,
            "heuristic_weight": round(h_weight, 2),
            "max_similarity": s_res.metrics.get("max_similarity"),
            "prob_low": s_res.metrics.get("prob_low", 0.0),
            "prob_medium": s_res.metrics.get("prob_medium", 0.0),
            "prob_high": s_res.metrics.get("prob_high", 0.0),
        }

        return ClassificationResult(
            priority=priority,
            score=final_score,
            raw_score=blended_score,
            confidence=confidence,
            analyzer_name=self.name,
            elapsed_ms=elapsed_ms,
            metrics=combined_metrics,
            signals=combined_signals,
        )

    def _compute_heuristic_weight(self, h_res: ClassificationResult) -> float:
        if not h_res.signals:
            return 0.0

        strong_categories = {"urgency", "technical", "complexity"}
        has_strong = any(sig.category in strong_categories for sig in h_res.signals)
        if has_strong:
            magnitude = min(1.0, abs(h_res.raw_score) / 60.0)
            return round(0.18 + (self._max_heuristic_weight - 0.18) * magnitude, 2)

        # Solo señales estructurales suaves o simplicidad explícita
        return 0.18

    def _resolve_priority(self, score: int) -> Priority:
        thresholds = self._config.thresholds
        if score >= thresholds.high_min:
            return Priority.HIGH
        if score >= thresholds.medium_min:
            return Priority.MEDIUM
        return Priority.LOW
