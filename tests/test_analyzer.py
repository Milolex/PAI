"""Unit tests for the local deterministic heuristic analyzer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.analyzers.heuristic import HeuristicAnalyzer, normalize_text
from local_ai_router.config import load_config
from local_ai_router.exceptions import InvalidInputError
from local_ai_router.models import Priority


class TestHeuristicAnalyzer(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.analyzer = HeuristicAnalyzer(self.config)

    def test_normalize_text_removes_accents_and_extra_spaces(self) -> None:
        self.assertEqual(normalize_text("  Crítico   en PRODUCCIÓN\t! "), "critico en produccion !")

    def test_low_priority_for_simple_greeting(self) -> None:
        result = self.analyzer.analyze("Hola, buenos días")
        self.assertEqual(result.priority, Priority.LOW)
        self.assertLess(result.score, self.config.thresholds.medium_min)

    def test_low_priority_for_simple_definition(self) -> None:
        result = self.analyzer.analyze("¿Qué es un archivo JSON?")
        self.assertEqual(result.priority, Priority.LOW)

    def test_medium_priority_for_comparison_and_summary(self) -> None:
        result = self.analyzer.analyze("Compara PostgreSQL y MySQL y resume las ventajas clave.")
        self.assertEqual(result.priority, Priority.MEDIUM)
        self.assertGreaterEqual(result.score, self.config.thresholds.medium_min)
        self.assertLess(result.score, self.config.thresholds.high_min)

    def test_medium_priority_for_refactor_request(self) -> None:
        result = self.analyzer.analyze("Optimiza y refactoriza esta consulta SQL para mejorar legibilidad.")
        self.assertEqual(result.priority, Priority.MEDIUM)

    def test_high_priority_for_architecture_and_scalability(self) -> None:
        prompt = (
            "Necesito diseñar una arquitectura de microservicios con alta disponibilidad, "
            "escalabilidad horizontal y tolerancia a fallos."
        )
        result = self.analyzer.analyze(prompt)
        self.assertEqual(result.priority, Priority.HIGH)
        self.assertGreaterEqual(result.score, self.config.thresholds.high_min)

    def test_high_priority_for_production_incident(self) -> None:
        prompt = "El servicio en producción está caído con error 500 y es bloqueante."
        result = self.analyzer.analyze(prompt)
        self.assertEqual(result.priority, Priority.HIGH)

    def test_polite_greeting_never_downgrades_urgency(self) -> None:
        prompt = "Hola, urgente: tenemos el servicio caído en producción con error 500."
        result = self.analyzer.analyze(prompt)
        self.assertEqual(result.priority, Priority.HIGH)
        signal_names = {s.name for s in result.signals}
        self.assertNotIn("low_complexity_terms", signal_names)

    def test_high_priority_for_stack_trace_and_debugging(self) -> None:
        prompt = (
            "Need to debug the root cause of this concurrency crash:\n"
            "```python\n"
            "Traceback (most recent call last):\n"
            '  File "worker.py", line 42, in run\n'
            "    raise ValueError('deadlock detected')\n"
            "```"
        )
        result = self.analyzer.analyze(prompt)
        self.assertEqual(result.priority, Priority.HIGH)
        signal_names = {s.name for s in result.signals}
        self.assertIn("code_detected", signal_names)
        self.assertIn("stack_trace_detected", signal_names)

    def test_accent_insensitivity(self) -> None:
        with_accents = self.analyzer.analyze("Error crítico en producción, servicio caído.")
        without_accents = self.analyzer.analyze("Error critico en produccion, servicio caido.")
        self.assertEqual(with_accents.priority, without_accents.priority)
        self.assertEqual(with_accents.score, without_accents.score)

    def test_detects_error_code_and_quantitative_and_deductive_signals(self) -> None:
        err_res = self.analyzer.analyze('ERR-1002: Unable to find item ID for item "P10_MI_ITEM".')
        self.assertIn("error_code_detected", {s.name for s in err_res.signals})

        fin_res = self.analyzer.analyze(
            "Fixed costs $45,000 USD, price $120 USD, variable cost $75 USD, "
            "10% reduction, how many units to reach $30,000 USD monthly profit?"
        )
        self.assertIn("quantitative_reasoning", {s.name for s in fin_res.signals})

        ded_res = self.analyzer.analyze(
            "Five houses are in a row. The Brit lives in the red house. The Swede has dogs. "
            "The green house is next to the white house. Who owns the fish? Explain step by step."
        )
        self.assertIn("deductive_reasoning", {s.name for s in ded_res.signals})

    def test_long_translation_with_tone_not_penalized_as_trivial(self) -> None:
        prompt = (
            "Traducción con adaptación de tono: Traduce este correo al inglés profesional y formal, "
            "suavizando el reclamo para mantener una buena relación comercial: "
            "'Necesitamos que arreglen el fallo del servidor hoy mismo.'"
        )
        result = self.analyzer.analyze(prompt)
        self.assertNotIn("low_complexity_terms", {s.name for s in result.signals})

    def test_rejects_empty_or_whitespace_input(self) -> None:
        with self.assertRaises(InvalidInputError):
            self.analyzer.analyze("    \n\t  ")

    def test_rejects_oversized_input(self) -> None:
        huge = "a" * (self.config.max_input_chars + 1)
        with self.assertRaises(InvalidInputError):
            self.analyzer.analyze(huge)

    def test_heuristic_confidence_is_honest_without_signals(self) -> None:
        no_signal = self.analyzer.analyze("Explain why the sky appears blue during midday.")
        self.assertEqual(no_signal.signals, ())
        self.assertLess(no_signal.confidence, 0.55)

        strong = self.analyzer.analyze(
            "Critical production outage with error 500, deadlock, and architecture failure."
        )
        self.assertLessEqual(strong.confidence, 0.85)


if __name__ == "__main__":
    unittest.main()
