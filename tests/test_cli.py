"""Pruebas de integración para la interfaz de consola (CLI)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.cli import main


class TestCLI(unittest.TestCase):
    def test_only_priority_flag(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        code = main(["--mode", "heuristic", "--only-priority", "Hola"], stdout=out, stderr=err)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), "BAJA PRIORIDAD")
        self.assertEqual(err.getvalue(), "")

    def test_json_output_mode(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        code = main(
            ["--mode", "heuristic", "--json", "Urgente: servicio caído en producción con error 500"],
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["priority"], "ALTA PRIORIDAD")
        self.assertEqual(payload["target"]["route_id"], "local-tier-3")

    def test_piped_stdin_mode(self) -> None:
        inp = io.StringIO("Compara REST vs GraphQL y analiza los tradeoffs.")
        out = io.StringIO()
        err = io.StringIO()
        code = main(["--mode", "heuristic", "--only-priority"], stdin=inp, stdout=out, stderr=err)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), "MEDIANA PRIORIDAD")

    def test_file_input_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_file = Path(tmpdir) / "prompt.txt"
            prompt_file.write_text(
                "Necesito diseñar la arquitectura de un sistema distribuido con alta disponibilidad.",
                encoding="utf-8",
            )
            out = io.StringIO()
            err = io.StringIO()
            code = main(
                ["--mode", "heuristic", "--file", str(prompt_file), "--only-priority"],
                stdout=out,
                stderr=err,
            )
            self.assertEqual(code, 0)
            self.assertEqual(out.getvalue().strip(), "ALTA PRIORIDAD")

    def test_interactive_repl_commands(self) -> None:
        class _FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        inp = _FakeTTY(":config\nHola\n:quit\n")
        out = io.StringIO()
        err = io.StringIO()
        code = main(["--mode", "heuristic", "--no-color"], stdin=inp, stdout=out, stderr=err)
        self.assertEqual(code, 0)
        rendered = out.getvalue()
        self.assertIn("Configuración:", rendered)
        self.assertIn("Modo activo  : heuristic", rendered)
        self.assertIn("BAJA PRIORIDAD", rendered)

    def test_error_on_missing_config(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        code = main(["--mode", "heuristic", "--config", "/no/existe.json", "Hola"], stdout=out, stderr=err)
        self.assertEqual(code, 2)
        self.assertIn("Error de configuración", err.getvalue())


if __name__ == "__main__":
    unittest.main()
