"""Integration tests for the console interface (CLI and interactive REPL)."""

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
        code = main(["--mode", "heuristic", "--no-auto-review", "--only-priority", "Hello"], stdout=out, stderr=err)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), "LOW PRIORITY")
        self.assertEqual(err.getvalue(), "")

    def test_json_output_mode(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        code = main(
            ["--mode", "heuristic", "--no-auto-review", "--json", "Urgent: production down with error 500"],
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["priority"], "HIGH PRIORITY")
        self.assertEqual(payload["target"]["route_id"], "local-tier-3")

    def test_piped_stdin_mode(self) -> None:
        inp = io.StringIO("Compare REST vs GraphQL and summarize the tradeoffs.")
        out = io.StringIO()
        err = io.StringIO()
        code = main(["--mode", "heuristic", "--no-auto-review", "--only-priority"], stdin=inp, stdout=out, stderr=err)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), "MEDIUM PRIORITY")

    def test_file_input_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_file = Path(tmpdir) / "prompt.txt"
            prompt_file.write_text(
                "Design a distributed system architecture with high availability and scalability.",
                encoding="utf-8",
            )
            out = io.StringIO()
            err = io.StringIO()
            code = main(
                ["--mode", "heuristic", "--no-auto-review", "--file", str(prompt_file), "--only-priority"],
                stdout=out,
                stderr=err,
            )
            self.assertEqual(code, 0)
            self.assertEqual(out.getvalue().strip(), "HIGH PRIORITY")

    def test_interactive_repl_commands(self) -> None:
        class _FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        inp = _FakeTTY(":config\nHello\n:quit\n")
        out = io.StringIO()
        err = io.StringIO()
        code = main(["--mode", "heuristic", "--no-auto-review", "--no-color"], stdin=inp, stdout=out, stderr=err)
        self.assertEqual(code, 0)
        rendered = out.getvalue()
        self.assertIn("Config     :", rendered)
        self.assertIn("Active mode: heuristic", rendered)
        self.assertIn("LOW PRIORITY", rendered)

    def test_error_on_missing_config(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        code = main(["--mode", "heuristic", "--config", "/nonexistent.json", "Hello"], stdout=out, stderr=err)
        self.assertEqual(code, 2)
        self.assertIn("Configuration error", err.getvalue())

    def test_private_mode_disables_memory_and_review_queue(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        code = main(["--mode", "heuristic", "--private", "--memory-stats"], stdout=out, stderr=err)
        self.assertEqual(code, 0)
        self.assertIn("Memory vault is disabled", out.getvalue())

    def test_single_shot_returns_nonzero_when_tier_is_skipped(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        code = main(
            [
                "--mode",
                "heuristic",
                "--provider",
                "ollama",
                "--private",
                "Compare PostgreSQL and MySQL and summarize pros and cons.",
            ],
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 1)
        self.assertIn("not enabled yet", out.getvalue())


if __name__ == "__main__":
    unittest.main()
