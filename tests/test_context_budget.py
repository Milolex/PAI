"""Unit tests for Block 3: ContextAssembler, calibrated token estimation, single-resident RAM policy, and 16GB server profile."""

from __future__ import annotations

import copy
import io
import json
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.exceptions import ConfigError
from local_ai_router.models import ChatMessage, Priority
from local_ai_router.providers.config import (
    DEFAULT_PROVIDERS_CONFIG_PATH,
    load_providers_config,
    load_providers_config_from_dict,
)
from local_ai_router.providers.context import ContextAssembler, estimate_tokens_conservative
from local_ai_router.providers.ollama import OllamaProvider
from local_ai_router.router import AIRouter


class _FakeHTTPResponse:
    def __init__(self, body_bytes: bytes) -> None:
        self._stream = io.BytesIO(body_bytes)

    def read(self) -> bytes:
        return self._stream.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestContextAssemblerAndTokenEstimator(unittest.TestCase):
    def test_conservative_estimator_penalizes_json_and_dense_punctuation(self) -> None:
        english = "Write a clean Python function that returns even numbers from a list of integers."
        json_text = '{"users":[{"id":1,"name":"Sofía","roles":["admin","dev"]},{"id":2,"active":true}]}'
        dense_punct = ":::{{{[[[(())))]]]}}}===!=<=>>=&&||@#$%^&*+~`?/:;" * 4

        eng_ratio = estimate_tokens_conservative(english) / (len(english) / 4.0)
        json_ratio = estimate_tokens_conservative(json_text) / (len(json_text) / 4.0)
        punct_ratio = estimate_tokens_conservative(dense_punct) / (len(dense_punct) / 4.0)

        self.assertGreaterEqual(eng_ratio, 1.0)
        self.assertGreater(json_ratio, eng_ratio)
        self.assertGreater(punct_ratio, 1.8)

    def test_estimator_covers_digits_and_mixed_identifiers_conservatively(self) -> None:
        import random
        import string

        rng = random.Random(6007)
        identifiers = "Review these synthetic variable names: " + " ".join(
            "".join(rng.choice(string.ascii_letters) for _ in range(18)) for _ in range(50)
        )
        numbers = "Inspect these synthetic record numbers: " + " ".join(
            "".join(rng.choice(string.digits) for _ in range(24)) for _ in range(50)
        )

        # Digits are tokenized ~1 tok/digit in Qwen2.5/Qwen3 BPE (50 * 24 = 1200 digits)
        self.assertGreaterEqual(estimate_tokens_conservative(numbers), 1200)
        # 50 random 18-char mixed-case identifiers (900 chars) fragment heavily (~0.65-0.90 tok/char)
        self.assertGreaterEqual(estimate_tokens_conservative(identifiers), 650)

    def test_custom_exact_token_counter_reports_exact_mode(self) -> None:
        default_res = ContextAssembler().assemble(
            system_prompt="rules",
            user_prompt="hello",
            num_ctx=512,
            max_tokens=128,
        )
        self.assertEqual(default_res.token_counting_mode, "heuristic-conservative")
        self.assertEqual(default_res.to_dict()["token_counting_mode"], "heuristic-conservative")

        exact_res = ContextAssembler(token_counter=lambda s: max(1, len(s.split()))).assemble(
            system_prompt="rules",
            user_prompt="hello world",
            num_ctx=512,
            max_tokens=128,
        )
        self.assertEqual(exact_res.token_counting_mode, "exact-counter")
        self.assertEqual(exact_res.to_dict()["token_counting_mode"], "exact-counter")

    def test_assembler_preserves_system_and_user_while_dropping_oldest_history(self) -> None:
        assembler = ContextAssembler()
        history = [
            ChatMessage(role="user", content="Turn 1 old context " + ("alpha " * 60)),
            ChatMessage(role="assistant", content="Reply 1 old answer " + ("beta " * 60)),
            ChatMessage(role="user", content="Turn 2 middle context " + ("gamma " * 60)),
            ChatMessage(role="assistant", content="Reply 2 middle answer " + ("delta " * 60)),
            ChatMessage(role="user", content="Turn 3 recent question"),
            ChatMessage(role="assistant", content="Reply 3 recent answer"),
        ]
        result = assembler.assemble(
            system_prompt="IMMUTABLE_SYSTEM_RULES",
            user_prompt="Final current user question?",
            num_ctx=512,
            max_tokens=200,
            history=history,
            max_history_turns=6,
            memory_context="Short relevant personal note.",
        )

        self.assertEqual(result.messages[0]["role"], "system")
        self.assertIn("IMMUTABLE_SYSTEM_RULES", result.messages[0]["content"])
        self.assertEqual(result.messages[-1]["role"], "user")
        self.assertIn("Final current user question?", result.messages[-1]["content"])
        self.assertGreater(result.dropped_history_messages, 0)
        self.assertTrue(result.degraded)
        self.assertLessEqual(result.estimated_input_tokens, result.input_budget + 16)
        # First history message (if any kept) must always start with role='user'
        middle = result.messages[1:-1]
        if middle:
            self.assertEqual(middle[0]["role"], "user")

    def test_assembler_handles_high_tier_4096_without_overflow(self) -> None:
        assembler = ContextAssembler()
        huge_memory = "\n".join(f"- Fact {i}: PostgreSQL 16 indexing and replication detail." for i in range(80))
        huge_history = [
            ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"Message {i}: " + ("code_token() " * 40))
            for i in range(12)
        ]

        result = assembler.assemble(
            system_prompt="You are PAI senior architect.",
            user_prompt="Design a resilient event pipeline for 5M concurrent users.",
            num_ctx=4096,
            max_tokens=2048,
            history=huge_history,
            max_history_turns=6,
            memory_context=huge_memory,
        )

        self.assertEqual(result.input_budget, 4096 - 2048 - 32)
        self.assertIn("You are PAI senior architect.", result.messages[0]["content"])
        self.assertIn("5M concurrent users", result.messages[-1]["content"])
        self.assertEqual(result.messages[-1]["content"].count("<personal_memory>"), 1)
        self.assertEqual(result.messages[-1]["content"].count("</personal_memory>"), 1)
        self.assertLessEqual(result.estimated_input_tokens, result.input_budget)
        self.assertLessEqual(result.estimated_input_tokens + result.max_tokens, result.num_ctx)

    def test_assembler_rejects_oversized_system_and_impossible_windows(self) -> None:
        assembler = ContextAssembler()
        with self.assertRaises(ConfigError):
            assembler.assemble(
                system_prompt="IMMUTABLE " * 1500,
                user_prompt="hello",
                num_ctx=512,
                max_tokens=200,
            )
        with self.assertRaises(ConfigError):
            assembler.assemble(
                system_prompt="rules",
                user_prompt="hello",
                num_ctx=128,
                max_tokens=128,
            )

    def test_assembler_strictly_caps_near_limit_memory_and_normalizes_history_roles(self) -> None:
        assembler = ContextAssembler()
        tight = assembler.assemble(
            system_prompt="rules",
            user_prompt="question",
            memory_context="note " * 3000,
            num_ctx=512,
            max_tokens=200,
        )
        self.assertLessEqual(tight.estimated_input_tokens + tight.max_tokens, tight.num_ctx)
        self.assertLessEqual(tight.estimated_input_tokens, tight.input_budget)

        # Consecutive same-role messages in arbitrary history must normalize to strict alternation
        messy_history = [
            ChatMessage(role="user", content="first part"),
            ChatMessage(role="user", content="second part"),
            ChatMessage(role="assistant", content="assistant reply"),
            ChatMessage(role="user", content="dangling unanswered turn"),
        ]
        res = assembler.assemble(
            system_prompt="rules",
            user_prompt="now",
            num_ctx=4096,
            max_tokens=100,
            history=messy_history,
        )
        roles = [m["role"] for m in res.messages[1:]]
        self.assertEqual(roles, ["user", "assistant", "user"])
        self.assertIn("first part", res.messages[1]["content"])
        self.assertIn("second part", res.messages[1]["content"])

    def test_single_resident_model_policy_avoids_loading_second_model_for_summary(self) -> None:
        chat_models_called: list[str] = []
        tags_calls = 0

        raw = json.loads(DEFAULT_PROVIDERS_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg_data = copy.deepcopy(raw)
        cfg_data["ollama"]["single_resident_model"] = True
        cfg_data["ollama"]["tiers"]["HIGH PRIORITY"]["enabled"] = True
        cfg = load_providers_config_from_dict(cfg_data).ollama

        def fake_urlopen(req, timeout=None):
            nonlocal tags_calls
            if req.full_url.endswith("/api/tags"):
                tags_calls += 1
                return _FakeHTTPResponse(
                    json.dumps({"models": [{"name": "qwen2.5:3b"}, {"name": "qwen2.5-coder:7b"}]}).encode("utf-8")
                )
            if req.full_url.endswith("/api/chat"):
                body = json.loads(req.data.decode("utf-8"))
                chat_models_called.append(body["model"])
                return _FakeHTTPResponse(
                    json.dumps({"message": {"content": "- Bullet summary"}, "done": True}).encode("utf-8")
                )
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        provider = OllamaProvider(config=cfg, urlopen_fn=fake_urlopen)
        router = AIRouter(mode="heuristic", provider=provider, auto_capture_uncertain=False, enable_memory=False)

        # 1. LOW generation loads qwen2.5:3b -> summarize_turns reuses qwen2.5:3b directly (0 extra /api/tags calls)
        router.execute("Hello")
        tags_after_low = tags_calls
        summary = provider.summarize_turns("", [ChatMessage(role="user", content="Hi")])
        self.assertEqual(summary, "- Bullet summary")
        self.assertEqual(chat_models_called[-1], "qwen2.5:3b")
        self.assertEqual(tags_calls, tags_after_low)

        # 2. HIGH generation loads qwen2.5-coder:7b -> summarize_turns skips LLM (returns "") so 3B is NEVER loaded!
        router.execute("Urgent: production architecture outage with error 500 and deadlock.")
        calls_before_heavy_summary = len(chat_models_called)
        heavy_summary = provider.summarize_turns("", [ChatMessage(role="user", content="Critical trace")])
        self.assertEqual(heavy_summary, "")
        self.assertEqual(len(chat_models_called), calls_before_heavy_summary)

    def test_16gb_server_example_profile_loads_cleanly(self) -> None:
        server_profile = DEFAULT_PROVIDERS_CONFIG_PATH.with_name("providers.16gb-server.example.json")
        cfg = load_providers_config(server_profile)
        self.assertEqual(cfg.default_provider, "ollama")
        self.assertTrue(cfg.ollama.single_resident_model)
        self.assertFalse(cfg.ollama.allow_remote_host)
        self.assertTrue(cfg.ollama.tiers[Priority.HIGH].enabled)
        self.assertEqual(cfg.ollama.tiers[Priority.HIGH].num_ctx, 8192)


if __name__ == "__main__":
    unittest.main()
