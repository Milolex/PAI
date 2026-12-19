"""Unit and integration tests for Obsidian-style Markdown vault, SQLite FTS5+ONNX store, and rolling session memory."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.analyzers.embeddings import EmbeddingBackend, l2_normalize
from local_ai_router.cli import run_interactive
from local_ai_router.exceptions import ConfigError, InvalidInputError
from local_ai_router.memory import (
    DEFAULT_MEMORY_CONFIG_PATH,
    RollingSummaryConfig,
    SQLiteMemoryStore,
    SessionMemory,
    load_memory_config,
    load_memory_config_from_dict,
    parse_markdown_file,
    write_markdown_note,
)
from local_ai_router.models import ChatMessage, Priority
from local_ai_router.providers.config import load_providers_config
from local_ai_router.providers.ollama import OllamaProvider
from local_ai_router.router import AIRouter


class _TopicVectorBackend(EmbeddingBackend):
    """Deterministic 4D backend separating postgres, python, pai, and greetings cleanly."""

    def __init__(self) -> None:
        self.embed_calls = 0

    @property
    def model_name(self) -> str:
        return "fake/memory-embedder"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_calls += 1
        out: list[list[float]] = []
        for text in texts:
            low = text.lower()
            v = [0.05, 0.05, 0.05, 0.05]
            if any(w in low for w in ("postgres", "database", "sql", "migration")):
                v[0] += 1.0
            if any(w in low for w in ("python", "typing", "dataclass", "pytest", "unittest")):
                v[1] += 1.0
            if any(w in low for w in ("pai", "router", "ollama", "onnx")):
                v[2] += 1.0
            if any(w in low for w in ("hello", "hola", "weather", "clima")):
                v[3] += 1.0
            out.append(l2_normalize(v))
        return out


def _make_memory_config(tmp_path: Path, *, min_score: float = 0.42):
    return load_memory_config_from_dict(
        {
            "version": "1.0",
            "enabled": True,
            "vault_dir": str(tmp_path / "vault"),
            "index_db_path": str(tmp_path / "index.db"),
            "profile_file": "profile.md",
            "profile_max_tokens": 120,
            "top_k": 3,
            "min_relevance_score": min_score,
            "conflict_similarity_threshold": 0.78,
            "graph_hops": 1,
            "recency_half_life_days": 90,
            "tier_token_budgets": {
                "LOW PRIORITY": 350,
                "MEDIUM PRIORITY": 700,
                "HIGH PRIORITY": 1100,
            },
            "rolling_summary": {
                "enabled": True,
                "trigger_overflow_turns": 2,
                "max_summary_chars": 500,
            },
        },
        base_dir=tmp_path,
    )


class _FakeHTTPResponse:
    def __init__(self, body_bytes: bytes) -> None:
        self._stream = io.BytesIO(body_bytes)

    def read(self) -> bytes:
        return self._stream.read()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestObsidianMarkdownAndSQLiteStore(unittest.TestCase):
    def test_parses_frontmatter_wikilinks_and_heading_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vault = Path(tmpdir)
            note_file = vault / "projects" / "pai.md"
            note_file.parent.mkdir(parents=True, exist_ok=True)
            note_file.write_text(
                "---\n"
                "title: PAI Core\n"
                "tags: [ai, local]\n"
                "status: active\n"
                "updated_at: 2026-12-13\n"
                "---\n\n"
                "# PAI Core\n\n"
                "## Architecture\n"
                "Uses hybrid routing with [[knowledge/python-style|Python Style]] and [[profile]].\n\n"
                "## Hardware\n"
                "Optimized for 8 GB RAM laptops.\n",
                encoding="utf-8",
            )
            parsed = parse_markdown_file(note_file, vault)
            self.assertEqual(parsed.note_id, "projects/pai")
            self.assertEqual(parsed.title, "PAI Core")
            self.assertEqual(parsed.tags, ("ai", "local"))
            self.assertEqual(parsed.links, ("knowledge/python-style", "profile"))
            self.assertTrue(parsed.is_active)
            self.assertEqual(len(parsed.chunks), 2)
            self.assertEqual(parsed.chunks[0].heading, "Architecture")
            self.assertEqual(parsed.chunks[1].heading, "Hardware")

    def test_incremental_sync_skips_unchanged_and_excludes_archived(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_memory_config(tmp)
            backend = _TopicVectorBackend()
            store = SQLiteMemoryStore(cfg, embedding_backend=backend)

            write_markdown_note(cfg.vault_dir, title="Database Choice", content="We use PostgreSQL 16.", folder="notes")
            archived = cfg.vault_dir / "notes" / "old.md"
            archived.write_text(
                "---\ntitle: Old\nstatus: archived\nupdated_at: 2024-01-01\n---\nLegacy MySQL note.\n",
                encoding="utf-8",
            )

            s1 = store.sync_vault()
            self.assertEqual(s1.indexed_notes, 1)
            self.assertEqual(s1.unchanged_notes, 0)
            calls_after_first = backend.embed_calls

            # Second sync without file changes must not re-embed
            s2 = store.sync_vault()
            self.assertEqual(s2.indexed_notes, 0)
            self.assertEqual(s2.unchanged_notes, 1)
            self.assertEqual(backend.embed_calls, calls_after_first)

            # Deleting the note removes it from SQLite index
            (cfg.vault_dir / "notes" / "database-choice.md").unlink()
            s3 = store.sync_vault()
            self.assertEqual(s3.removed_notes, 1)
            self.assertEqual(s3.total_chunks, 0)

    def test_hybrid_search_wikilink_hop_threshold_and_recency(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_memory_config(tmp, min_score=0.45)
            backend = _TopicVectorBackend()
            store = SQLiteMemoryStore(cfg, embedding_backend=backend)

            # Profile note
            (cfg.vault_dir).mkdir(parents=True, exist_ok=True)
            (cfg.vault_dir / "profile.md").write_text(
                "---\ntitle: Profile\nstatus: active\nupdated_at: 2026-12-13\n---\nDeveloper using Python.\n",
                encoding="utf-8",
            )
            # Older vs newer database notes with equivalent topic text (recency must rank newer first)
            (cfg.vault_dir / "notes").mkdir(parents=True, exist_ok=True)
            (cfg.vault_dir / "notes" / "db-old.md").write_text(
                "---\ntitle: DB Old\nstatus: active\nupdated_at: 2022-01-01\n---\n"
                "We use Postgres 12 for database migrations. See [[projects/pai]].\n",
                encoding="utf-8",
            )
            (cfg.vault_dir / "notes" / "db-new.md").write_text(
                "---\ntitle: DB New\nstatus: active\nupdated_at: 2026-12-13\n---\n"
                "We use Postgres 16 for database migrations. See [[projects/pai]].\n",
                encoding="utf-8",
            )
            # Linked note (only matches via [[projects/pai]] 1-hop traversal!)
            (cfg.vault_dir / "projects").mkdir(parents=True, exist_ok=True)
            (cfg.vault_dir / "projects" / "pai.md").write_text(
                "---\ntitle: PAI Project\nstatus: active\nupdated_at: 2026-12-13\n---\n"
                "Local router powered by ONNX and Ollama.\n",
                encoding="utf-8",
            )

            store.sync_vault()

            # Relevant query retrieves newer DB note first AND brings linked projects/pai via 1-hop!
            res = store.retrieve("How do we handle Postgres database migrations?", priority=Priority.MEDIUM)
            self.assertTrue(res.profile_text)
            self.assertGreaterEqual(len(res.hits), 2)
            self.assertEqual(res.hits[0].note_id, "notes/db-new")
            linked_hits = [h for h in res.hits if h.via_link]
            self.assertTrue(any(h.note_id == "projects/pai" for h in linked_hits))
            self.assertLessEqual(res.total_tokens, res.token_budget)

            # Unrelated greeting should return 0 search hits (no noisy injection!)
            trivial = store.retrieve("Hello, how is the weather?", priority=Priority.LOW, include_profile=False)
            self.assertEqual(len(trivial.hits), 0)
            self.assertEqual(trivial.formatted_context, "")

    def test_conflict_detection_and_update_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_memory_config(tmp)
            backend = _TopicVectorBackend()
            store = SQLiteMemoryStore(cfg, embedding_backend=backend)

            first = store.remember("Our backend database uses PostgreSQL 15 with SQL migrations.")
            self.assertEqual(first.action, "created")

            # Similar fact triggers conflict detection instead of silently duplicating
            conflict = store.remember("We upgraded our backend database to PostgreSQL 16 for SQL migrations.")
            self.assertEqual(conflict.action, "conflict")
            self.assertEqual(conflict.conflicts[0].note_id, first.note_id)

            # Updating existing note promotes new content and archives old body under Previous / Superseded
            updated = store.remember(
                "Upgraded to PostgreSQL 16.",
                update_note_id=first.note_id,
            )
            self.assertEqual(updated.action, "updated")
            self.assertEqual(store.stats()["notes_count"], 1)

            raw_md = Path(updated.file_path).read_text(encoding="utf-8")
            self.assertIn("Upgraded to PostgreSQL 16.", raw_md)
            self.assertIn("## Previous / Superseded", raw_md)
            self.assertIn("PostgreSQL 15", raw_md)

            # RAG retrieval only returns active truth (superseded section is excluded from indexed chunks)
            retrieved = store.retrieve("PostgreSQL database", priority=Priority.MEDIUM, include_profile=False)
            self.assertEqual(len(retrieved.hits), 1)
            self.assertIn("PostgreSQL 16", retrieved.hits[0].content)
            self.assertNotIn("PostgreSQL 15", retrieved.hits[0].content)

    def test_vault_override_isolates_sqlite_index_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vault_a = tmp / "vault_a"
            vault_b = tmp / "vault_b"
            cfg_a = load_memory_config(DEFAULT_MEMORY_CONFIG_PATH, vault_dir_override=vault_a)
            cfg_b = load_memory_config(DEFAULT_MEMORY_CONFIG_PATH, vault_dir_override=vault_b)

            self.assertNotEqual(cfg_a.index_db_path, cfg_b.index_db_path)
            backend = _TopicVectorBackend()
            try:
                store_a = SQLiteMemoryStore(cfg_a, embedding_backend=backend)
                store_b = SQLiteMemoryStore(cfg_b, embedding_backend=backend)

                store_a.remember("Vault A uses PostgreSQL 16.", title="Vault A DB")
                store_b.remember("Vault B uses Python dataclasses.", title="Vault B Stack")

                res_a = store_a.retrieve("PostgreSQL database", priority=Priority.MEDIUM, include_profile=False)
                res_b = store_b.retrieve("Python dataclasses", priority=Priority.MEDIUM, include_profile=False)

                self.assertTrue(any("PostgreSQL 16" in h.content for h in res_a.hits))
                self.assertFalse(any("Vault B" in h.title for h in res_a.hits))
                self.assertTrue(any("dataclasses" in h.content for h in res_b.hits))
                self.assertFalse(any("Vault A" in h.title for h in res_b.hits))
            finally:
                for p in (cfg_a.index_db_path, cfg_b.index_db_path):
                    for suffix in ("", "-wal", "-shm"):
                        candidate = Path(str(p) + suffix)
                        if candidate.exists():
                            candidate.unlink()

    def test_path_traversal_and_symlink_escape_are_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_memory_config(tmp)
            store = SQLiteMemoryStore(cfg, embedding_backend=_TopicVectorBackend())
            cfg.vault_dir.mkdir(parents=True, exist_ok=True)

            # Reject path traversal in folder and update_note_id
            with self.assertRaises(InvalidInputError):
                store.remember("Escape attempt", folder="../outside")
            with self.assertRaises(InvalidInputError):
                store.remember("Escape attempt", folder="/tmp")
            with self.assertRaises(InvalidInputError):
                store.remember("Escape update", update_note_id="../../etc/passwd")

            # Symlink inside vault pointing outside must be ignored during sync
            outside_secret = tmp / "outside_secret.md"
            outside_secret.write_text("# Secret\nAPI_KEY=super-secret-postgres-token\n", encoding="utf-8")
            link_path = cfg.vault_dir / "escape_link.md"
            link_path.symlink_to(outside_secret)

            stats = store.sync_vault()
            self.assertEqual(stats.indexed_notes, 0)

    def test_no_ai_tag_excludes_note_from_indexing_and_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_memory_config(tmp)
            cfg.vault_dir.mkdir(parents=True, exist_ok=True)
            (cfg.vault_dir / "secrets.md").write_text(
                "---\ntitle: Private Credentials\ntags: [personal, no_ai]\nstatus: active\nupdated_at: 2026-12-19\n---\n"
                "Postgres production password is DO_NOT_SHARE.\n",
                encoding="utf-8",
            )
            (cfg.vault_dir / "public.md").write_text(
                "---\ntitle: Public DB Note\ntags: [db]\nstatus: active\nupdated_at: 2026-12-19\n---\n"
                "We prefer Postgres 16 for local dev.\n",
                encoding="utf-8",
            )
            store = SQLiteMemoryStore(cfg, embedding_backend=_TopicVectorBackend())
            stats = store.sync_vault()
            self.assertEqual(stats.indexed_notes, 1)

            res = store.retrieve("Postgres password", priority=Priority.HIGH, include_profile=False)
            self.assertFalse(any("DO_NOT_SHARE" in h.content for h in res.hits))

    def test_fts5_adversarial_query_syntax_never_crashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_memory_config(tmp)
            store = SQLiteMemoryStore(cfg, embedding_backend=None)
            store.remember("PostgreSQL migrations guide", title="DB Guide")
            for bad_query in (
                'AND OR NOT NEAR "unbalanced (parens) * : ^',
                "SELECT * FROM notes; DROP TABLE chunks;--",
                "'''\"\"\"(((***)))",
            ):
                res = store.retrieve(bad_query, priority=Priority.LOW, include_profile=False)
                self.assertIsNotNone(res)

    def test_fts_only_positive_and_negative_control_in_small_vault(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_memory_config(tmp)
            cfg.vault_dir.mkdir(parents=True, exist_ok=True)
            (cfg.vault_dir / "public.md").write_text(
                "---\ntitle: Public Note\ntags: [dev]\nstatus: active\nupdated_at: 2026-12-19\n---\n"
                "Usamos Python y PostgreSQL.\n",
                encoding="utf-8",
            )
            store = SQLiteMemoryStore(cfg, embedding_backend=None)
            store.sync_vault()

            pos = store.retrieve("Python PostgreSQL", priority=Priority.MEDIUM, include_profile=False)
            self.assertEqual(len(pos.hits), 1)
            self.assertEqual(pos.hits[0].note_id, "public")

            neg = store.retrieve("Kubernetes Terraform", priority=Priority.MEDIUM, include_profile=False)
            self.assertEqual(len(neg.hits), 0)

    def test_vault_meta_rejects_mismatched_vault_sharing_same_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shared_db = tmp / "shared.db"
            cfg_a = load_memory_config_from_dict(
                {"vault_dir": str(tmp / "vault_a"), "index_db_path": str(shared_db)},
                base_dir=tmp,
            )
            cfg_b = load_memory_config_from_dict(
                {"vault_dir": str(tmp / "vault_b"), "index_db_path": str(shared_db)},
                base_dir=tmp,
            )
            SQLiteMemoryStore(cfg_a, embedding_backend=None)
            with self.assertRaises(ConfigError):
                SQLiteMemoryStore(cfg_b, embedding_backend=None)

    def test_no_ai_tag_added_mid_session_takes_effect_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_memory_config(tmp)
            cfg.vault_dir.mkdir(parents=True, exist_ok=True)
            note_file = cfg.vault_dir / "dynamic.md"
            note_file.write_text(
                "---\ntitle: Dynamic\ntags: [dev]\nstatus: active\nupdated_at: 2026-12-19\n---\n"
                "Postgres migration plan.\n",
                encoding="utf-8",
            )
            store = SQLiteMemoryStore(cfg, embedding_backend=_TopicVectorBackend())
            store.sync_vault()
            self.assertTrue(store.retrieve("Postgres migration", include_profile=False).hits)

            # User adds `no_ai` without calling sync_vault()
            note_file.write_text(
                "---\ntitle: Dynamic\ntags: [no_ai]\nstatus: active\nupdated_at: 2026-12-19\n---\n"
                "Postgres migration plan.\n",
                encoding="utf-8",
            )
            self.assertFalse(store.retrieve("Postgres migration", include_profile=False).hits)


class TestRollingSessionMemory(unittest.TestCase):
    def test_background_rolling_summary_and_reset(self) -> None:
        summary_calls: list[int] = []

        def fake_summarizer(prev: str, batch: Sequence[ChatMessage]) -> str:
            summary_calls.append(len(batch))
            return f"Condensed {len(batch)} messages (prev={bool(prev)})."

        session = SessionMemory(
            max_history_turns=2,
            rolling_config=RollingSummaryConfig(
                enabled=True,
                trigger_overflow_turns=2,
                max_summary_chars=400,
            ),
            summarizer_fn=fake_summarizer,
        )

        # Add 4 turns -> turns 1 and 2 overflow (trigger_overflow_turns=2), firing background summary
        for i in range(1, 5):
            session.add_turn(f"user message {i}", f"assistant reply {i}")

        session.wait_for_summary(timeout=3.0)
        self.assertEqual(session.turn_count, 2)
        self.assertEqual(summary_calls, [4])
        self.assertIn("Condensed 4 messages", session.rolling_summary)

        # Reset clears both turns and rolling summary
        session.reset()
        self.assertEqual(session.turn_count, 0)
        self.assertEqual(session.rolling_summary, "")

    def test_session_memory_preserves_in_flight_batch_when_worker_is_slow(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def slow_summarizer(prev: str, batch: Sequence[ChatMessage]) -> str:
            started.set()
            release.wait(timeout=5.0)
            return "Finished late summary"

        session = SessionMemory(
            max_history_turns=1,
            rolling_config=RollingSummaryConfig(
                enabled=True,
                trigger_overflow_turns=1,
                max_summary_chars=500,
            ),
            summarizer_fn=slow_summarizer,
        )
        session.add_turn("unique-turn-1-fact", "reply-1")
        session.add_turn("turn-2", "reply-2")  # Evicts turn 1 and starts slow worker
        self.assertTrue(started.wait(timeout=2.0))

        # Force immediate fallback path by waiting 0s on the blocked worker
        session._summarizer_fn = None  # Avoid blocking again inside build_session_summary_text
        orig_wait = session.wait_for_summary
        session.wait_for_summary = lambda timeout=0.0: orig_wait(timeout=0.01)  # type: ignore[method-assign]
        try:
            # While worker is blocked, pending fact must remain visible to next chat turn AND export
            self.assertIn("unique-turn-1-fact", session.format_summary_block())
            summary_text = session.build_session_summary_text()
            self.assertIn("unique-turn-1-fact", summary_text)
            self.assertIn("turn-2", summary_text)
        finally:
            release.set()
            orig_wait(timeout=3.0)


class TestRouterAndCLIMemoryIntegration(unittest.TestCase):
    def test_memory_context_injected_into_ollama_and_repl_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mem_cfg = _make_memory_config(tmp)
            backend = _TopicVectorBackend()
            store = SQLiteMemoryStore(mem_cfg, embedding_backend=backend)
            store.remember("Project PAI uses Python 3.9+ with dataclasses and unittest.", title="Python Stack")

            captured_payloads: list[list[dict[str, str]]] = []

            def fake_urlopen(req, timeout=None):
                if req.full_url.endswith("/api/tags"):
                    return _FakeHTTPResponse(json.dumps({"models": [{"name": "qwen2.5:3b"}]}).encode("utf-8"))
                if req.full_url.endswith("/api/chat"):
                    body = json.loads(req.data.decode("utf-8"))
                    captured_payloads.append(body["messages"])
                    return _FakeHTTPResponse(
                        json.dumps({"message": {"content": "Noted!"}, "done": True}).encode("utf-8")
                    )
                raise AssertionError(f"Unexpected URL: {req.full_url}")

            provider = OllamaProvider(config=load_providers_config().ollama, urlopen_fn=fake_urlopen)
            router = AIRouter(
                mode="heuristic",
                provider=provider,
                memory_store=store,
                auto_capture_uncertain=False,
            )

            # Query matching Python memory -> untrusted memory stays OUT of role:system and inside <personal_memory>
            _, resp = router.execute("What Python typing style do I use?")
            self.assertEqual(resp.content, "Noted!")
            system_msg = captured_payloads[0][0]
            user_msg = captured_payloads[0][-1]
            self.assertEqual(system_msg["role"], "system")
            self.assertNotIn("dataclasses and unittest", system_msg["content"])
            self.assertEqual(user_msg["role"], "user")
            self.assertIn("<personal_memory>", user_msg["content"])
            self.assertIn("dataclasses and unittest", user_msg["content"])

            # Test REPL :memory, :remember, and :save-session commands
            inp = io.StringIO(":memory\n:remember We deploy on Apple Silicon 8 GB RAM.\n:quit\n")
            out = io.StringIO()
            err = io.StringIO()
            code = run_interactive(router, stream=False, stdin=inp, stdout=out, stderr=err)
            self.assertEqual(code, 0)
            rendered = out.getvalue()
            self.assertIn("Vault directory", rendered)
            self.assertIn("Saved new note", rendered)


if __name__ == "__main__":
    unittest.main()
