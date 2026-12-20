"""Tests verifying packaged default JSON configs via importlib.resources and wheel portability."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.analyzers.semantic import load_semantic_config
from local_ai_router.config import load_config
from local_ai_router.memory.config import load_memory_config
from local_ai_router.paths import find_repo_root, get_cache_root, get_data_root
from local_ai_router.providers.config import load_providers_config


class TestPackagingAndDefaults(unittest.TestCase):
    def test_packaged_defaults_match_repo_configs(self) -> None:
        repo = find_repo_root()
        self.assertIsNotNone(repo)
        assert repo is not None
        defaults_dir = repo / "src" / "local_ai_router" / "defaults"
        for filename in ("rules.json", "semantic_examples.json", "providers.json", "memory.json"):
            repo_data = json.loads((repo / "config" / filename).read_text(encoding="utf-8"))
            pkg_data = json.loads((defaults_dir / filename).read_text(encoding="utf-8"))
            self.assertEqual(
                pkg_data,
                repo_data,
                f"Packaged default '{filename}' drifted from 'config/{filename}'.",
            )

    def test_loaders_use_packaged_resources_when_outside_repo_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_patch = {
                "PAI_HOME": str(Path(tmpdir) / "data"),
                "PAI_CACHE_DIR": str(Path(tmpdir) / "cache"),
            }
            with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch(
                "local_ai_router.paths.find_repo_root", return_value=None
            ), mock.patch("local_ai_router.memory.config.find_repo_root", return_value=None):
                cfg = load_config()
                sem = load_semantic_config()
                prov = load_providers_config()
                mem = load_memory_config()

                self.assertTrue(cfg.source_path.startswith("package://"))
                self.assertTrue(sem.source_path.startswith("package://"))
                self.assertTrue(prov.source_path.startswith("package://"))
                self.assertTrue(mem.source_path.startswith("package://"))
                self.assertEqual(get_data_root(), (Path(tmpdir) / "data").resolve())
                self.assertEqual(get_cache_root(), (Path(tmpdir) / "cache").resolve())
                self.assertEqual(mem.vault_dir, (Path(tmpdir) / "data" / "memory").resolve())
                self.assertEqual(mem.index_db_path, (Path(tmpdir) / "cache" / "memory_index.db").resolve())


if __name__ == "__main__":
    unittest.main()
