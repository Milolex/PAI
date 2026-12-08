"""Unit tests for strict JSON configuration loading and validation."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_ai_router.config import DEFAULT_CONFIG_PATH, load_config, load_config_from_dict
from local_ai_router.exceptions import ConfigError
from local_ai_router.models import Priority


class TestConfig(unittest.TestCase):
    def test_loads_default_config(self) -> None:
        config = load_config()
        self.assertEqual(set(config.routes.keys()), set(Priority))
        self.assertLess(config.thresholds.medium_min, config.thresholds.high_min)

    def test_rejects_missing_file(self) -> None:
        with self.assertRaises(ConfigError):
            load_config("/nonexistent/path/rules.json")

    def test_rejects_inverted_thresholds(self) -> None:
        raw = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        broken = copy.deepcopy(raw)
        broken["thresholds"]["medium_min"] = 70
        broken["thresholds"]["high_min"] = 50
        with self.assertRaises(ConfigError):
            load_config_from_dict(broken)

    def test_rejects_missing_route_for_priority(self) -> None:
        raw = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        broken = copy.deepcopy(raw)
        del broken["routes"]["HIGH PRIORITY"]
        with self.assertRaises(ConfigError):
            load_config_from_dict(broken)


if __name__ == "__main__":
    unittest.main()
