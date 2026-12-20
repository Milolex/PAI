"""Lightweight persistence for incremental learning and Active Learning review queue."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from local_ai_router.exceptions import ConfigError, InvalidInputError
from local_ai_router.models import Priority
from local_ai_router.paths import find_repo_root, get_cache_root, get_data_root

_REPO_ROOT = find_repo_root()
DEFAULT_LEARNED_PATH = (
    (_REPO_ROOT / "config" / "learned_examples.json")
    if _REPO_ROOT is not None
    else (get_data_root() / "learned_examples.json")
)
DEFAULT_REVIEW_QUEUE_PATH = get_cache_root() / "review_queue.jsonl"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, content: str) -> None:
    """Write atomically via temp file + os.replace to prevent corruption on interrupts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def parse_priority_alias(raw: str) -> Priority:
    """Parse English or Spanish priority aliases (low/1, medium/2, high/3) into Priority."""
    key = raw.strip().lower()
    mapping = {
        "1": Priority.LOW,
        "low": Priority.LOW,
        "low priority": Priority.LOW,
        "l": Priority.LOW,
        "baja": Priority.LOW,
        "b": Priority.LOW,
        "baja prioridad": Priority.LOW,
        "2": Priority.MEDIUM,
        "medium": Priority.MEDIUM,
        "med": Priority.MEDIUM,
        "medium priority": Priority.MEDIUM,
        "m": Priority.MEDIUM,
        "media": Priority.MEDIUM,
        "mediana": Priority.MEDIUM,
        "mediana prioridad": Priority.MEDIUM,
        "3": Priority.HIGH,
        "high": Priority.HIGH,
        "high priority": Priority.HIGH,
        "h": Priority.HIGH,
        "alta": Priority.HIGH,
        "a": Priority.HIGH,
        "alta prioridad": Priority.HIGH,
    }
    if key not in mapping:
        raise InvalidInputError(
            f"Unknown priority '{raw}'. Use: low (1), medium (2), or high (3)."
        )
    return mapping[key]


@dataclass(frozen=True)
class LearnedEntry:
    text: str
    added_at: str
    source: str = "teach"

    def to_dict(self) -> dict[str, str]:
        return {
            "text": self.text,
            "added_at": self.added_at,
            "source": self.source,
        }


@dataclass(frozen=True)
class LearnOutcome:
    added: bool
    priority: Priority
    reason: str
    max_existing_similarity: float | None = None
    total_learned_in_class: int = 0


@dataclass(frozen=True)
class ReviewItem:
    item_id: str
    text: str
    predicted_priority: str
    score: int
    confidence: float
    max_similarity: float | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "text": self.text,
            "predicted_priority": self.predicted_priority,
            "score": self.score,
            "confidence": self.confidence,
            "max_similarity": self.max_similarity,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReviewItem:
        return cls(
            item_id=str(data["item_id"]),
            text=str(data["text"]),
            predicted_priority=str(data["predicted_priority"]),
            score=int(data["score"]),
            confidence=float(data["confidence"]),
            max_similarity=(
                float(data["max_similarity"])
                if data.get("max_similarity") is not None
                else None
            ),
            created_at=str(data.get("created_at", "")),
        )


class LearningStore:
    """Stores user-validated examples separately from base reference examples."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_per_priority: int = 200,
        dedup_threshold: float = 0.94,
    ) -> None:
        self._path = Path(path) if path is not None else DEFAULT_LEARNED_PATH
        self._max_per_priority = max(10, int(max_per_priority))
        self._dedup_threshold = float(dedup_threshold)
        self._entries: dict[Priority, list[LearnedEntry]] = {p: [] for p in Priority}
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def max_per_priority(self) -> int:
        return self._max_per_priority

    @property
    def dedup_threshold(self) -> float:
        return self._dedup_threshold

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Failed to read '{self._path}': {exc}") from exc

        if not isinstance(raw, dict):
            raise ConfigError(f"Invalid format in '{self._path}'.")

        if isinstance(raw.get("max_per_priority"), int) and raw["max_per_priority"] >= 10:
            self._max_per_priority = raw["max_per_priority"]
        if isinstance(raw.get("dedup_threshold"), (int, float)):
            val = float(raw["dedup_threshold"])
            if 0.5 <= val <= 1.0:
                self._dedup_threshold = val

        examples_raw = raw.get("examples", {})
        if not isinstance(examples_raw, dict):
            return

        for priority in Priority:
            items = examples_raw.get(priority.value, [])
            parsed: list[LearnedEntry] = []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, str) and item.strip():
                        parsed.append(LearnedEntry(text=item.strip(), added_at=""))
                    elif isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                        parsed.append(
                            LearnedEntry(
                                text=item["text"].strip(),
                                added_at=str(item.get("added_at", "")),
                                source=str(item.get("source", "teach")),
                            )
                        )
            self._entries[priority] = parsed[-self._max_per_priority :]

    def save(self) -> None:
        payload = {
            "version": "1.0",
            "max_per_priority": self._max_per_priority,
            "dedup_threshold": self._dedup_threshold,
            "examples": {
                p.value: [entry.to_dict() for entry in self._entries[p]]
                for p in Priority
            },
        }
        _atomic_write_text(
            self._path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )

    def texts_by_priority(self) -> dict[Priority, tuple[str, ...]]:
        return {p: tuple(e.text for e in self._entries[p]) for p in Priority}

    def counts(self) -> dict[Priority, int]:
        return {p: len(self._entries[p]) for p in Priority}

    def total_count(self) -> int:
        return sum(len(v) for v in self._entries.values())

    def content_hash(self) -> str:
        canonical = json.dumps(
            {p.value: [e.text for e in self._entries[p]] for p in Priority},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def has_exact(self, text: str, priority: Priority | None = None) -> bool:
        target = " ".join(text.strip().lower().split())
        priorities = (priority,) if priority is not None else tuple(Priority)
        for p in priorities:
            if any(" ".join(e.text.lower().split()) == target for e in self._entries[p]):
                return True
        return False

    def add(self, text: str, priority: Priority, *, source: str = "teach") -> bool:
        cleaned = text.strip()
        if not cleaned:
            raise InvalidInputError("Cannot learn an empty context.")

        # If the exact text already existed under another priority (correction), move it.
        norm = " ".join(cleaned.lower().split())
        for other in Priority:
            if other != priority:
                self._entries[other] = [
                    e for e in self._entries[other] if " ".join(e.text.lower().split()) != norm
                ]

        if self.has_exact(cleaned, priority):
            self.save()
            return False

        bucket = self._entries[priority]
        bucket.append(LearnedEntry(text=cleaned, added_at=_utc_now_iso(), source=source))
        if len(bucket) > self._max_per_priority:
            del bucket[: len(bucket) - self._max_per_priority]
        self.save()
        return True


class ReviewQueue:
    """Lightweight local JSONL queue storing low-confidence contexts for human review."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_items: int = 500,
    ) -> None:
        self._path = Path(path) if path is not None else DEFAULT_REVIEW_QUEUE_PATH
        self._max_items = max(10, int(max_items))

    @property
    def path(self) -> Path:
        return self._path

    def pending(self) -> list[ReviewItem]:
        if not self._path.is_file():
            return []
        items: list[ReviewItem] = []
        try:
            for line in self._path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(ReviewItem.from_dict(json.loads(line)))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
        except OSError:
            return []
        return items

    def count(self) -> int:
        return len(self.pending())

    def enqueue(
        self,
        *,
        text: str,
        predicted_priority: Priority,
        score: int,
        confidence: float,
        max_similarity: float | None,
    ) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False

        norm = " ".join(cleaned.lower().split())
        item_id = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]

        items = self.pending()
        if any(item.item_id == item_id for item in items):
            return False

        items.append(
            ReviewItem(
                item_id=item_id,
                text=cleaned,
                predicted_priority=predicted_priority.value,
                score=score,
                confidence=round(confidence, 3),
                max_similarity=round(max_similarity, 3) if max_similarity is not None else None,
                created_at=_utc_now_iso(),
            )
        )
        if len(items) > self._max_items:
            items = items[-self._max_items :]

        self._write_items(items)
        return True

    def remove(self, item_id: str) -> bool:
        items = self.pending()
        remaining = [item for item in items if item.item_id != item_id]
        if len(remaining) == len(items):
            return False
        self._write_items(remaining)
        return True

    def clear(self) -> None:
        self._write_items([])

    def _write_items(self, items: list[ReviewItem]) -> None:
        content = "".join(
            json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in items
        )
        _atomic_write_text(self._path, content)
