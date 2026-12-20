"""Decoupled MemoryStore interface so storage backends can evolve without touching notes or router."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

from local_ai_router.memory.models import (
    MemoryHit,
    MemoryRetrievalResult,
    RememberResult,
    SyncStats,
)
from local_ai_router.models import Priority


class MemoryStore(ABC):
    """Contract for indexing, searching, and updating an Obsidian-style Markdown memory vault."""

    @property
    @abstractmethod
    def vault_dir(self) -> Path:
        """Root directory of the user's Markdown vault."""

    @abstractmethod
    def sync_vault(self) -> SyncStats:
        """Incrementally synchronize Markdown files on disk into the search index."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        *,
        priority: Priority = Priority.MEDIUM,
        top_k: int | None = None,
        min_score: float | None = None,
        token_budget: int | None = None,
        include_profile: bool = True,
    ) -> MemoryRetrievalResult:
        """Search relevant chunks (+ 1-hop wikilinks) within a strict token budget."""

    @abstractmethod
    def find_conflicts(self, text: str, *, threshold: float | None = None) -> list[MemoryHit]:
        """Find existing notes semantically close enough to potentially conflict or duplicate."""

    @abstractmethod
    def remember(
        self,
        content: str,
        *,
        title: str | None = None,
        folder: str = "notes",
        tags: Sequence[str] = (),
        links: Sequence[str] = (),
        update_note_id: str | None = None,
        force_new: bool = False,
    ) -> RememberResult:
        """Persist a new Markdown note (or update an existing conflicting one) and re-index it."""

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        """Return lightweight counts and storage paths for diagnostics."""
