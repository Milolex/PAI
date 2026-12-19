"""Immutable domain models for PAI's Obsidian-style memory vault."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MarkdownChunk:
    """Single Markdown heading section extracted from a vault note."""

    note_id: str
    section_index: int
    heading: str
    content: str
    estimated_tokens: int


@dataclass(frozen=True)
class MarkdownNote:
    """Parsed Obsidian-compatible Markdown note with frontmatter and wikilinks."""

    note_id: str
    rel_path: str
    title: str
    tags: tuple[str, ...]
    links: tuple[str, ...]
    status: str
    updated_at: str
    content_hash: str
    raw_body: str
    chunks: tuple[MarkdownChunk, ...] = ()

    @property
    def is_active(self) -> bool:
        return self.status.lower() not in {"archived", "deprecated", "inactive"}

    @property
    def is_ai_excluded(self) -> bool:
        """Return True when note frontmatter tags opt out of AI indexing/retrieval."""
        return bool(set(self.tags) & {"no_ai", "no-ai"})


@dataclass(frozen=True)
class MemoryHit:
    """Retrieved memory chunk with hybrid relevance details."""

    note_id: str
    title: str
    heading: str
    content: str
    score: float
    semantic_score: float
    lexical_score: float
    recency_factor: float
    updated_at: str
    links: tuple[str, ...] = ()
    via_link: bool = False
    estimated_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "note_id": self.note_id,
            "title": self.title,
            "heading": self.heading,
            "content": self.content,
            "score": round(self.score, 4),
            "semantic_score": round(self.semantic_score, 4),
            "lexical_score": round(self.lexical_score, 4),
            "recency_factor": round(self.recency_factor, 4),
            "updated_at": self.updated_at,
            "links": list(self.links),
            "via_link": self.via_link,
            "estimated_tokens": self.estimated_tokens,
        }


@dataclass(frozen=True)
class MemoryRetrievalResult:
    """Packaged context retrieved for prompt injection within a strict token budget."""

    profile_text: str
    hits: tuple[MemoryHit, ...]
    formatted_context: str
    total_tokens: int
    token_budget: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_profile": bool(self.profile_text),
            "hits": [h.to_dict() for h in self.hits],
            "total_tokens": self.total_tokens,
            "token_budget": self.token_budget,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class SyncStats:
    """Summary of an incremental vault-to-index synchronization pass."""

    scanned_files: int
    indexed_notes: int
    unchanged_notes: int
    removed_notes: int
    total_chunks: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned_files": self.scanned_files,
            "indexed_notes": self.indexed_notes,
            "unchanged_notes": self.unchanged_notes,
            "removed_notes": self.removed_notes,
            "total_chunks": self.total_chunks,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class RememberResult:
    """Outcome of writing or updating a Markdown memory note."""

    note_id: str
    file_path: str
    action: str  # "created" | "updated" | "conflict" | "skipped"
    message: str
    conflicts: tuple[MemoryHit, ...] = field(default_factory=tuple)
