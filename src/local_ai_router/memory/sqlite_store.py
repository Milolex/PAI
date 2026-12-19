"""SQLite FTS5 + local ONNX hybrid memory store with 1-hop Obsidian wikilink graph traversal."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from local_ai_router.analyzers.embeddings import EmbeddingBackend, dot_product
from local_ai_router.exceptions import ConfigError, InvalidInputError
from local_ai_router.memory.base import MemoryStore
from local_ai_router.memory.config import MemoryConfig
from local_ai_router.memory.markdown import (
    ensure_within_vault,
    estimate_tokens,
    normalize_note_id,
    parse_markdown_file,
    update_markdown_note,
    write_markdown_note,
)
from local_ai_router.memory.models import (
    MarkdownNote,
    MemoryHit,
    MemoryRetrievalResult,
    RememberResult,
    SyncStats,
)
from local_ai_router.models import Priority

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9áéíóúñÁÉÍÓÚÑ_]{3,}", re.UNICODE)


def _compute_recency_factor(updated_at: str, half_life_days: int) -> float:
    """Return a gentle recency multiplier in [0.90, 1.00] favoring fresher notes."""
    try:
        parsed = datetime.strptime(updated_at[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return 0.95
    age_days = max(0.0, (datetime.now(timezone.utc) - parsed).total_seconds() / 86400.0)
    decay = math.exp(-math.log(2.0) * (age_days / max(1, half_life_days)))
    return round(0.90 + (0.10 * decay), 4)


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    max_chars = max_tokens * 4
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)].rstrip() + "..."


def _build_fts_query(query: str) -> str:
    tokens = list(dict.fromkeys(_FTS_TOKEN_RE.findall(query.lower())))[:12]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


class SQLiteMemoryStore(MemoryStore):
    """Lightweight stdlib SQLite + FTS5 + ONNX memory index over Obsidian Markdown notes."""

    def __init__(
        self,
        config: MemoryConfig,
        *,
        embedding_backend: EmbeddingBackend | None = None,
    ) -> None:
        self._config = config
        self._backend = embedding_backend
        self._fts_enabled = False
        self._synced_once = False
        self._init_db()

    @property
    def config(self) -> MemoryConfig:
        return self._config

    @property
    def vault_dir(self) -> Path:
        return self._config.vault_dir

    def _connect(self) -> sqlite3.Connection:
        self._config.index_db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._config.index_db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 3000;")
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
        except sqlite3.OperationalError:
            pass
        return conn

    @contextmanager
    def _db_session(self) -> Iterator[sqlite3.Connection]:
        """Open a transactional SQLite session and explicitly close the connection on exit."""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._db_session() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS vault_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notes (
                    note_id TEXT PRIMARY KEY,
                    rel_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    links_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    model_name TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    note_id TEXT NOT NULL REFERENCES notes(note_id) ON DELETE CASCADE,
                    section_index INTEGER NOT NULL,
                    heading TEXT NOT NULL,
                    content TEXT NOT NULL,
                    estimated_tokens INTEGER NOT NULL,
                    embedding_json TEXT
                );

                CREATE TABLE IF NOT EXISTS links (
                    source_note_id TEXT NOT NULL REFERENCES notes(note_id) ON DELETE CASCADE,
                    target_note_id TEXT NOT NULL,
                    PRIMARY KEY (source_note_id, target_note_id)
                );
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        note_id UNINDEXED,
                        title,
                        heading,
                        content
                    );
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False

            current_vault = str(self._config.vault_dir.resolve())
            row = conn.execute(
                "SELECT value FROM vault_meta WHERE key = 'vault_root'"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO vault_meta (key, value) VALUES ('vault_root', ?)",
                    (current_vault,),
                )
            elif row["value"] != current_vault:
                raise ConfigError(
                    f"Memory index database '{self._config.index_db_path}' is bound to vault "
                    f"'{row['value']}' and cannot be shared with '{current_vault}'."
                )

    def _active_model_name(self) -> str:
        return self._backend.model_name if self._backend is not None else "fts-only"

    def _discover_markdown_files(self) -> list[Path]:
        if not self._config.vault_dir.is_dir():
            return []
        vault_root = self._config.vault_dir.resolve()
        files: list[Path] = []
        for path in sorted(self._config.vault_dir.rglob("*.md")):
            # Ignore hidden folders like .obsidian/ or .trash/
            rel_parts = path.relative_to(self._config.vault_dir).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            # Security guardrail: ignore symlinks pointing outside the vault
            try:
                ensure_within_vault(vault_root, path)
            except InvalidInputError:
                continue
            files.append(path)
        return files

    def sync_vault(self) -> SyncStats:
        """Incrementally sync changed/new/deleted Markdown notes into SQLite + ONNX index."""
        start_time = time.perf_counter()
        model_name = self._active_model_name()
        files = self._discover_markdown_files()

        with self._db_session() as conn:
            existing_rows = {
                row["note_id"]: (row["content_hash"], row["model_name"])
                for row in conn.execute("SELECT note_id, content_hash, model_name FROM notes")
            }

            seen_active_ids: set[str] = set()
            to_index: list[MarkdownNote] = []
            unchanged = 0

            for file_path in files:
                try:
                    note = parse_markdown_file(file_path, self._config.vault_dir)
                except OSError:
                    continue

                if not note.is_active or note.is_ai_excluded:
                    continue

                seen_active_ids.add(note.note_id)
                prev = existing_rows.get(note.note_id)
                if prev == (note.content_hash, model_name):
                    unchanged += 1
                    continue
                to_index.append(note)

            removed_ids = [nid for nid in existing_rows if nid not in seen_active_ids]
            for nid in removed_ids:
                self._delete_note_rows(conn, nid)

            if to_index:
                self._upsert_notes(conn, to_index, model_name)

            total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

        self._synced_once = True
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return SyncStats(
            scanned_files=len(files),
            indexed_notes=len(to_index),
            unchanged_notes=unchanged,
            removed_notes=len(removed_ids),
            total_chunks=total_chunks,
            elapsed_ms=elapsed_ms,
        )

    def _delete_note_rows(self, conn: sqlite3.Connection, note_id: str) -> None:
        if self._fts_enabled:
            conn.execute("DELETE FROM chunks_fts WHERE note_id = ?", (note_id,))
        conn.execute("DELETE FROM notes WHERE note_id = ?", (note_id,))

    def _upsert_notes(
        self,
        conn: sqlite3.Connection,
        notes: Sequence[MarkdownNote],
        model_name: str,
    ) -> None:
        chunk_texts: list[str] = []
        chunk_meta: list[tuple[MarkdownNote, int]] = []
        for note in notes:
            for idx, chunk in enumerate(note.chunks):
                chunk_texts.append(f"{note.title} — {chunk.heading}\n{chunk.content}")
                chunk_meta.append((note, idx))

        vectors: list[list[float]] | None = None
        if self._backend is not None and chunk_texts:
            vectors = self._backend.embed(chunk_texts)

        vec_cursor = 0
        for note in notes:
            self._delete_note_rows(conn, note.note_id)
            conn.execute(
                """
                INSERT INTO notes (
                    note_id, rel_path, title, tags_json, links_json, status,
                    updated_at, content_hash, model_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    note.note_id,
                    note.rel_path,
                    note.title,
                    json.dumps(list(note.tags), ensure_ascii=False),
                    json.dumps(list(note.links), ensure_ascii=False),
                    note.status,
                    note.updated_at,
                    note.content_hash,
                    model_name,
                ),
            )

            for target in note.links:
                conn.execute(
                    "INSERT OR IGNORE INTO links (source_note_id, target_note_id) VALUES (?, ?)",
                    (note.note_id, target),
                )

            for chunk in note.chunks:
                emb_json = json.dumps(vectors[vec_cursor]) if vectors is not None else None
                vec_cursor += 1
                cur = conn.execute(
                    """
                    INSERT INTO chunks (
                        note_id, section_index, heading, content, estimated_tokens, embedding_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        note.note_id,
                        chunk.section_index,
                        chunk.heading,
                        chunk.content,
                        chunk.estimated_tokens,
                        emb_json,
                    ),
                )
                if self._fts_enabled:
                    conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, note_id, title, heading, content) VALUES (?, ?, ?, ?, ?)",
                        (cur.lastrowid, note.note_id, note.title, chunk.heading, chunk.content),
                    )

    def _load_profile_text(self) -> str:
        try:
            profile_path = ensure_within_vault(
                self._config.vault_dir,
                self._config.vault_dir / self._config.profile_file,
            )
        except InvalidInputError:
            return ""
        if not profile_path.is_file():
            return ""
        try:
            note = parse_markdown_file(profile_path, self._config.vault_dir.resolve())
        except OSError:
            return ""
        if not note.is_active or note.is_ai_excluded or not note.raw_body:
            return ""
        return _truncate_to_tokens(note.raw_body, self._config.profile_max_tokens)

    def _fts_lexical_scores(self, conn: sqlite3.Connection, query: str) -> dict[int, float]:
        if not self._fts_enabled:
            return {}
        query_tokens = list(dict.fromkeys(_FTS_TOKEN_RE.findall(query.lower())))[:12]
        if not query_tokens:
            return {}
        fts_query = " OR ".join(f'"{tok}"' for tok in query_tokens)
        try:
            rows = conn.execute(
                """
                SELECT chunk_id, title, heading, content, bm25(chunks_fts) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT 25
                """,
                (fts_query,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}

        if not rows:
            return {}

        # Combine BM25 rank with direct query-token coverage so small vaults (1-3 notes,
        # where SQLite FTS5 IDF approaches 0) still score exact lexical matches accurately.
        query_token_set = set(query_tokens)
        scores: dict[int, float] = {}
        for row in rows:
            raw_rank = abs(float(row["rank"]))
            bm25_component = 0.08 + (0.22 * (raw_rank / (raw_rank + 2.0)))

            haystack = f"{row['title']} {row['heading']} {row['content']}".lower()
            doc_tokens = set(_FTS_TOKEN_RE.findall(haystack))
            matched_ratio = len(query_token_set & doc_tokens) / len(query_token_set)
            coverage_component = 0.10 + (0.20 * matched_ratio)

            normalized = min(0.30, max(bm25_component, coverage_component))
            scores[int(row["chunk_id"])] = round(normalized, 4)
        return scores

    def _is_note_currently_allowed(
        self,
        conn: sqlite3.Connection,
        note_id: str,
        rel_path: str,
        cache: dict[str, bool],
    ) -> bool:
        """Verify live on-disk note status/tags so new `no_ai` opt-outs take effect immediately."""
        if note_id in cache:
            return cache[note_id]

        vault_root = self._config.vault_dir.resolve()
        try:
            file_path = ensure_within_vault(vault_root, vault_root / rel_path)
        except InvalidInputError:
            self._delete_note_rows(conn, note_id)
            cache[note_id] = False
            return False

        if not file_path.is_file():
            self._delete_note_rows(conn, note_id)
            cache[note_id] = False
            return False

        try:
            live_note = parse_markdown_file(file_path, vault_root)
        except OSError:
            cache[note_id] = False
            return False

        if not live_note.is_active or live_note.is_ai_excluded:
            self._delete_note_rows(conn, note_id)
            cache[note_id] = False
            return False

        cache[note_id] = True
        return True

    def _resolve_linked_note_id(
        self,
        target: str,
        all_note_ids: set[str],
    ) -> str | None:
        norm = normalize_note_id(target)
        if norm in all_note_ids:
            return norm
        # Obsidian short-link support: [[pai]] matches projects/pai
        suffix = f"/{norm}"
        matches = sorted(nid for nid in all_note_ids if nid.endswith(suffix))
        return matches[0] if matches else None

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
        start_time = time.perf_counter()
        if not self._synced_once:
            self.sync_vault()

        k = top_k if top_k is not None else self._config.top_k
        threshold = min_score if min_score is not None else self._config.min_relevance_score
        budget = token_budget if token_budget is not None else self._config.tier_token_budgets[priority]
        profile_note_id = normalize_note_id(self._config.profile_file)

        profile_text = self._load_profile_text() if include_profile else ""
        used_tokens = estimate_tokens(profile_text) if profile_text else 0

        query_vec: list[float] | None = None
        if self._backend is not None and query.strip():
            query_vec = self._backend.embed([query.strip()])[0]

        scored_hits: list[MemoryHit] = []
        with self._db_session() as conn:
            lexical_map = self._fts_lexical_scores(conn, query)
            rows = conn.execute(
                """
                SELECT
                    c.chunk_id, c.note_id, c.section_index, c.heading, c.content,
                    c.estimated_tokens, c.embedding_json,
                    n.rel_path, n.title, n.links_json, n.updated_at
                FROM chunks c
                JOIN notes n ON n.note_id = c.note_id
                """
            ).fetchall()

            all_note_ids = {row["note_id"] for row in rows}
            rel_path_by_note = {row["note_id"]: row["rel_path"] for row in rows}
            live_access_cache: dict[str, bool] = {}
            lead_chunk_by_note: dict[str, sqlite3.Row] = {}
            for row in rows:
                nid = row["note_id"]
                if nid not in lead_chunk_by_note or row["section_index"] < lead_chunk_by_note[nid]["section_index"]:
                    lead_chunk_by_note[nid] = row

            for row in rows:
                # Avoid duplicating profile.md both as profile block and search hit
                if include_profile and profile_text and row["note_id"] == profile_note_id:
                    continue

                sem_score = 0.0
                if query_vec is not None and row["embedding_json"]:
                    vec = json.loads(row["embedding_json"])
                    sem_score = max(0.0, dot_product(query_vec, vec))

                lex_score = lexical_map.get(int(row["chunk_id"]), 0.0)
                recency = _compute_recency_factor(
                    row["updated_at"], self._config.recency_half_life_days
                )

                if query_vec is not None:
                    base_relevance = min(1.0, sem_score + lex_score)
                    combined = round(base_relevance * recency, 4)
                else:
                    # FTS-only fallback mode
                    base_relevance = min(1.0, lex_score * 3.0)
                    combined = round(base_relevance * recency, 4)

                # Gate out noise so irrelevant prompts (like "Hello") inject 0 search hits
                if combined < threshold and lex_score < 0.22:
                    continue

                links = tuple(json.loads(row["links_json"]))
                scored_hits.append(
                    MemoryHit(
                        note_id=row["note_id"],
                        title=row["title"],
                        heading=row["heading"],
                        content=row["content"],
                        score=combined,
                        semantic_score=sem_score,
                        lexical_score=lex_score,
                        recency_factor=recency,
                        updated_at=row["updated_at"],
                        links=links,
                        via_link=False,
                        estimated_tokens=int(row["estimated_tokens"]),
                    )
                )

            scored_hits.sort(key=lambda h: h.score, reverse=True)

            # Deduplicate to best chunks within top_k and token budget
            selected: list[MemoryHit] = []
            included_notes: set[str] = {profile_note_id} if profile_text else set()

            for hit in scored_hits:
                if len(selected) >= k:
                    break
                if not self._is_note_currently_allowed(
                    conn, hit.note_id, rel_path_by_note.get(hit.note_id, ""), live_access_cache
                ):
                    continue
                if used_tokens + hit.estimated_tokens > budget:
                    continue
                selected.append(hit)
                included_notes.add(hit.note_id)
                used_tokens += hit.estimated_tokens

            # 1-hop Obsidian [[wikilink]] graph expansion
            if self._config.graph_hops >= 1 and selected:
                linked_candidates: list[tuple[float, str]] = []
                for hit in selected:
                    for raw_link in hit.links:
                        resolved = self._resolve_linked_note_id(raw_link, all_note_ids)
                        if resolved and resolved not in included_notes:
                            linked_candidates.append((hit.score * 0.85, resolved))
                            included_notes.add(resolved)

                for link_score, target_id in linked_candidates:
                    lead = lead_chunk_by_note.get(target_id)
                    if lead is None:
                        continue
                    if not self._is_note_currently_allowed(
                        conn, target_id, rel_path_by_note.get(target_id, ""), live_access_cache
                    ):
                        continue
                    remaining = budget - used_tokens
                    if remaining < 40:
                        break
                    excerpt = _truncate_to_tokens(lead["content"], min(remaining, 140))
                    toks = estimate_tokens(f"{lead['title']} {excerpt}")
                    if used_tokens + toks > budget:
                        continue
                    selected.append(
                        MemoryHit(
                            note_id=lead["note_id"],
                            title=lead["title"],
                            heading=lead["heading"],
                            content=excerpt,
                            score=round(link_score, 4),
                            semantic_score=0.0,
                            lexical_score=0.0,
                            recency_factor=_compute_recency_factor(
                                lead["updated_at"], self._config.recency_half_life_days
                            ),
                            updated_at=lead["updated_at"],
                            links=tuple(json.loads(lead["links_json"])),
                            via_link=True,
                            estimated_tokens=toks,
                        )
                    )
                    used_tokens += toks

        formatted = _format_memory_block(profile_text, selected)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return MemoryRetrievalResult(
            profile_text=profile_text,
            hits=tuple(selected),
            formatted_context=formatted,
            total_tokens=estimate_tokens(formatted) if formatted else 0,
            token_budget=budget,
            elapsed_ms=elapsed_ms,
        )

    def find_conflicts(self, text: str, *, threshold: float | None = None) -> list[MemoryHit]:
        """Detect existing notes similar enough to represent an update or contradiction."""
        if not self._synced_once:
            self.sync_vault()

        cutoff = threshold if threshold is not None else self._config.conflict_similarity_threshold
        if not text.strip():
            return []

        query_vec: list[float] | None = None
        if self._backend is not None:
            query_vec = self._backend.embed([text.strip()])[0]

        conflicts: list[MemoryHit] = []
        seen_notes: set[str] = set()
        with self._db_session() as conn:
            lexical_map = self._fts_lexical_scores(conn, text)
            rows = conn.execute(
                """
                SELECT
                    c.chunk_id, c.note_id, c.heading, c.content, c.estimated_tokens,
                    c.embedding_json, n.title, n.links_json, n.updated_at
                FROM chunks c
                JOIN notes n ON n.note_id = c.note_id
                """
            ).fetchall()

            for row in rows:
                sem_score = 0.0
                if query_vec is not None and row["embedding_json"]:
                    sem_score = max(0.0, dot_product(query_vec, json.loads(row["embedding_json"])))
                lex_score = lexical_map.get(int(row["chunk_id"]), 0.0)

                score = sem_score if query_vec is not None else min(1.0, lex_score * 3.0)
                if score < cutoff:
                    continue
                if row["note_id"] in seen_notes:
                    continue
                seen_notes.add(row["note_id"])
                conflicts.append(
                    MemoryHit(
                        note_id=row["note_id"],
                        title=row["title"],
                        heading=row["heading"],
                        content=row["content"],
                        score=score,
                        semantic_score=sem_score,
                        lexical_score=lex_score,
                        recency_factor=1.0,
                        updated_at=row["updated_at"],
                        links=tuple(json.loads(row["links_json"])),
                        estimated_tokens=int(row["estimated_tokens"]),
                    )
                )

        conflicts.sort(key=lambda h: h.score, reverse=True)
        return conflicts[:3]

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
        """Create or update an Obsidian Markdown note with conflict detection and live re-indexing."""
        cleaned = content.strip()
        if not cleaned:
            return RememberResult(
                note_id="",
                file_path="",
                action="skipped",
                message="Cannot save an empty memory note.",
            )

        if update_note_id is not None:
            target_path = self._resolve_note_file(update_note_id)
            if target_path is None:
                return RememberResult(
                    note_id=update_note_id,
                    file_path="",
                    action="skipped",
                    message=f"Note '{update_note_id}' not found in vault.",
                )
            update_markdown_note(target_path, new_content=cleaned)
            self.sync_vault()
            return RememberResult(
                note_id=normalize_note_id(
                    target_path.resolve().relative_to(self._config.vault_dir.resolve()).as_posix()
                ),
                file_path=str(target_path),
                action="updated",
                message=f"Updated existing note '{update_note_id}' and refreshed index.",
            )

        if not force_new:
            conflicts = self.find_conflicts(cleaned)
            if conflicts:
                return RememberResult(
                    note_id=conflicts[0].note_id,
                    file_path=str(self._resolve_note_file(conflicts[0].note_id) or ""),
                    action="conflict",
                    message=(
                        f"Found {len(conflicts)} similar note(s) "
                        f"(closest: '{conflicts[0].note_id}' @ {conflicts[0].score:.2f})."
                    ),
                    conflicts=tuple(conflicts),
                )

        resolved_title = (title or _derive_title(cleaned)).strip()
        created_path = write_markdown_note(
            self._config.vault_dir,
            title=resolved_title,
            content=cleaned,
            folder=folder,
            tags=tags,
            links=links,
        )
        self.sync_vault()
        rel_id = normalize_note_id(
            created_path.resolve().relative_to(self._config.vault_dir.resolve()).as_posix()
        )
        return RememberResult(
            note_id=rel_id,
            file_path=str(created_path),
            action="created",
            message=f"Saved new note '{rel_id}' and indexed it.",
        )

    def _resolve_note_file(self, note_id: str) -> Path | None:
        if ".." in Path(note_id.replace("\\", "/")).parts or note_id.strip().startswith("/"):
            raise InvalidInputError(f"Invalid note_id '{note_id}': path traversal is not allowed.")
        norm = normalize_note_id(note_id)
        vault_root = self._config.vault_dir.resolve()
        direct = ensure_within_vault(vault_root, vault_root / f"{norm}.md")
        if direct.is_file():
            return direct
        with self._db_session() as conn:
            row = conn.execute(
                "SELECT rel_path FROM notes WHERE note_id = ?", (norm,)
            ).fetchone()
            if row:
                candidate = ensure_within_vault(vault_root, vault_root / row["rel_path"])
                if candidate.is_file():
                    return candidate
        return None

    def stats(self) -> dict[str, Any]:
        if not self._synced_once:
            self.sync_vault()
        with self._db_session() as conn:
            notes_count = int(conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
            chunks_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            links_count = int(conn.execute("SELECT COUNT(*) FROM links").fetchone()[0])
        has_profile = (self._config.vault_dir / self._config.profile_file).is_file()
        return {
            "enabled": self._config.enabled,
            "vault_dir": str(self._config.vault_dir),
            "index_db_path": str(self._config.index_db_path),
            "fts5_enabled": self._fts_enabled,
            "embedding_model": self._active_model_name(),
            "has_profile": has_profile,
            "notes_count": notes_count,
            "chunks_count": chunks_count,
            "links_count": links_count,
            "min_relevance_score": self._config.min_relevance_score,
            "conflict_threshold": self._config.conflict_similarity_threshold,
            "graph_hops": self._config.graph_hops,
        }


def _derive_title(text: str) -> str:
    first_line = text.strip().splitlines()[0].strip("#-*• ").strip()
    words = first_line.split()
    snippet = " ".join(words[:7])
    return snippet[:60] if snippet else "Memory Note"


def _format_memory_block(profile_text: str, hits: Sequence[MemoryHit]) -> str:
    if not profile_text and not hits:
        return ""
    parts: list[str] = []
    if profile_text:
        parts.append(f"[User Profile]\n{profile_text}")
    if hits:
        note_lines: list[str] = ["[Relevant Personal Memory Notes]"]
        for hit in hits:
            via = " (via [[link]])" if hit.via_link else ""
            note_lines.append(
                f"- [{hit.note_id} | {hit.heading} | updated {hit.updated_at}{via}]:\n  {hit.content}"
            )
        parts.append("\n".join(note_lines))
    return "\n\n".join(parts)
