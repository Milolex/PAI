"""Obsidian-compatible Markdown parser, heading chunker, and atomic note writer (stdlib-only)."""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from local_ai_router.exceptions import InvalidInputError
from local_ai_router.memory.models import MarkdownChunk, MarkdownNote

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n([\s\S]*?)\r?\n---\s*(?:\r?\n|\Z)")
_WIKILINK_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimate (~4 characters per token)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, round(len(stripped) / 4))


def utc_today_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def utc_timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d-%H%M")


def slugify(text: str, *, max_len: int = 48) -> str:
    """Turn arbitrary text into a clean ASCII filename slug."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    slug = _NON_SLUG_RE.sub("-", ascii_only).strip("-")
    if not slug:
        return "note"
    return slug[:max_len].strip("-") or "note"


def normalize_note_id(raw_target: str) -> str:
    """Normalize an Obsidian wikilink or relative path into a canonical note_id (no .md)."""
    target = raw_target.split("|", 1)[0].split("#", 1)[0].strip()
    target = target.replace("\\", "/").strip("/")
    if target.lower().endswith(".md"):
        target = target[:-3]
    return target.lower()


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, object], str]:
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text

    meta: dict[str, object] = {}
    fm_block = match.group(1)
    body = raw_text[match.end() :]

    current_list_key: str | None = None
    for line in fm_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith("- ") and current_list_key is not None:
            item = stripped[2:].strip().strip("'\"")
            existing = meta.get(current_list_key)
            if isinstance(existing, list) and item:
                existing.append(item)
            continue

        if ":" in stripped:
            key, val = stripped.split(":", 1)
            key = key.strip().lower()
            val = val.strip()
            current_list_key = None

            if val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                items = [
                    part.strip().strip("'\"")
                    for part in inner.split(",")
                    if part.strip().strip("'\"")
                ]
                meta[key] = items
            elif val == "":
                meta[key] = []
                current_list_key = key
            else:
                meta[key] = val.strip("'\"")

    return meta, body


def extract_wikilinks(text: str) -> tuple[str, ...]:
    """Extract unique normalized Obsidian [[wikilinks]] preserving encounter order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in _WIKILINK_RE.findall(text):
        norm = normalize_note_id(raw)
        if norm and norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return tuple(ordered)


def chunk_markdown_by_headings(
    note_id: str,
    title: str,
    body: str,
    *,
    max_chunk_chars: int = 1200,
) -> tuple[MarkdownChunk, ...]:
    """Split Markdown body into clean sections by ## / ### headings."""
    lines = body.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = title
    current_lines: list[str] = []

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            if level == 1 and not current_lines and not sections:
                current_heading = heading_text
                continue
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            current_heading = heading_text
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    chunks: list[MarkdownChunk] = []
    idx = 0
    for heading, sec_lines in sections:
        # Skip superseded historical sections so outdated facts stay readable in Obsidian
        # without competing against current facts in RAG retrieval.
        if heading.strip().lower().startswith("previous / superseded"):
            continue
        text = "\n".join(sec_lines).strip()
        if not text:
            continue

        # Sub-split very long sections on paragraph boundaries to respect token budgets
        if len(text) <= max_chunk_chars:
            chunks.append(
                MarkdownChunk(
                    note_id=note_id,
                    section_index=idx,
                    heading=heading,
                    content=text,
                    estimated_tokens=estimate_tokens(f"{heading}\n{text}"),
                )
            )
            idx += 1
        else:
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            buf: list[str] = []
            buf_len = 0
            for para in paragraphs:
                if buf and buf_len + len(para) + 2 > max_chunk_chars:
                    joined = "\n\n".join(buf)
                    chunks.append(
                        MarkdownChunk(
                            note_id=note_id,
                            section_index=idx,
                            heading=heading,
                            content=joined,
                            estimated_tokens=estimate_tokens(f"{heading}\n{joined}"),
                        )
                    )
                    idx += 1
                    buf = [para]
                    buf_len = len(para)
                else:
                    buf.append(para)
                    buf_len += len(para) + 2
            if buf:
                joined = "\n\n".join(buf)
                chunks.append(
                    MarkdownChunk(
                        note_id=note_id,
                        section_index=idx,
                        heading=heading,
                        content=joined,
                        estimated_tokens=estimate_tokens(f"{heading}\n{joined}"),
                    )
                )
                idx += 1

    # Fallback: single chunk for heading-only or very brief note
    if not chunks and body.strip():
        cleaned = body.strip()
        chunks.append(
            MarkdownChunk(
                note_id=note_id,
                section_index=0,
                heading=title,
                content=cleaned,
                estimated_tokens=estimate_tokens(cleaned),
            )
        )

    return tuple(chunks)


def parse_markdown_file(file_path: Path, vault_dir: Path) -> MarkdownNote:
    """Read and parse a single Markdown note from the vault."""
    raw_text = file_path.read_text(encoding="utf-8")
    rel_path = file_path.relative_to(vault_dir).as_posix()
    note_id = normalize_note_id(rel_path)
    content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]

    meta, body = _parse_frontmatter(raw_text)

    # Resolve title: frontmatter -> first H1 -> filename stem
    title = str(meta.get("title", "")).strip()
    if not title:
        for line in body.splitlines():
            m = _HEADING_RE.match(line)
            if m and len(m.group(1)) == 1:
                title = m.group(2).strip()
                break
    if not title:
        title = file_path.stem.replace("-", " ").replace("_", " ").title()

    raw_tags = meta.get("tags", [])
    if isinstance(raw_tags, list):
        tags = tuple(str(t).strip().lower() for t in raw_tags if str(t).strip())
    elif isinstance(raw_tags, str) and raw_tags.strip():
        tags = tuple(t.strip().lower() for t in raw_tags.split(",") if t.strip())
    else:
        tags = ()

    status = str(meta.get("status", "active")).strip().lower() or "active"
    updated_at = str(meta.get("updated_at", "")).strip()
    if not updated_at:
        mtime = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
        updated_at = mtime.strftime("%Y-%m-%d")

    links = extract_wikilinks(body)
    chunks = chunk_markdown_by_headings(note_id, title, body)

    return MarkdownNote(
        note_id=note_id,
        rel_path=rel_path,
        title=title,
        tags=tags,
        links=links,
        status=status,
        updated_at=updated_at,
        content_hash=content_hash,
        raw_body=body.strip(),
        chunks=chunks,
    )


def ensure_within_vault(vault_dir: Path, target_path: Path) -> Path:
    """Resolve target_path and verify it stays strictly inside vault_dir (blocks path traversal/symlinks)."""
    vault_root = vault_dir.resolve()
    resolved = target_path.resolve()
    try:
        resolved.relative_to(vault_root)
    except ValueError as exc:
        raise InvalidInputError(
            f"Path '{target_path}' escapes the configured memory vault '{vault_root}'."
        ) from exc
    return resolved


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def write_markdown_note(
    vault_dir: Path,
    *,
    title: str,
    content: str,
    folder: str = "notes",
    tags: Sequence[str] = (),
    links: Sequence[str] = (),
    filename_slug: str | None = None,
) -> Path:
    """Create a new Obsidian-formatted Markdown note atomically in the vault."""
    slug = slugify(filename_slug) if filename_slug else slugify(title)
    clean_folder = folder.strip().replace("\\", "/")
    if clean_folder.startswith("/") or ".." in Path(clean_folder).parts:
        raise InvalidInputError(f"Invalid vault folder '{folder}': must be a relative path inside the vault.")

    vault_root = vault_dir.resolve()
    target_dir = (vault_root / clean_folder.strip("/")) if clean_folder.strip("/") else vault_root
    ensure_within_vault(vault_root, target_dir)
    file_path = ensure_within_vault(vault_root, target_dir / f"{slug}.md")

    # Avoid clobbering an unrelated file if slug collides
    counter = 2
    while file_path.exists():
        file_path = ensure_within_vault(vault_root, target_dir / f"{slug}-{counter}.md")
        counter += 1

    tag_list = ", ".join(sorted({t.strip().lower() for t in tags if t.strip()}))
    today = utc_today_iso()
    lines = [
        "---",
        f"title: {title.strip()}",
        f"tags: [{tag_list}]",
        "status: active",
        f"updated_at: {today}",
        "---",
        "",
        f"# {title.strip()}",
        "",
        content.strip(),
    ]

    clean_links = [normalize_note_id(lk) for lk in links if normalize_note_id(lk)]
    if clean_links:
        lines.extend(["", "## Related", *(f"- [[{lk}]]" for lk in clean_links)])

    _atomic_write(file_path, "\n".join(lines) + "\n")
    return file_path


def update_markdown_note(
    file_path: Path,
    *,
    new_content: str,
    section_heading: str | None = None,
) -> Path:
    """Promote new content as active truth while archiving previous body under a superseded heading."""
    raw_text = file_path.read_text(encoding="utf-8")
    today = utc_today_iso()

    meta, body = _parse_frontmatter(raw_text)
    prev_date = str(meta.get("updated_at", "")).strip() or today

    if _FRONTMATTER_RE.match(raw_text):
        fm_match = _FRONTMATTER_RE.match(raw_text)
        assert fm_match is not None
        fm_block = fm_match.group(0)
        if re.search(r"^updated_at\s*:", fm_block, flags=re.MULTILINE):
            fm_updated = re.sub(
                r"^updated_at\s*:.*$",
                f"updated_at: {today}",
                fm_block,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            fm_updated = fm_block.replace("\n---", f"\nupdated_at: {today}\n---", 1)
    else:
        fm_updated = (
            f"---\n"
            f"title: {file_path.stem}\n"
            f"status: active\n"
            f"updated_at: {today}\n"
            f"---\n\n"
        )

    # Preserve leading H1 title line if present; separate active content from existing superseded log
    body_lines = body.strip().splitlines()
    h1_line = ""
    rest_lines = body_lines
    if body_lines and re.match(r"^#\s+\S", body_lines[0]):
        h1_line = body_lines[0].strip()
        rest_lines = body_lines[1:]

    superseded_marker = re.compile(r"^##\s+Previous\s*/\s*Superseded\b", flags=re.IGNORECASE)
    active_prev_lines: list[str] = []
    existing_history_lines: list[str] = []
    in_history = False
    for line in rest_lines:
        if superseded_marker.match(line.strip()):
            in_history = True
        if in_history:
            existing_history_lines.append(line)
        else:
            active_prev_lines.append(line)

    active_prev_text = "\n".join(active_prev_lines).strip()
    existing_history_text = "\n".join(existing_history_lines).strip()

    parts: list[str] = []
    if h1_line:
        parts.append(h1_line)
    if section_heading:
        parts.append(f"## {section_heading}\n{new_content.strip()}")
    else:
        parts.append(new_content.strip())

    if active_prev_text:
        parts.append(f"## Previous / Superseded ({prev_date})\n{active_prev_text}")
    if existing_history_text:
        parts.append(existing_history_text)

    final_doc = fm_updated.rstrip() + "\n\n" + "\n\n".join(parts) + "\n"
    _atomic_write(file_path, final_doc)
    return file_path
