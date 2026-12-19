"""Console interface (CLI + interactive REPL + Active Learning + Obsidian memory vault)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence, TextIO

from local_ai_router.exceptions import RouterError
from local_ai_router.learning import parse_priority_alias
from local_ai_router.memory.markdown import utc_timestamp_slug
from local_ai_router.memory.session import SessionMemory
from local_ai_router.models import ChatMessage, Priority, ProviderResponse, RoutingDecision
from local_ai_router.providers.ollama import OllamaProvider
from local_ai_router.router import VALID_MODES, VALID_PROVIDERS, AIRouter

_ANSI_RESET = "\033[0m"
_ANSI_BOLD = "\033[1m"
_ANSI_DIM = "\033[2m"
_PRIORITY_COLORS = {
    Priority.LOW: "\033[32m",     # Green
    Priority.MEDIUM: "\033[33m",  # Yellow
    Priority.HIGH: "\033[31m",    # Red
}


def _supports_color(stream: TextIO, disable_color: bool = False) -> bool:
    if disable_color or os.environ.get("NO_COLOR") is not None:
        return False
    return hasattr(stream, "isatty") and stream.isatty()


def format_decision(
    decision: RoutingDecision,
    *,
    verbose: bool = False,
    as_json: bool = False,
    only_priority: bool = False,
    use_color: bool = False,
) -> str:
    """Format a RoutingDecision for console output."""
    if only_priority:
        return decision.priority.value

    if as_json:
        return json.dumps(decision.to_dict(), ensure_ascii=False, indent=2)

    priority_label = decision.priority.value
    if use_color:
        color = _PRIORITY_COLORS[decision.priority]
        priority_display = f"{_ANSI_BOLD}{color}{priority_label}{_ANSI_RESET}"
        dim = _ANSI_DIM
        reset = _ANSI_RESET
    else:
        priority_display = priority_label
        dim = ""
        reset = ""

    cls = decision.classification
    lines = [
        f"Priority  : {priority_display}",
        f"Score     : {cls.score}/100  (confidence: {int(cls.confidence * 100)}% | {cls.elapsed_ms:.2f} ms)",
        f"Engine    : {cls.analyzer_name}",
        f"Local Tier: {decision.target.route_id} [{decision.target.profile}] {dim}({decision.provider_status}){reset}",
    ]

    if verbose:
        metrics_line = (
            f"Metrics   : {cls.metrics['chars']} chars, {cls.metrics['words']} words, "
            f"~{cls.metrics['estimated_tokens']} tokens, {cls.metrics['questions']} questions"
        )
        lines.append(metrics_line)
        if cls.signals:
            lines.append("Signals   :")
            for signal in cls.signals:
                signed_score = f"{signal.score:+d}" if signal.score != 0 else "info"
                lines.append(f"  - [{signed_score:>4}] ({signal.category}) {signal.reason}")
        else:
            lines.append("Signals   : No complexity/urgency signals detected (baseline priority).")

    return "\n".join(lines)


def _format_response_footer(response: ProviderResponse) -> str:
    parts = [f"model={response.model}", f"{response.elapsed_ms:.0f} ms"]
    if response.used_fallback:
        parts.append("fallback")
    if response.completion_tokens is not None and response.elapsed_ms > 0:
        tok_s = response.completion_tokens / (response.elapsed_ms / 1000.0)
        parts.append(f"{response.completion_tokens} tok ({tok_s:.1f} tok/s)")
    if response.truncated:
        parts.append(f"TRUNCATED ({response.done_reason})")
    if response.context_budget and response.context_budget.get("degraded"):
        dropped = int(response.context_budget.get("dropped_history_messages", 0))
        tags: list[str] = []
        if dropped > 0:
            tags.append(f"-{dropped} hist")
        if response.context_budget.get("memory_trimmed"):
            tags.append("mem-trimmed")
        elif response.context_budget.get("memory_omitted"):
            tags.append("mem-omitted")
        if response.context_budget.get("user_prompt_trimmed"):
            tags.append("prompt-trimmed")
        detail = f" ({', '.join(tags)})" if tags else ""
        parts.append(f"ctx-trimmed{detail}")
    return f"  [{' | '.join(parts)}]"


def format_stats(router: AIRouter) -> str:
    stats = router.learning_stats()
    counts = stats["learned_counts"]
    lines = [
        f"Active mode      : {stats['mode']} ({stats['analyzer']})",
        f"Active provider  : {router.provider.status}",
        f"Learned memory   : {stats['learned_total']} examples "
        f"(LOW: {counts[Priority.LOW.value]} | MEDIUM: {counts[Priority.MEDIUM.value]} | "
        f"HIGH: {counts[Priority.HIGH.value]})",
        f"Per-class limit  : {stats['max_per_priority']} (cosine dedup >= {stats['dedup_threshold']:.2f})",
        f"Memory file      : {stats['learned_file']}",
        f"Review queue     : {stats['pending_reviews']} pending uncertain items ({stats['review_queue_file']})",
    ]
    mem_stats = router.memory_stats()
    if mem_stats is not None:
        lines.append(
            f"Memory vault     : {mem_stats['notes_count']} notes, {mem_stats['chunks_count']} chunks, "
            f"{mem_stats['links_count']} [[links]] ({mem_stats['vault_dir']})"
        )
    else:
        lines.append("Memory vault     : disabled")
    return "\n".join(lines)


def format_memory_stats(router: AIRouter) -> str:
    mem_stats = router.memory_stats()
    if mem_stats is None:
        return "Memory vault is disabled (remove `--no-memory` or set `enabled: true` in config/memory.json)."
    return (
        f"Vault directory  : {mem_stats['vault_dir']}\n"
        f"Index database   : {mem_stats['index_db_path']} (FTS5={'ON' if mem_stats['fts5_enabled'] else 'OFF'})\n"
        f"Embedding backend: {mem_stats['embedding_model']}\n"
        f"Indexed content  : {mem_stats['notes_count']} notes | {mem_stats['chunks_count']} sections | "
        f"{mem_stats['links_count']} [[wikilinks]] | profile.md={'YES' if mem_stats['has_profile'] else 'no'}\n"
        f"Guardrails       : min_score={mem_stats['min_relevance_score']} | "
        f"conflict_threshold={mem_stats['conflict_threshold']} | graph_hops={mem_stats['graph_hops']}"
    )


def format_memory_search(router: AIRouter, query: str) -> str:
    retrieval = router.retrieve_memory(query, priority=Priority.HIGH)
    if retrieval is None:
        return "Memory vault is disabled."
    lines = [
        f"Memory search for \"{query}\" ({retrieval.elapsed_ms:.1f} ms | "
        f"~{retrieval.total_tokens}/{retrieval.token_budget} tok):"
    ]
    if retrieval.profile_text:
        lines.append("  - [profile.md] User profile active")
    if not retrieval.hits:
        lines.append("  (No relevant notes matched above threshold.)")
    else:
        for hit in retrieval.hits:
            tag = "via [[link]]" if hit.via_link else f"score={hit.score:.2f} (sem={hit.semantic_score:.2f}, fts={hit.lexical_score:.2f})"
            snippet = " ".join(hit.content.split())
            if len(snippet) > 110:
                snippet = snippet[:107] + "..."
            lines.append(f"  - [{hit.note_id} | {hit.heading}] {tag} (updated {hit.updated_at})")
            lines.append(f"    {snippet}")
    return "\n".join(lines)


def _format_models(router: AIRouter) -> str:
    if not isinstance(router.provider, OllamaProvider):
        return (
            f"Current provider is '{router.provider.name}' ({router.provider.status}). "
            "Start with `--provider ollama` to inspect local Ollama models."
        )
    lines = [f"Ollama server: {router.provider.config.base_url}"]
    try:
        installed = router.provider.list_installed_models(timeout=2.5)
        lines.append(
            "Installed    : " + (", ".join(installed) if installed else "(none — run `ollama pull qwen2.5:3b`)")
        )
    except RouterError as exc:
        lines.append(f"Installed    : unavailable ({exc})")

    lines.append("Tier mapping :")
    for priority in Priority:
        tier = router.provider.config.tiers[priority]
        state = "ENABLED " if tier.enabled else "disabled"
        fb = f" | fallback: {', '.join(tier.fallback_models)}" if tier.fallback_models else ""
        lines.append(f"  - {priority.value:<15} [{state}] -> {tier.model} (keep_alive={tier.keep_alive}{fb})")
    return "\n".join(lines)


def _read_multiline(stdin: TextIO, stdout: TextIO) -> str:
    stdout.write("Multiline mode: paste your context and type 'END' on a new line to submit.\n")
    stdout.flush()
    lines: list[str] = []
    while True:
        line = stdin.readline()
        if not line:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "".join(lines)


def _handle_remember_command(
    router: AIRouter,
    note_text: str,
    *,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
) -> None:
    try:
        result = router.remember(note_text)
    except RouterError as exc:
        stderr.write(f"Error: {exc}\n\n")
        stderr.flush()
        return

    if result.action != "conflict":
        stdout.write(f"{result.message}\n\n")
        stdout.flush()
        return

    top = result.conflicts[0]
    snippet = " ".join(top.content.split())
    if len(snippet) > 120:
        snippet = snippet[:117] + "..."

    stdout.write(
        f"Similar note detected: '{top.note_id}' ({top.title}, similarity={top.score:.2f}, updated {top.updated_at})\n"
        f"  Existing: {snippet}\n"
        f"  Action: [U] Update existing  [N] Create new note  [C] Cancel> "
    )
    stdout.flush()
    choice = stdin.readline().strip().lower()
    if choice in {"u", "update"}:
        updated = router.remember(note_text, update_note_id=top.note_id)
        stdout.write(f"{updated.message}\n\n")
    elif choice in {"n", "new"}:
        created = router.remember(note_text, force_new=True)
        stdout.write(f"{created.message}\n\n")
    else:
        stdout.write("Cancelled. No memory file was changed.\n\n")
    stdout.flush()


def _handle_save_session_command(
    router: AIRouter,
    session_memory: SessionMemory,
    *,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
) -> None:
    if router.memory_store is None:
        stdout.write("Memory vault is disabled.\n\n")
        stdout.flush()
        return

    summary_body = session_memory.build_session_summary_text()
    if not summary_body:
        stdout.write("No conversation turns to save yet.\n\n")
        stdout.flush()
        return

    slug = utc_timestamp_slug()
    stdout.write(
        f"=== Session Summary Preview (memory/sessions/{slug}.md) ===\n"
        f"{summary_body}\n"
        f"Save this session note to your vault? [y/N]> "
    )
    stdout.flush()
    answer = stdin.readline().strip().lower()
    if answer not in {"y", "yes", "s", "si"}:
        stdout.write("Session save cancelled.\n\n")
        stdout.flush()
        return

    try:
        saved = router.remember(
            summary_body,
            title=f"Session {slug}",
            folder="sessions",
            tags=("session", "summary"),
            force_new=True,
        )
        stdout.write(f"{saved.message}\n\n")
        stdout.flush()
    except RouterError as exc:
        stderr.write(f"Error: {exc}\n\n")
        stderr.flush()


def run_review_session(
    router: AIRouter,
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    """Interactive Active Learning review session for low-confidence contexts."""
    items = router.pending_reviews()
    if not items:
        stdout.write("No pending uncertain items in the review queue.\n\n")
        stdout.flush()
        return 0

    stdout.write(f"=== Guided Review (Active Learning): {len(items)} pending item(s) ===\n")
    stdout.write("Options: [1] LOW  [2] MEDIUM  [3] HIGH  [d] Dismiss  [s] Skip  [q] Quit\n\n")
    stdout.flush()

    learned_count = 0
    dismissed_count = 0

    for idx, item in enumerate(items, start=1):
        sim_str = f"{item.max_similarity:.2f}" if item.max_similarity is not None else "n/a"
        stdout.write(
            f"[{idx}/{len(items)}] Previous prediction: {item.predicted_priority} "
            f"(score={item.score}, conf={int(item.confidence * 100)}%, sim={sim_str})\n"
            f"  Text: {item.text}\n"
            f"  Correct priority [1/2/3/d/s/q]> "
        )
        stdout.flush()

        answer = stdin.readline()
        if not answer:
            stdout.write("\n")
            break
        choice = answer.strip().lower()
        if choice in {"q", "quit", "exit"}:
            break
        if choice in {"", "s", "skip"}:
            stdout.write("  -> Skipped.\n\n")
            continue
        if choice in {"d", "del", "dismiss"}:
            router.dismiss_review(item.item_id)
            dismissed_count += 1
            stdout.write("  -> Dismissed from queue.\n\n")
            continue

        try:
            priority = parse_priority_alias(choice)
            outcome = router.learn(
                item.text,
                priority,
                source="review",
                review_item_id=item.item_id,
            )
            if outcome.added:
                learned_count += 1
            stdout.write(f"  -> {outcome.reason}\n\n")
        except RouterError as exc:
            stderr.write(f"  Error: {exc}\n\n")
            stderr.flush()

    stdout.write(
        f"Review finished: {learned_count} learned, {dismissed_count} dismissed, "
        f"{router.review_queue.count()} pending.\n\n"
    )
    stdout.flush()
    return 0


def _render_execution(
    router: AIRouter,
    text: str,
    *,
    verbose: bool,
    as_json: bool,
    only_priority: bool,
    use_color: bool,
    stream: bool,
    stdout: TextIO,
    history: Sequence[ChatMessage] | None = None,
    extra_memory_context: str | None = None,
) -> ProviderResponse | None:
    if only_priority or router.provider.name == "dry-run":
        decision = router.route(text, history=history)
        stdout.write(
            format_decision(
                decision,
                verbose=verbose,
                as_json=as_json,
                only_priority=only_priority,
                use_color=use_color,
            )
            + "\n"
        )
        return None

    if as_json:
        decision, response = router.execute(
            text,
            history=history,
            extra_memory_context=extra_memory_context,
            on_token=None,
        )
        payload = {
            "decision": decision.to_dict(),
            "response": response.to_dict(),
        }
        if router.last_memory_retrieval is not None:
            payload["memory"] = router.last_memory_retrieval.to_dict()
        stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return response

    decision = router.route(text, history=history)
    stdout.write(
        format_decision(
            decision,
            verbose=verbose,
            as_json=False,
            only_priority=False,
            use_color=use_color,
        )
        + "\n"
    )

    memory_blocks: list[str] = []
    if extra_memory_context and extra_memory_context.strip():
        memory_blocks.append(extra_memory_context.strip())

    retrieval = router.retrieve_memory(text, decision.priority)
    if retrieval is not None and retrieval.formatted_context:
        memory_blocks.append(retrieval.formatted_context)

    if verbose and (retrieval is not None or extra_memory_context):
        hits_count = len(retrieval.hits) if retrieval is not None else 0
        mem_toks = retrieval.total_tokens if retrieval is not None else 0
        budget = retrieval.token_budget if retrieval is not None else 0
        profile_flag = "+profile" if (retrieval is not None and retrieval.profile_text) else ""
        summary_flag = "+summary" if (extra_memory_context and extra_memory_context.strip()) else ""
        stdout.write(
            f"Memory    : {hits_count} note(s){profile_flag}{summary_flag} (~{mem_toks}/{budget} tok)\n"
        )
    stdout.flush()

    combined_memory = "\n\n".join(memory_blocks) if memory_blocks else None

    if stream:
        started_stream = False

        def _on_token(chunk: str) -> None:
            nonlocal started_stream
            if not started_stream:
                stdout.write("\nResponse  :\n")
                started_stream = True
            stdout.write(chunk)
            stdout.flush()

        response = router.provider.generate(
            text,
            decision,
            history=history,
            memory_context=combined_memory,
            on_token=_on_token,
        )
        if response.skipped:
            stdout.write(f"\n{response.content}\n")
        elif started_stream:
            stdout.write("\n" + _format_response_footer(response) + "\n")
        elif response.content:
            stdout.write(f"\nResponse  :\n{response.content}\n{_format_response_footer(response)}\n")
    else:
        response = router.provider.generate(
            text,
            decision,
            history=history,
            memory_context=combined_memory,
            on_token=None,
        )
        if response.skipped:
            stdout.write(f"\n{response.content}\n")
        else:
            stdout.write(f"\nResponse  :\n{response.content}\n{_format_response_footer(response)}\n")
    stdout.flush()
    return response


def run_interactive(
    router: AIRouter,
    *,
    verbose: bool = False,
    as_json: bool = False,
    use_color: bool = False,
    stream: bool = True,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    """Run an interactive console REPL with Active Learning, rolling memory, and Obsidian vault."""
    stdout.write(f"=== PAI Local AI Router [mode: {router.mode} | provider: {router.provider.name}] ===\n")
    if router.mode in {"hybrid", "semantic"}:
        stdout.write("Loading local ONNX semantic model...\n")
        stdout.flush()
        try:
            router.warmup()
        except RouterError as exc:
            stderr.write(f"Failed to load semantic model: {exc}\n")
            return 1
        pending = router.review_queue.count()
        learned = router.learning_store.total_count()
        mem_stats = router.memory_stats()
        notes_info = f" | vault notes: {mem_stats['notes_count']}" if mem_stats is not None else ""
        stdout.write(
            f"Model ready (100% local | learned: {learned} | review queue: {pending}{notes_info}).\n"
        )

    stdout.write(
        "Commands: :remember, :memory, :save-session, :sync-memory, :teach, :review, :stats, :models, :reset, :multi, :help, :quit\n\n"
    )
    stdout.flush()

    last_context: str | None = None
    max_history_turns = (
        router.provider.config.max_history_turns
        if isinstance(router.provider, OllamaProvider)
        else 6
    )
    rolling_cfg = router.memory_config.rolling_summary if router.memory_config is not None else None
    summarizer_fn = (
        router.provider.summarize_turns
        if isinstance(router.provider, OllamaProvider)
        else None
    )
    session_memory = SessionMemory(
        max_history_turns=max_history_turns,
        rolling_config=rolling_cfg,
        summarizer_fn=summarizer_fn,
    )

    while True:
        try:
            stdout.write("context> ")
            stdout.flush()
            line = stdin.readline()
            if not line:
                stdout.write("\n")
                break
        except KeyboardInterrupt:
            stdout.write("\nExiting...\n")
            break

        text = line.strip()
        if not text:
            continue

        lower = text.lower()
        if lower in {":quit", ":exit", ":q"}:
            break
        if lower == ":help":
            stdout.write(
                "Available commands:\n"
                "  :remember <fact>              -> save/update a note in your Obsidian-style memory vault\n"
                "  :memory [query]               -> inspect vault stats or search relevant notes\n"
                "  :save-session                 -> preview and save a Markdown summary of this session\n"
                "  :sync-memory                  -> re-index notes edited externally (Obsidian / VS Code)\n"
                "  :teach low|medium|high [text] -> hot-learn the last context (or provided text)\n"
                "  :review                       -> review uncertain items captured automatically\n"
                "  :stats                        -> show learned memory, vault, and review queue stats\n"
                "  :models                       -> show Ollama status, installed models, and tier mapping\n"
                "  :reset                        -> clear sliding conversation history and rolling summary\n"
                "  :multi                        -> multiline input mode (finish with END)\n"
                "  :verbose                      -> toggle detailed signals and metrics\n"
                "  :json                         -> toggle JSON output format\n"
                "  :config                       -> show active configuration\n"
                "  :quit                         -> exit\n\n"
            )
            stdout.flush()
            continue
        if lower == ":verbose":
            verbose = not verbose
            stdout.write(f"Verbose mode: {'ON' if verbose else 'OFF'}\n\n")
            stdout.flush()
            continue
        if lower == ":json":
            as_json = not as_json
            stdout.write(f"JSON output: {'ON' if as_json else 'OFF'}\n\n")
            stdout.flush()
            continue
        if lower == ":stats":
            stdout.write(format_stats(router) + "\n\n")
            stdout.flush()
            continue
        if lower == ":models":
            stdout.write(_format_models(router) + "\n\n")
            stdout.flush()
            continue
        if lower == ":sync-memory":
            try:
                s = router.sync_memory()
                stdout.write(
                    f"Vault synced in {s.elapsed_ms:.1f} ms: {s.indexed_notes} indexed, "
                    f"{s.unchanged_notes} unchanged, {s.removed_notes} removed ({s.total_chunks} total sections).\n\n"
                )
                stdout.flush()
            except RouterError as exc:
                stderr.write(f"Error: {exc}\n\n")
                stderr.flush()
            continue
        if lower == ":memory" or lower.startswith(":memory "):
            query = text[len(":memory") :].strip()
            if query:
                stdout.write(format_memory_search(router, query) + "\n\n")
            else:
                stdout.write(format_memory_stats(router) + "\n\n")
            stdout.flush()
            continue
        if lower == ":remember" or lower.startswith(":remember "):
            note_text = text[len(":remember") :].strip()
            if not note_text:
                stdout.write("Usage: :remember <fact, preference, or project note>\n\n")
                stdout.flush()
                continue
            _handle_remember_command(router, note_text, stdin=stdin, stdout=stdout, stderr=stderr)
            continue
        if lower == ":save-session":
            _handle_save_session_command(router, session_memory, stdin=stdin, stdout=stdout, stderr=stderr)
            continue
        if lower in {":reset", ":clear"}:
            session_memory.reset()
            stdout.write("Conversation memory cleared.\n\n")
            stdout.flush()
            continue
        if lower == ":review":
            run_review_session(router, stdin=stdin, stdout=stdout, stderr=stderr)
            continue
        if lower.startswith(":teach"):
            parts = text.split(maxsplit=2)
            if len(parts) < 2:
                stdout.write("Usage: :teach low|medium|high [optional text]\n\n")
                stdout.flush()
                continue
            target_text = parts[2].strip() if len(parts) >= 3 else (last_context or "")
            if not target_text:
                stdout.write("No previous context to teach. Send one first or use `:teach high <text>`.\n\n")
                stdout.flush()
                continue
            try:
                priority = parse_priority_alias(parts[1])
                outcome = router.learn(target_text, priority, source="teach")
                stdout.write(f"{outcome.reason} (total learned in {priority.value}: {outcome.total_learned_in_class})\n\n")
                stdout.flush()
            except RouterError as exc:
                stderr.write(f"Error: {exc}\n\n")
                stderr.flush()
            continue
        if lower == ":config":
            cfg = router.config
            stdout.write(
                f"Config     : {cfg.source_path} (v{cfg.version})\n"
                f"Active mode: {router.mode}\n"
                f"Thresholds : LOW < {cfg.thresholds.medium_min} | "
                f"MEDIUM {cfg.thresholds.medium_min}-{cfg.thresholds.high_min - 1} | "
                f"HIGH >= {cfg.thresholds.high_min}\n"
                f"Analyzer   : {router.analyzer.name}\n"
                f"Provider   : {router.provider.status}\n\n"
            )
            stdout.flush()
            continue
        if lower == ":multi":
            text = _read_multiline(stdin, stdout)

        try:
            response = _render_execution(
                router,
                text,
                verbose=verbose,
                as_json=as_json,
                only_priority=False,
                use_color=use_color,
                stream=stream,
                stdout=stdout,
                history=session_memory.snapshot_history(),
                extra_memory_context=session_memory.format_summary_block(),
            )
            last_context = text
            if response is not None and not response.skipped and response.content:
                session_memory.add_turn(text, response.content)
            if router.last_queued_for_review and not as_json:
                stdout.write(
                    "  [Active Learning] Low confidence -> queued for review (:review) or teach now with `:teach low|medium|high`.\n"
                )
            stdout.write("\n")
            stdout.flush()
        except RouterError as exc:
            stderr.write(f"Error: {exc}\n\n")
            stderr.flush()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-router",
        description="PAI Local AI Router: classifies context into LOW, MEDIUM, or HIGH PRIORITY.",
    )
    parser.add_argument(
        "context",
        nargs="?",
        help="Context text to analyze. If omitted, reads from --file, stdin, or starts interactive mode.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=VALID_MODES,
        default="auto",
        help="Analysis mode: auto (hybrid if ONNX is available), hybrid, semantic, or heuristic.",
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=VALID_PROVIDERS,
        default=None,
        help="Response provider: dry-run (routing only) or ollama (defaults to `default_provider` in providers.json).",
    )
    parser.add_argument(
        "--providers-config",
        type=Path,
        help="Path to a custom providers.json file.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Wait for the complete model response instead of streaming tokens.",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Disable Obsidian-style personal memory vault retrieval for this run.",
    )
    parser.add_argument(
        "--memory-config",
        type=Path,
        help="Path to a custom memory.json file.",
    )
    parser.add_argument(
        "--memory-dir",
        type=Path,
        help="Override the Obsidian Markdown memory vault directory (can point outside the repo).",
    )
    parser.add_argument(
        "--memory-stats",
        action="store_true",
        help="Show memory vault statistics and exit.",
    )
    parser.add_argument(
        "--memory-search",
        metavar="QUERY",
        help="Search the memory vault and display top matching sections.",
    )
    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        help="Path to a text file containing the context to analyze.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        help="Path to a custom rules.json file.",
    )
    parser.add_argument(
        "-e",
        "--examples",
        type=Path,
        help="Path to a custom semantic_examples.json file.",
    )
    parser.add_argument(
        "--learned",
        type=Path,
        help="Path to a custom learned_examples.json file.",
    )
    parser.add_argument(
        "--teach",
        metavar="PRIORITY",
        help="Teach the given context (or --file) under the specified priority: low, medium, or high.",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Start interactive Active Learning review for pending uncertain items.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show learned memory, vault, and review queue statistics.",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="Show local provider status, installed models, and tier mapping.",
    )
    parser.add_argument(
        "--no-auto-review",
        action="store_true",
        help="Disable automatic queueing of low-confidence contexts into the review queue.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Ephemeral privacy mode: disables memory vault access and review-queue logging for this run.",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Explicitly allow downloading the ONNX embedding model if it is not yet cached locally.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Display detected signals and text metrics breakdown.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print the full routing decision (and response if provider enabled) as JSON.",
    )
    parser.add_argument(
        "--only-priority",
        action="store_true",
        help="Print only the priority label (useful for shell scripts).",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors in console output.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        router = AIRouter.from_config_file(
            args.config,
            mode=args.mode,
            provider_name=args.provider,
            providers_config_path=args.providers_config,
            examples_path=args.examples,
            learned_path=args.learned,
            auto_capture_uncertain=not (args.no_auto_review or args.private),
            enable_memory=not (args.no_memory or args.private),
            memory_config_path=args.memory_config,
            memory_dir=args.memory_dir,
            allow_model_download=args.download_model,
        )
    except RouterError as exc:
        stderr.write(f"Configuration error: {exc}\n")
        return 2

    if router.fallback_notice and not args.only_priority and not args.as_json:
        stderr.write(router.fallback_notice + "\n")

    if args.stats:
        stdout.write(format_stats(router) + "\n")
        return 0

    if args.memory_stats:
        stdout.write(format_memory_stats(router) + "\n")
        return 0

    if args.memory_search is not None:
        stdout.write(format_memory_search(router, args.memory_search) + "\n")
        return 0

    if args.models:
        stdout.write(_format_models(router) + "\n")
        return 0

    if args.review:
        if router.mode in {"hybrid", "semantic"}:
            router.warmup()
        return run_review_session(router, stdin=stdin, stdout=stdout, stderr=stderr)

    if args.teach is not None:
        if args.file is not None:
            try:
                text = args.file.read_text(encoding="utf-8")
            except OSError as exc:
                stderr.write(f"Failed to read file '{args.file}': {exc}\n")
                return 1
        elif args.context is not None:
            text = args.context
        else:
            stderr.write("Error: --teach requires a text argument or --file.\n")
            return 1

        try:
            priority = parse_priority_alias(args.teach)
            outcome = router.learn(text, priority, source="cli-teach")
            stdout.write(f"{outcome.reason} (total in {priority.value}: {outcome.total_learned_in_class})\n")
            return 0
        except RouterError as exc:
            stderr.write(f"Error: {exc}\n")
            return 1

    use_color = _supports_color(stdout, disable_color=args.no_color)
    stream = not args.no_stream

    # 1. File input
    if args.file is not None:
        try:
            text = args.file.read_text(encoding="utf-8")
        except OSError as exc:
            stderr.write(f"Failed to read file '{args.file}': {exc}\n")
            return 1
        return _execute_single(
            router,
            text,
            verbose=args.verbose,
            as_json=args.as_json,
            only_priority=args.only_priority,
            use_color=use_color,
            stream=stream,
            stdout=stdout,
            stderr=stderr,
        )

    # 2. Direct positional argument
    if args.context is not None:
        return _execute_single(
            router,
            args.context,
            verbose=args.verbose,
            as_json=args.as_json,
            only_priority=args.only_priority,
            use_color=use_color,
            stream=stream,
            stdout=stdout,
            stderr=stderr,
        )

    # 3. Piped stdin input
    if not (hasattr(stdin, "isatty") and stdin.isatty()):
        piped = stdin.read()
        if piped.strip():
            return _execute_single(
                router,
                piped,
                verbose=args.verbose,
                as_json=args.as_json,
                only_priority=args.only_priority,
                use_color=use_color,
                stream=stream,
                stdout=stdout,
                stderr=stderr,
            )

    # 4. Interactive console REPL
    return run_interactive(
        router,
        verbose=args.verbose,
        as_json=args.as_json,
        use_color=use_color,
        stream=stream,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
    )


def _execute_single(
    router: AIRouter,
    text: str,
    *,
    verbose: bool,
    as_json: bool,
    only_priority: bool,
    use_color: bool,
    stream: bool,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    try:
        response = _render_execution(
            router,
            text,
            verbose=verbose,
            as_json=as_json,
            only_priority=only_priority,
            use_color=use_color,
            stream=stream,
            stdout=stdout,
        )
    except RouterError as exc:
        stderr.write(f"Error: {exc}\n")
        return 1

    stdout.flush()
    if response is not None and response.skipped:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
