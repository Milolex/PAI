"""Console interface (CLI + interactive REPL + incremental learning) for the local AI router."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence, TextIO

from local_ai_router.exceptions import RouterError
from local_ai_router.learning import parse_priority_alias
from local_ai_router.models import Priority, RoutingDecision
from local_ai_router.router import VALID_MODES, AIRouter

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


def format_stats(router: AIRouter) -> str:
    stats = router.learning_stats()
    counts = stats["learned_counts"]
    return (
        f"Active mode      : {stats['mode']} ({stats['analyzer']})\n"
        f"Learned memory   : {stats['learned_total']} examples "
        f"(LOW: {counts[Priority.LOW.value]} | MEDIUM: {counts[Priority.MEDIUM.value]} | "
        f"HIGH: {counts[Priority.HIGH.value]})\n"
        f"Per-class limit  : {stats['max_per_priority']} (cosine dedup >= {stats['dedup_threshold']:.2f})\n"
        f"Memory file      : {stats['learned_file']}\n"
        f"Review queue     : {stats['pending_reviews']} pending uncertain items ({stats['review_queue_file']})"
    )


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


def run_interactive(
    router: AIRouter,
    *,
    verbose: bool = False,
    as_json: bool = False,
    use_color: bool = False,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    """Run an interactive console REPL with hot incremental learning."""
    stdout.write(f"=== PAI Local AI Router [mode: {router.mode}] ===\n")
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
        stdout.write(
            f"Model ready (100% local | learned: {learned} | review queue: {pending}).\n"
        )

    stdout.write(
        "Commands: :teach low|medium|high, :review, :stats, :multi, :verbose, :json, :config, :help, :quit\n\n"
    )
    stdout.flush()

    last_context: str | None = None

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
                "  :teach low|medium|high [text] -> hot-learn the last context (or provided text)\n"
                "  :review                       -> review uncertain items captured automatically\n"
                "  :stats                        -> show learned memory and review queue stats\n"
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
            decision = router.route(text)
            last_context = text
            output = format_decision(
                decision,
                verbose=verbose,
                as_json=as_json,
                use_color=use_color,
            )
            stdout.write(output + "\n")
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
        help="Show learned memory and review queue statistics.",
    )
    parser.add_argument(
        "--no-auto-review",
        action="store_true",
        help="Disable automatic queueing of low-confidence contexts into the review queue.",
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
        help="Print the full routing decision as JSON.",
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
            examples_path=args.examples,
            learned_path=args.learned,
            auto_capture_uncertain=not args.no_auto_review,
        )
    except RouterError as exc:
        stderr.write(f"Configuration error: {exc}\n")
        return 2

    if router.fallback_notice and not args.only_priority and not args.as_json:
        stderr.write(router.fallback_notice + "\n")

    if args.stats:
        stdout.write(format_stats(router) + "\n")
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
                stdout=stdout,
                stderr=stderr,
            )

    # 4. Interactive console REPL
    return run_interactive(
        router,
        verbose=args.verbose,
        as_json=args.as_json,
        use_color=use_color,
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
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    try:
        decision = router.route(text)
    except RouterError as exc:
        stderr.write(f"Error: {exc}\n")
        return 1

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
    stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
