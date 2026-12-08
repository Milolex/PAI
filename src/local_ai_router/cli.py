"""Interfaz de consola (CLI + modo interactivo + aprendizaje incremental) para el enrutador local."""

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
    Priority.LOW: "\033[32m",     # Verde
    Priority.MEDIUM: "\033[33m",  # Amarillo
    Priority.HIGH: "\033[31m",    # Rojo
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
    """Formatea una RoutingDecision para impresión en consola."""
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
        f"Prioridad : {priority_display}",
        f"Puntaje   : {cls.score}/100  (confianza: {int(cls.confidence * 100)}% | {cls.elapsed_ms:.2f} ms)",
        f"Motor     : {cls.analyzer_name}",
        f"Ruta local: {decision.target.route_id} [{decision.target.profile}] {dim}({decision.provider_status}){reset}",
    ]

    if verbose:
        metrics_line = (
            f"Métricas  : {cls.metrics['chars']} chars, {cls.metrics['words']} palabras, "
            f"~{cls.metrics['estimated_tokens']} tokens, {cls.metrics['questions']} preguntas"
        )
        lines.append(metrics_line)
        if cls.signals:
            lines.append("Señales   :")
            for signal in cls.signals:
                signed_score = f"{signal.score:+d}" if signal.score != 0 else "info"
                lines.append(f"  - [{signed_score:>4}] ({signal.category}) {signal.reason}")
        else:
            lines.append("Señales   : Ninguna señal de complejidad/urgencia detectada (prioridad base).")

    return "\n".join(lines)


def format_stats(router: AIRouter) -> str:
    stats = router.learning_stats()
    counts = stats["learned_counts"]
    return (
        f"Modo activo       : {stats['mode']} ({stats['analyzer']})\n"
        f"Memoria aprendida : {stats['learned_total']} ejemplos "
        f"(BAJA: {counts[Priority.LOW.value]} | MEDIANA: {counts[Priority.MEDIUM.value]} | "
        f"ALTA: {counts[Priority.HIGH.value]})\n"
        f"Límite por clase  : {stats['max_per_priority']} (dedup coseno >= {stats['dedup_threshold']:.2f})\n"
        f"Archivo memoria   : {stats['learned_file']}\n"
        f"Cola de revisión  : {stats['pending_reviews']} casos dudosos pendientes ({stats['review_queue_file']})"
    )


def _read_multiline(stdin: TextIO, stdout: TextIO) -> str:
    stdout.write("Modo multilínea: pega tu contexto y escribe 'END' en una línea nueva para analizar.\n")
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
    """Sesión guiada de Active Learning para validar casos con baja confianza."""
    items = router.pending_reviews()
    if not items:
        stdout.write("No hay casos dudosos pendientes en la cola de revisión.\n\n")
        stdout.flush()
        return 0

    stdout.write(f"=== Revisión guiada (Active Learning): {len(items)} caso(s) pendiente(s) ===\n")
    stdout.write("Opciones: [1] BAJA  [2] MEDIANA  [3] ALTA  [d] Descartar  [s] Saltar  [q] Salir\n\n")
    stdout.flush()

    learned_count = 0
    dismissed_count = 0

    for idx, item in enumerate(items, start=1):
        sim_str = f"{item.max_similarity:.2f}" if item.max_similarity is not None else "n/a"
        stdout.write(
            f"[{idx}/{len(items)}] Predicción previa: {item.predicted_priority} "
            f"(score={item.score}, conf={int(item.confidence * 100)}%, sim={sim_str})\n"
            f"  Texto: {item.text}\n"
            f"  Clasificación correcta [1/2/3/d/s/q]> "
        )
        stdout.flush()

        answer = stdin.readline()
        if not answer:
            stdout.write("\n")
            break
        choice = answer.strip().lower()
        if choice in {"q", "quit", "salir"}:
            break
        if choice in {"", "s", "skip", "saltar"}:
            stdout.write("  -> Saltado.\n\n")
            continue
        if choice in {"d", "del", "descartar"}:
            router.dismiss_review(item.item_id)
            dismissed_count += 1
            stdout.write("  -> Descartado de la cola.\n\n")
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
        f"Revisión finalizada: {learned_count} aprendido(s), {dismissed_count} descartado(s), "
        f"{router.review_queue.count()} pendiente(s).\n\n"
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
    """Ejecuta un bucle interactivo (REPL) en consola con aprendizaje en caliente."""
    stdout.write(f"=== Enrutador de IA Local [modo: {router.mode}] ===\n")
    if router.mode in {"hybrid", "semantic"}:
        stdout.write("Cargando modelo semántico ONNX local...\n")
        stdout.flush()
        try:
            router.warmup()
        except RouterError as exc:
            stderr.write(f"Error al cargar el modelo semántico: {exc}\n")
            return 1
        pending = router.review_queue.count()
        learned = router.learning_store.total_count()
        stdout.write(
            f"Modelo listo (100% local | aprendidos: {learned} | cola revisión: {pending}).\n"
        )

    stdout.write(
        "Comandos: :teach baja|media|alta, :review, :stats, :multi, :verbose, :json, :config, :help, :quit\n\n"
    )
    stdout.flush()

    last_context: str | None = None

    while True:
        try:
            stdout.write("contexto> ")
            stdout.flush()
            line = stdin.readline()
            if not line:
                stdout.write("\n")
                break
        except KeyboardInterrupt:
            stdout.write("\nSaliendo...\n")
            break

        text = line.strip()
        if not text:
            continue

        lower = text.lower()
        if lower in {":quit", ":exit", ":q"}:
            break
        if lower == ":help":
            stdout.write(
                "Comandos disponibles:\n"
                "  :teach baja|media|alta [texto] -> enseña en caliente el último contexto (o el texto dado)\n"
                "  :review                        -> revisa casos dudosos detectados automáticamente\n"
                "  :stats                         -> muestra memoria aprendida y cola de revisión\n"
                "  :multi                         -> ingresar texto de varias líneas (termina con END)\n"
                "  :verbose                       -> activar/desactivar detalle de señales y métricas\n"
                "  :json                          -> activar/desactivar salida en JSON\n"
                "  :config                        -> mostrar configuración activa\n"
                "  :quit                          -> salir\n\n"
            )
            stdout.flush()
            continue
        if lower == ":verbose":
            verbose = not verbose
            stdout.write(f"Modo verbose: {'ON' if verbose else 'OFF'}\n\n")
            stdout.flush()
            continue
        if lower == ":json":
            as_json = not as_json
            stdout.write(f"Salida JSON: {'ON' if as_json else 'OFF'}\n\n")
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
                stdout.write("Uso: :teach baja|media|alta [texto opcional]\n\n")
                stdout.flush()
                continue
            target_text = parts[2].strip() if len(parts) >= 3 else (last_context or "")
            if not target_text:
                stdout.write("No hay un contexto previo para enseñar. Envía uno primero o usa `:teach alta <texto>`.\n\n")
                stdout.flush()
                continue
            try:
                priority = parse_priority_alias(parts[1])
                outcome = router.learn(target_text, priority, source="teach")
                stdout.write(f"{outcome.reason} (total aprendido en {priority.value}: {outcome.total_learned_in_class})\n\n")
                stdout.flush()
            except RouterError as exc:
                stderr.write(f"Error: {exc}\n\n")
                stderr.flush()
            continue
        if lower == ":config":
            cfg = router.config
            stdout.write(
                f"Configuración: {cfg.source_path} (v{cfg.version})\n"
                f"Modo activo  : {router.mode}\n"
                f"Umbrales     : BAJA < {cfg.thresholds.medium_min} | "
                f"MEDIANA {cfg.thresholds.medium_min}-{cfg.thresholds.high_min - 1} | "
                f"ALTA >= {cfg.thresholds.high_min}\n"
                f"Analizador   : {router.analyzer.name}\n"
                f"Proveedor    : {router.provider.status}\n\n"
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
                    "  [Active Learning] Confianza baja -> guardado en cola (:review) o corrige ahora con `:teach baja|media|alta`.\n"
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
        description="Enrutador de IA local: clasifica contexto en BAJA, MEDIANA o ALTA PRIORIDAD.",
    )
    parser.add_argument(
        "context",
        nargs="?",
        help="Texto de contexto a analizar. Si se omite, lee de --file, stdin o abre modo interactivo.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=VALID_MODES,
        default="auto",
        help="Modo de análisis: auto (híbrido si ONNX está disponible), hybrid, semantic o heuristic.",
    )
    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        help="Ruta a un archivo de texto con el contexto a analizar.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        help="Ruta a un archivo rules.json personalizado.",
    )
    parser.add_argument(
        "-e",
        "--examples",
        type=Path,
        help="Ruta a un archivo semantic_examples.json personalizado.",
    )
    parser.add_argument(
        "--learned",
        type=Path,
        help="Ruta a un archivo learned_examples.json personalizado.",
    )
    parser.add_argument(
        "--teach",
        metavar="PRIORIDAD",
        help="Enseña el contexto dado (o --file) bajo la prioridad indicada: baja, media o alta.",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Abre la revisión interactiva de casos dudosos pendientes (Active Learning).",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Muestra estadísticas de la memoria aprendida y la cola de revisión.",
    )
    parser.add_argument(
        "--no-auto-review",
        action="store_true",
        help="Desactiva el guardado automático de casos con baja confianza en la cola de revisión.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Muestra el desglose de señales detectadas y métricas del texto.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Imprime el resultado completo en formato JSON.",
    )
    parser.add_argument(
        "--only-priority",
        action="store_true",
        help="Imprime únicamente la etiqueta de prioridad (útil para scripts).",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Desactiva colores ANSI en consola.",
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
        stderr.write(f"Error de configuración: {exc}\n")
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
                stderr.write(f"No se pudo leer el archivo '{args.file}': {exc}\n")
                return 1
        elif args.context is not None:
            text = args.context
        else:
            stderr.write("Error: --teach requiere un texto o --file.\n")
            return 1

        try:
            priority = parse_priority_alias(args.teach)
            outcome = router.learn(text, priority, source="cli-teach")
            stdout.write(f"{outcome.reason} (total en {priority.value}: {outcome.total_learned_in_class})\n")
            return 0
        except RouterError as exc:
            stderr.write(f"Error: {exc}\n")
            return 1

    use_color = _supports_color(stdout, disable_color=args.no_color)

    # 1. Entrada desde archivo
    if args.file is not None:
        try:
            text = args.file.read_text(encoding="utf-8")
        except OSError as exc:
            stderr.write(f"No se pudo leer el archivo '{args.file}': {exc}\n")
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

    # 2. Entrada directa por argumento posicional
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

    # 3. Entrada por tubería (stdin no interactivo)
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

    # 4. Modo interactivo en consola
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
