#!/usr/bin/env python3
"""Suite reproducible de evaluación (benchmark local) para el enrutador."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_router import AIRouter  # noqa: E402

BENCHMARKS_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_PATH = BENCHMARKS_DIR / "cases.json"
ADVERSARIAL_CASES_PATH = BENCHMARKS_DIR / "adversarial_cases.json"


def run_benchmark(mode: str = "hybrid", case_files: list[Path] | None = None) -> int:
    paths = case_files or [DEFAULT_CASES_PATH]
    cases: list[dict] = []
    for path in paths:
        cases.extend(json.loads(path.read_text(encoding="utf-8")))

    router = AIRouter(mode=mode, auto_capture_uncertain=False)
    router.warmup()

    passed = 0
    latencies: list[float] = []

    names = ", ".join(p.name for p in paths)
    print(f"\n=== Benchmark Local AI Router [modo: {router.mode}] ({len(cases)} casos: {names}) ===")
    print(f"{'ESTADO':<6} | {'ID':<32} | {'ESPERADO':<17} | {'OBTENIDO':<17} | {'SCORE':>5} | {'CONF':>4} | {'MS':>6}")
    print("-" * 104)

    for case in cases:
        decision = router.route(case["prompt"])
        expected = case["expected"]
        actual = decision.priority.value
        ok = actual == expected
        if ok:
            passed += 1
        cls = decision.classification
        latencies.append(cls.elapsed_ms)

        status = "OK" if ok else "FAIL"
        print(
            f"{status:<6} | {case['id']:<32} | {expected:<17} | {actual:<17} | "
            f"{cls.score:>5} | {int(cls.confidence * 100):>3}% | {cls.elapsed_ms:>6.1f}"
        )

    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
    accuracy = (passed / len(cases) * 100.0) if cases else 0.0
    print("-" * 104)
    print(f"Precisión: {passed}/{len(cases)} ({accuracy:.1f}%) | Latencia media: {avg_ms:.1f} ms\n")
    return 0 if passed == len(cases) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Ejecuta el benchmark local del enrutador.")
    parser.add_argument("--mode", default="hybrid", choices=("hybrid", "semantic", "heuristic"))
    parser.add_argument("--cases", type=Path, help="Ruta a un archivo JSON de casos específico.")
    parser.add_argument(
        "--adversarial",
        action="store_true",
        help="Ejecuta la batería adversarial de casos trampa.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Ejecuta tanto los casos generales como los adversariales.",
    )
    args = parser.parse_args()

    if args.cases is not None:
        files = [args.cases]
    elif args.all:
        files = [DEFAULT_CASES_PATH, ADVERSARIAL_CASES_PATH]
    elif args.adversarial:
        files = [ADVERSARIAL_CASES_PATH]
    else:
        files = [DEFAULT_CASES_PATH]

    return run_benchmark(mode=args.mode, case_files=files)


if __name__ == "__main__":
    raise SystemExit(main())
