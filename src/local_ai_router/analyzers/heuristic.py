"""Local deterministic heuristic analyzer: fast, explainable, and dependency-free."""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Sequence

from local_ai_router.analyzers.base import ContextAnalyzer
from local_ai_router.config import RouterConfig, RuleGroup
from local_ai_router.exceptions import InvalidInputError
from local_ai_router.models import ClassificationResult, Priority, Signal

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_SYNTAX_RE = re.compile(
    r"\b(?:def |class |function |async |await |import |from .+ import|SELECT .+ FROM|CREATE TABLE)\b",
    re.IGNORECASE,
)
_STACK_TRACE_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|Exception:|Error:|NullPointerException|"
    r"TypeError:|ValueError:|KeyError:|Segmentation fault|at .+\(.+:\d+\)|File \".+\", line \d+)",
    re.IGNORECASE,
)
_ERROR_CODE_RE = re.compile(
    r"\b(?:ERR|ORA|HTTP|SQLSTATE|SYS|APP|AUTH|DB|EX)[-_ ]?\d{3,5}\b",
    re.IGNORECASE,
)
_QUANTITATIVE_VALUE_RE = re.compile(
    r"(?:\$\s?\d[\d,\.]*|\b\d[\d,\.]*\s?(?:%|USD|EUR|COP|MXN|millones?|millions?|mil|x)\b)",
    re.IGNORECASE,
)
# Bilingual (English + Spanish) quantitative/analytical cues.
_QUANTITATIVE_ASK_RE = re.compile(
    r"\b(?:cuant[oa]s?|calcula\w*|porcentaje|margen|utilidad|ganancia|costo|costos|interes|tasa|"
    r"equilibrio|rentabilidad|volumen|formula|probabilidad|how many|calculate|compute|margin|"
    r"profit|break-even|runway|expected value|revenue|churn|burn rate)\b",
    re.IGNORECASE,
)
# Bilingual (English + Spanish) multi-constraint deductive reasoning cues.
_DEDUCTIVE_CUE_RE = re.compile(
    r"\b(?:deduc\w*|paso a paso|step by step|a la izquierda|a la derecha|al lado|next to|"
    r"inmediatamente|en el centro|si .* entonces|if .* then|demuestra|prove|restriccion\w*|"
    r"constraints?|pistas?|clues?|silogismo|acertijo|puzzle|logica|quien tiene|quien ejerce|"
    r"determina quien|who owns|no es|distint[oa]s)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"[\.!\?;\n]+")
_STRUCTURED_DATA_RE = re.compile(
    r"(?:\{\s*\"[^\"]+\"\s*:|^\s*-\s+\w+:|<\w+[^>]*>.*?</\w+>)",
    re.MULTILINE | re.DOTALL,
)
_MULTI_STEP_RE = re.compile(r"(?:^|\n)\s*(?:\d+[\.\)]|[-*•])\s+\S+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase text, strip Unicode accents/diacritics, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", without_accents).strip()


@dataclass(frozen=True)
class _CompiledRule:
    term: str
    pattern: re.Pattern[str]


def _compile_rule_group(group: RuleGroup) -> tuple[_CompiledRule, ...]:
    """Compile whole-word patterns sorted longest-first to avoid substring collisions."""
    normalized_terms = sorted(
        {normalize_text(term) for term in group.terms if normalize_text(term)},
        key=len,
        reverse=True,
    )
    compiled: list[_CompiledRule] = []
    for term in normalized_terms:
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")
        compiled.append(_CompiledRule(term=term, pattern=pattern))
    return tuple(compiled)


def _match_terms(normalized_text: str, compiled_rules: tuple[_CompiledRule, ...]) -> list[str]:
    """Match rule terms without double-counting overlapping character spans."""
    occupied_spans: list[tuple[int, int]] = []
    matched_terms: list[str] = []

    for rule in compiled_rules:
        match = rule.pattern.search(normalized_text)
        if not match:
            continue
        start, end = match.span()
        if any(not (end <= s or start >= e) for s, e in occupied_spans):
            continue
        occupied_spans.append((start, end))
        matched_terms.append(rule.term)

    return matched_terms


class HeuristicAnalyzer(ContextAnalyzer):
    """Classify context into LOW, MEDIUM, or HIGH PRIORITY using local deterministic signals."""

    def __init__(self, config: RouterConfig) -> None:
        self._config = config
        self._low_rules = _compile_rule_group(config.low_signals)
        self._medium_rules = _compile_rule_group(config.medium_signals)
        self._high_rules = _compile_rule_group(config.high_signals)
        self._urgency_rules = _compile_rule_group(config.urgency_signals)

    @property
    def name(self) -> str:
        return "local-heuristic-v1"

    def analyze(self, context: str) -> ClassificationResult:
        start_time = time.perf_counter()

        if not isinstance(context, str):
            raise InvalidInputError("Context must be a string.")

        stripped = context.strip()
        if not stripped:
            raise InvalidInputError("Context cannot be empty.")

        if len(stripped) > self._config.max_input_chars:
            raise InvalidInputError(
                f"Context exceeds the maximum allowed length of {self._config.max_input_chars} characters."
            )

        normalized = normalize_text(stripped)
        words = _WORD_RE.findall(stripped)
        char_count = len(stripped)
        word_count = len(words)
        estimated_tokens = max(1, round(char_count / 4))
        question_count = stripped.count("?")
        step_count = len(_MULTI_STEP_RE.findall(stripped))

        signals: list[Signal] = []

        # 1. Structural and technical signals
        sw = self._config.structural_weights
        if char_count >= sw.long_length_chars:
            signals.append(
                Signal(
                    name="long_context",
                    category="structure",
                    score=sw.long_length_points,
                    reason=f"Long context ({char_count} chars, ~{estimated_tokens} tokens).",
                )
            )
        elif char_count >= sw.medium_length_chars:
            signals.append(
                Signal(
                    name="medium_context",
                    category="structure",
                    score=sw.medium_length_points,
                    reason=f"Medium-length context ({char_count} chars, ~{estimated_tokens} tokens).",
                )
            )

        if question_count >= sw.multi_question_min:
            signals.append(
                Signal(
                    name="multi_question",
                    category="structure",
                    score=sw.multi_question_points,
                    reason=f"Contains multiple questions ({question_count}).",
                )
            )

        if step_count >= sw.multi_step_min:
            signals.append(
                Signal(
                    name="multi_step_list",
                    category="structure",
                    score=sw.multi_step_points,
                    reason=f"Multi-step or checklist structure ({step_count} items).",
                )
            )

        code_block_match = _CODE_BLOCK_RE.search(stripped)
        has_nontrivial_code_block = False
        if code_block_match:
            inner_lines = [
                ln.strip()
                for ln in code_block_match.group(0).strip("`").splitlines()[1:]
                if ln.strip()
            ]
            inner_chars = sum(len(ln) for ln in inner_lines)
            has_nontrivial_code_block = len(inner_lines) >= 2 or inner_chars >= 45

        if has_nontrivial_code_block or _INLINE_CODE_SYNTAX_RE.search(stripped):
            signals.append(
                Signal(
                    name="code_detected",
                    category="technical",
                    score=sw.code_block_points,
                    reason="Non-trivial source code or technical syntax detected.",
                )
            )

        if _STACK_TRACE_RE.search(stripped):
            signals.append(
                Signal(
                    name="stack_trace_detected",
                    category="technical",
                    score=sw.stack_trace_points,
                    reason="Stack trace or technical exception detected.",
                )
            )

        if _STRUCTURED_DATA_RE.search(stripped):
            signals.append(
                Signal(
                    name="structured_data_detected",
                    category="technical",
                    score=sw.structured_data_points,
                    reason="Structured data detected (JSON/YAML/XML).",
                )
            )

        error_codes = _ERROR_CODE_RE.findall(stripped)
        if error_codes:
            signals.append(
                Signal(
                    name="error_code_detected",
                    category="technical",
                    score=sw.error_code_points,
                    reason=f"Structured error code detected ({', '.join(dict.fromkeys(error_codes))}).",
                )
            )

        quant_values = _QUANTITATIVE_VALUE_RE.findall(stripped)
        if len(quant_values) >= 3 and _QUANTITATIVE_ASK_RE.search(normalized):
            signals.append(
                Signal(
                    name="quantitative_reasoning",
                    category="complexity",
                    score=sw.quantitative_points,
                    reason=f"Multi-step quantitative/financial reasoning ({len(quant_values)} figures).",
                )
            )

        sentence_count = len([s for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()])
        deductive_hits = _DEDUCTIVE_CUE_RE.findall(normalized)
        if len(deductive_hits) >= 2 and sentence_count >= 4:
            signals.append(
                Signal(
                    name="deductive_reasoning",
                    category="complexity",
                    score=sw.deductive_points,
                    reason=f"Multi-constraint logical/deductive reasoning ({sentence_count} premises).",
                )
            )

        # 2. Lexical signals by category (bilingual EN/ES)
        urgency_matches = _match_terms(normalized, self._urgency_rules)
        high_matches = _match_terms(normalized, self._high_rules)
        medium_matches = _match_terms(normalized, self._medium_rules)
        low_matches = _match_terms(normalized, self._low_rules)

        if urgency_matches:
            urgency_score = min(
                len(urgency_matches) * self._config.urgency_signals.weight,
                self._config.urgency_signals.max_contribution,
            )
            signals.append(
                Signal(
                    name="urgency_terms",
                    category="urgency",
                    score=urgency_score,
                    reason=f"Urgency/criticality indicators: {', '.join(urgency_matches)}.",
                )
            )

        if high_matches:
            high_score = min(
                len(high_matches) * self._config.high_signals.weight,
                self._config.high_signals.max_contribution,
            )
            signals.append(
                Signal(
                    name="high_complexity_terms",
                    category="complexity",
                    score=high_score,
                    reason=f"High-complexity technical terms: {', '.join(high_matches)}.",
                )
            )

        if medium_matches:
            medium_score = min(
                len(medium_matches) * self._config.medium_signals.weight,
                self._config.medium_signals.max_contribution,
            )
            signals.append(
                Signal(
                    name="medium_complexity_terms",
                    category="complexity",
                    score=medium_score,
                    reason=f"Medium-complexity terms: {', '.join(medium_matches)}.",
                )
            )

        # Greetings or simple keywords must never downgrade urgent or long/compound prompts.
        has_substantive_signals = bool(urgency_matches or high_matches or medium_matches) or any(
            s.category in {"technical", "complexity"} for s in signals
        )
        if low_matches and not has_substantive_signals and char_count <= 140:
            low_score = max(
                len(low_matches) * self._config.low_signals.weight,
                self._config.low_signals.max_contribution,
            )
            signals.append(
                Signal(
                    name="low_complexity_terms",
                    category="simplicity",
                    score=low_score,
                    reason=f"Simple task indicators: {', '.join(low_matches)}.",
                )
            )

        raw_score = sum(signal.score for signal in signals)
        clamped_score = max(0, min(100, raw_score))
        priority = self._resolve_priority(clamped_score)
        confidence = self._estimate_confidence(clamped_score, priority, signals)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return ClassificationResult(
            priority=priority,
            score=clamped_score,
            raw_score=raw_score,
            confidence=confidence,
            analyzer_name=self.name,
            elapsed_ms=elapsed_ms,
            metrics={
                "chars": char_count,
                "words": word_count,
                "estimated_tokens": estimated_tokens,
                "questions": question_count,
                "steps": step_count,
            },
            signals=tuple(signals),
        )

    def _resolve_priority(self, score: int) -> Priority:
        thresholds = self._config.thresholds
        if score >= thresholds.high_min:
            return Priority.HIGH
        if score >= thresholds.medium_min:
            return Priority.MEDIUM
        return Priority.LOW

    def _estimate_confidence(
        self,
        score: int,
        priority: Priority,
        signals: Sequence[Signal] = (),
    ) -> float:
        # Honest degraded-mode calibration: absence of keywords is NOT high certainty.
        if not signals:
            return 0.48

        thresholds = self._config.thresholds
        if priority == Priority.LOW:
            distance = thresholds.medium_min - score
            span = max(1, thresholds.medium_min)
        elif priority == Priority.HIGH:
            distance = score - thresholds.high_min
            span = max(1, 100 - thresholds.high_min)
        else:
            distance = min(score - thresholds.medium_min, thresholds.high_min - score)
            span = max(1, (thresholds.high_min - thresholds.medium_min) / 2)

        normalized_margin = min(1.0, max(0.0, distance / span))
        has_substantive = any(s.category in {"urgency", "technical", "complexity"} for s in signals)
        if not has_substantive:
            # Simplicity or structure-only matches stay conservatively capped.
            return round(0.55 + (0.21 * normalized_margin), 3)

        # Pure lexical heuristics never claim > 85% certainty without semantic validation.
        return round(0.58 + (0.27 * normalized_margin), 3)
