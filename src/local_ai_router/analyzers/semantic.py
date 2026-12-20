"""Local semantic analyzer powered by ONNX embeddings, cosine similarity, and hot learning."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_ai_router.analyzers.base import ContextAnalyzer
from local_ai_router.analyzers.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddingBackend,
    FastEmbedBackend,
    dot_product,
    l2_normalize,
)
from local_ai_router.exceptions import ConfigError, InvalidInputError
from local_ai_router.learning import LearningStore, LearnOutcome
from local_ai_router.models import ClassificationResult, Priority, Signal
from local_ai_router.paths import get_cache_root, get_default_config_path, load_default_json_resource

DEFAULT_SEMANTIC_EXAMPLES_PATH = get_default_config_path("semantic_examples.json")
DEFAULT_INDEX_CACHE_PATH = get_cache_root() / "semantic_index.json"


@dataclass(frozen=True)
class SemanticConfig:
    version: str
    model_name: str
    top_k: int
    centroid_weight: float
    temperature: float
    examples: dict[Priority, tuple[str, ...]]
    content_hash: str
    source_path: str = "<in-memory>"


def load_semantic_config_from_dict(
    raw: dict[str, Any],
    source_path: str = "<in-memory>",
) -> SemanticConfig:
    """Validate and construct a SemanticConfig from a dictionary."""
    if not isinstance(raw, dict):
        raise ConfigError("Semantic configuration must be a JSON object.")

    model_name = raw.get("model_name", DEFAULT_MODEL_NAME)
    if not isinstance(model_name, str) or not model_name.strip():
        raise ConfigError("'model_name' must be a non-empty string.")

    top_k = raw.get("top_k", 3)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ConfigError("'top_k' must be an integer >= 1.")

    centroid_weight = raw.get("centroid_weight", 0.3)
    if not isinstance(centroid_weight, (int, float)) or not (0.0 <= float(centroid_weight) <= 1.0):
        raise ConfigError("'centroid_weight' must be between 0.0 and 1.0.")

    temperature = raw.get("temperature", 0.06)
    if not isinstance(temperature, (int, float)) or float(temperature) <= 0.0:
        raise ConfigError("'temperature' must be a number > 0.")

    raw_examples = raw.get("examples")
    if not isinstance(raw_examples, dict):
        raise ConfigError("'examples' must be a JSON object grouped by priority.")

    parsed_examples: dict[Priority, tuple[str, ...]] = {}
    for priority in Priority:
        items = raw_examples.get(priority.value)
        if not isinstance(items, list) or len(items) < 1:
            raise ConfigError(f"'examples.{priority.value}' must contain at least one example.")
        cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
        if len(cleaned) != len(items):
            raise ConfigError(f"'examples.{priority.value}' contains empty or invalid entries.")
        parsed_examples[priority] = tuple(cleaned)

    canonical = json.dumps(
        {
            "model_name": model_name.strip(),
            "examples": {p.value: list(parsed_examples[p]) for p in Priority},
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    return SemanticConfig(
        version=str(raw.get("version", "1.0")),
        model_name=model_name.strip(),
        top_k=top_k,
        centroid_weight=float(centroid_weight),
        temperature=float(temperature),
        examples=parsed_examples,
        content_hash=content_hash,
        source_path=source_path,
    )


def load_semantic_config(path: str | Path | None = None) -> SemanticConfig:
    """Load and validate `semantic_examples.json` from disk or packaged defaults."""
    if path is None:
        raw, source = load_default_json_resource("semantic_examples.json")
        return load_semantic_config_from_dict(raw, source_path=source)

    target = Path(path)
    if not target.is_file():
        raise ConfigError(f"Semantic examples file not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in '{target}': {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Failed to read '{target}': {exc}") from exc
    return load_semantic_config_from_dict(raw, source_path=str(target))


def _softmax(scores: dict[Priority, float], temperature: float) -> dict[Priority, float]:
    scaled = {p: val / temperature for p, val in scores.items()}
    max_val = max(scaled.values())
    exps = {p: math.exp(val - max_val) for p, val in scaled.items()}
    total = sum(exps.values())
    return {p: exps[p] / total for p in Priority}


def _compute_centroid(vectors: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
    dim = len(vectors[0])
    mean_vec = [sum(v[i] for v in vectors) / len(vectors) for i in range(dim)]
    return tuple(l2_normalize(mean_vec))


@dataclass(frozen=True)
class _EmbeddedClass:
    priority: Priority
    examples: tuple[str, ...]
    vectors: tuple[tuple[float, ...], ...]
    centroid: tuple[float, ...]


class SemanticAnalyzer(ContextAnalyzer):
    """Classify context by semantic meaning using local ONNX embeddings and incremental memory."""

    def __init__(
        self,
        semantic_config: SemanticConfig | None = None,
        backend: EmbeddingBackend | None = None,
        index_cache_path: str | Path | None = DEFAULT_INDEX_CACHE_PATH,
        learning_store: LearningStore | None = None,
        max_input_chars: int = 100000,
        allow_model_download: bool = False,
    ) -> None:
        self._config = semantic_config or load_semantic_config()
        self._backend = backend or FastEmbedBackend(
            model_name=self._config.model_name,
            allow_download=allow_model_download,
        )
        self._index_cache_path = Path(index_cache_path) if index_cache_path is not None else None
        self._learning_store = learning_store
        self._max_input_chars = max_input_chars
        self._index: dict[Priority, _EmbeddedClass] | None = None

    @property
    def name(self) -> str:
        return f"local-semantic-onnx ({self._backend.model_name.split('/')[-1]})"

    @property
    def semantic_config(self) -> SemanticConfig:
        return self._config

    @property
    def learning_store(self) -> LearningStore | None:
        return self._learning_store

    @property
    def embedding_backend(self) -> EmbeddingBackend:
        return self._backend

    def warmup(self) -> None:
        """Preload semantic index and ONNX session for minimal latency on the first query."""
        self._ensure_index()
        self._backend.embed(["warmup"])

    def _combined_hash(self) -> str:
        learned_hash = self._learning_store.content_hash() if self._learning_store else "none"
        return f"{self._config.content_hash}:{learned_hash}"

    def _merged_examples(self) -> dict[Priority, tuple[str, ...]]:
        learned = self._learning_store.texts_by_priority() if self._learning_store else {}
        merged: dict[Priority, tuple[str, ...]] = {}
        for priority in Priority:
            base = list(self._config.examples[priority])
            seen = {" ".join(t.lower().split()) for t in base}
            for item in learned.get(priority, ()):
                norm = " ".join(item.lower().split())
                if norm not in seen:
                    base.append(item)
                    seen.add(norm)
            merged[priority] = tuple(base)
        return merged

    def _ensure_index(self) -> dict[Priority, _EmbeddedClass]:
        if self._index is not None:
            return self._index

        cached = self._load_cached_index()
        if cached is not None:
            self._index = cached
            return self._index

        merged = self._merged_examples()
        all_texts: list[str] = []
        slices: dict[Priority, tuple[int, int]] = {}
        cursor = 0
        for priority in Priority:
            ex = merged[priority]
            all_texts.extend(ex)
            slices[priority] = (cursor, cursor + len(ex))
            cursor += len(ex)

        all_vectors = self._backend.embed(all_texts)

        built: dict[Priority, _EmbeddedClass] = {}
        for priority in Priority:
            start, end = slices[priority]
            class_vecs = tuple(tuple(v) for v in all_vectors[start:end])
            built[priority] = _EmbeddedClass(
                priority=priority,
                examples=merged[priority],
                vectors=class_vecs,
                centroid=_compute_centroid(class_vecs),
            )

        self._save_cached_index(built)
        self._index = built
        return self._index

    def learn(
        self,
        text: str,
        priority: Priority,
        *,
        source: str = "teach",
    ) -> LearnOutcome:
        """Hot-learn a validated example (~15 ms) with semantic cosine deduplication."""
        if not isinstance(text, str) or not text.strip():
            raise InvalidInputError("Context to learn cannot be empty.")

        cleaned = text.strip()
        if len(cleaned) > self._max_input_chars:
            raise InvalidInputError(
                f"Context exceeds the maximum allowed length of {self._max_input_chars} characters."
            )

        if self._learning_store is None:
            self._learning_store = LearningStore()

        index = self._ensure_index()
        new_vec = tuple(self._backend.embed([cleaned])[0])

        # Semantic deduplication within target priority class
        target_entry = index[priority]
        max_sim = max((dot_product(new_vec, vec) for vec in target_entry.vectors), default=0.0)
        if max_sim >= self._learning_store.dedup_threshold:
            return LearnOutcome(
                added=False,
                priority=priority,
                reason=(
                    f"A very similar example already exists in {priority.value} "
                    f"(similarity {max_sim:.2f} >= {self._learning_store.dedup_threshold:.2f})."
                ),
                max_existing_similarity=round(max_sim, 3),
                total_learned_in_class=self._learning_store.counts()[priority],
            )

        self._learning_store.add(cleaned, priority, source=source)

        # Synchronize in-memory index directly with the canonical merged examples
        # (handles cross-priority moves and FIFO evictions without re-embedding existing vectors).
        norm = " ".join(cleaned.lower().split())
        vec_lookup: dict[str, tuple[float, ...]] = {}
        for entry in index.values():
            for ex_text, ex_vec in zip(entry.examples, entry.vectors):
                vec_lookup[" ".join(ex_text.lower().split())] = ex_vec
        vec_lookup[norm] = new_vec

        merged = self._merged_examples()
        missing_texts: list[str] = []
        missing_norms: list[str] = []
        for p in Priority:
            for ex_text in merged[p]:
                ex_norm = " ".join(ex_text.lower().split())
                if ex_norm not in vec_lookup:
                    missing_texts.append(ex_text)
                    missing_norms.append(ex_norm)

        if missing_texts:
            computed = self._backend.embed(missing_texts)
            for ex_norm, ex_vec in zip(missing_norms, computed):
                vec_lookup[ex_norm] = tuple(ex_vec)

        updated_index: dict[Priority, _EmbeddedClass] = {}
        for p in Priority:
            ex_tuple = merged[p]
            vecs_tuple = tuple(vec_lookup[" ".join(t.lower().split())] for t in ex_tuple)
            updated_index[p] = _EmbeddedClass(
                priority=p,
                examples=ex_tuple,
                vectors=vecs_tuple,
                centroid=_compute_centroid(vecs_tuple),
            )

        self._index = updated_index
        self._save_cached_index(updated_index)

        return LearnOutcome(
            added=True,
            priority=priority,
            reason=f"Hot-learned under {priority.value} and saved to local memory.",
            max_existing_similarity=round(max_sim, 3),
            total_learned_in_class=self._learning_store.counts()[priority],
        )

    def _load_cached_index(self) -> dict[Priority, _EmbeddedClass] | None:
        if self._index_cache_path is None or not self._index_cache_path.is_file():
            return None
        try:
            data = json.loads(self._index_cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if (
            data.get("model_name") != self._backend.model_name
            or data.get("content_hash") != self._combined_hash()
        ):
            return None

        classes = data.get("classes")
        if not isinstance(classes, dict):
            return None

        loaded: dict[Priority, _EmbeddedClass] = {}
        try:
            for priority in Priority:
                entry = classes[priority.value]
                loaded[priority] = _EmbeddedClass(
                    priority=priority,
                    examples=tuple(entry["examples"]),
                    vectors=tuple(tuple(float(x) for x in vec) for vec in entry["vectors"]),
                    centroid=tuple(float(x) for x in entry["centroid"]),
                )
        except (KeyError, TypeError, ValueError):
            return None
        return loaded

    def _save_cached_index(self, index: dict[Priority, _EmbeddedClass]) -> None:
        if self._index_cache_path is None:
            return
        try:
            self._index_cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "model_name": self._backend.model_name,
                "content_hash": self._combined_hash(),
                "classes": {
                    priority.value: {
                        "examples": list(entry.examples),
                        "vectors": [list(vec) for vec in entry.vectors],
                        "centroid": list(entry.centroid),
                    }
                    for priority, entry in index.items()
                },
            }
            tmp = self._index_cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._index_cache_path)
        except OSError:
            pass

    def analyze(self, context: str) -> ClassificationResult:
        if not isinstance(context, str):
            raise InvalidInputError("Context must be a string.")

        stripped = context.strip()
        if not stripped:
            raise InvalidInputError("Context cannot be empty.")

        if len(stripped) > self._max_input_chars:
            raise InvalidInputError(
                f"Context exceeds the maximum allowed length of {self._max_input_chars} characters."
            )

        index = self._ensure_index()

        start_time = time.perf_counter()
        query_vec = self._backend.embed([stripped])[0]

        affinities: dict[Priority, float] = {}
        best_match_per_class: dict[Priority, tuple[float, str]] = {}

        for priority, entry in index.items():
            sims = [
                (dot_product(query_vec, vec), text)
                for vec, text in zip(entry.vectors, entry.examples)
            ]
            sims.sort(key=lambda pair: pair[0], reverse=True)
            k = min(self._config.top_k, len(sims))
            top_k_mean = sum(score for score, _ in sims[:k]) / k
            centroid_sim = dot_product(query_vec, entry.centroid)

            cw = self._config.centroid_weight
            affinities[priority] = ((1.0 - cw) * top_k_mean) + (cw * centroid_sim)
            best_match_per_class[priority] = sims[0]

        probs = _softmax(affinities, self._config.temperature)
        winner = max(Priority, key=lambda p: probs[p])
        sorted_probs = sorted(probs.values(), reverse=True)
        margin = max(0.0, sorted_probs[0] - sorted_probs[1])

        if winner == Priority.LOW:
            semantic_score = int(round(23.0 - (21.0 * margin)))
        elif winner == Priority.HIGH:
            semantic_score = int(round(67.0 + (31.0 * margin)))
        else:
            tilt = probs[Priority.HIGH] - probs[Priority.LOW]
            semantic_score = int(round(45.0 + (17.0 * tilt)))
        semantic_score = max(0, min(100, semantic_score))

        best_sim, best_example = best_match_per_class[winner]
        raw_confidence = probs[winner]
        if best_sim < 0.35:
            raw_confidence *= max(0.55, best_sim / 0.35)
        confidence = round(max(0.40, min(0.99, raw_confidence)), 3)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        snippet = best_example if len(best_example) <= 80 else best_example[:77] + "..."

        signals = (
            Signal(
                name="semantic_probabilities",
                category="semantic",
                score=semantic_score,
                reason=(
                    f"ONNX semantic affinity -> "
                    f"LOW {probs[Priority.LOW]*100:.0f}% | "
                    f"MEDIUM {probs[Priority.MEDIUM]*100:.0f}% | "
                    f"HIGH {probs[Priority.HIGH]*100:.0f}%."
                ),
            ),
            Signal(
                name="semantic_nearest_example",
                category="semantic",
                score=0,
                reason=f"Nearest reference ({best_sim:.2f}): \"{snippet}\"",
            ),
        )

        return ClassificationResult(
            priority=winner,
            score=semantic_score,
            raw_score=semantic_score,
            confidence=confidence,
            analyzer_name=self.name,
            elapsed_ms=elapsed_ms,
            metrics={
                "chars": len(stripped),
                "words": len(stripped.split()),
                "estimated_tokens": max(1, round(len(stripped) / 4)),
                "questions": stripped.count("?"),
                "max_similarity": round(best_sim, 4),
                "prob_low": round(probs[Priority.LOW], 4),
                "prob_medium": round(probs[Priority.MEDIUM], 4),
                "prob_high": round(probs[Priority.HIGH], 4),
                "affinity_low": round(affinities[Priority.LOW], 4),
                "affinity_medium": round(affinities[Priority.MEDIUM], 4),
                "affinity_high": round(affinities[Priority.HIGH], 4),
            },
            signals=signals,
        )
