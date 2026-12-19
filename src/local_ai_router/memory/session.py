"""Thread-safe sliding conversation memory with asynchronous background rolling summaries."""

from __future__ import annotations

import threading
from typing import Callable, Sequence

from local_ai_router.memory.config import RollingSummaryConfig
from local_ai_router.models import ChatMessage

SummarizerFn = Callable[[str, Sequence[ChatMessage]], str]


def extractive_fallback_summary(
    previous_summary: str,
    overflow_messages: Sequence[ChatMessage],
    *,
    max_chars: int = 900,
) -> str:
    """Fast deterministic fallback compactor when no LLM summarizer is available."""
    lines: list[str] = []
    if previous_summary.strip():
        lines.extend(ln.strip() for ln in previous_summary.strip().splitlines() if ln.strip())

    for msg in overflow_messages:
        snippet = " ".join(msg.content.strip().split())
        if len(snippet) > 140:
            snippet = snippet[:137].rstrip() + "..."
        prefix = "User" if msg.role == "user" else "PAI"
        lines.append(f"- {prefix}: {snippet}")

    # Keep the most recent lines within max_chars budget
    kept: list[str] = []
    total = 0
    for line in reversed(lines):
        if kept and total + len(line) + 1 > max_chars:
            break
        kept.append(line)
        total += len(line) + 1
    kept.reverse()
    return "\n".join(kept)


class SessionMemory:
    """Manage short-term sliding turns plus a background rolling summary of overflowed turns."""

    def __init__(
        self,
        *,
        max_history_turns: int = 6,
        rolling_config: RollingSummaryConfig | None = None,
        summarizer_fn: SummarizerFn | None = None,
    ) -> None:
        self._max_history_turns = max(0, int(max_history_turns))
        self._rolling = rolling_config or RollingSummaryConfig()
        self._summarizer_fn = summarizer_fn

        self._lock = threading.Lock()
        self._history: list[ChatMessage] = []
        self._overflow_buffer: list[ChatMessage] = []
        self._in_flight_batch: list[ChatMessage] = []
        self._rolling_summary: str = ""
        self._generation: int = 0
        self._active_thread: threading.Thread | None = None

    @property
    def turn_count(self) -> int:
        with self._lock:
            return len(self._history) // 2

    @property
    def rolling_summary(self) -> str:
        with self._lock:
            return self._rolling_summary

    def snapshot_history(self) -> list[ChatMessage]:
        """Return a thread-safe copy of the active sliding window messages."""
        with self._lock:
            return list(self._history)

    def format_summary_block(self) -> str:
        """Return a prompt-ready rolling summary block, including any in-flight/pending overflow turns."""
        with self._lock:
            summary = self._rolling_summary.strip()
            pending = list(self._in_flight_batch) + list(self._overflow_buffer)

        if pending:
            summary = extractive_fallback_summary(
                summary,
                pending,
                max_chars=self._rolling.max_summary_chars,
            ).strip()

        if not summary:
            return ""
        return f"[Earlier Conversation Summary]\n{summary}"

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        """Record a completed turn and trigger non-blocking background summarization if needed."""
        if self._max_history_turns <= 0:
            return

        batch_to_summarize: list[ChatMessage] = []
        prev_summary = ""
        gen = 0

        with self._lock:
            self._history.append(ChatMessage(role="user", content=user_text))
            self._history.append(ChatMessage(role="assistant", content=assistant_text))

            max_msgs = self._max_history_turns * 2
            if len(self._history) > max_msgs:
                overflow_count = len(self._history) - max_msgs
                evicted = self._history[:overflow_count]
                del self._history[:overflow_count]
                if self._rolling.enabled:
                    self._overflow_buffer.extend(evicted)

            trigger_msgs = self._rolling.trigger_overflow_turns * 2
            thread_busy = self._active_thread is not None and self._active_thread.is_alive()
            if self._rolling.enabled and not thread_busy and len(self._overflow_buffer) >= trigger_msgs:
                batch_to_summarize = list(self._overflow_buffer)
                self._in_flight_batch = list(batch_to_summarize)
                self._overflow_buffer.clear()
                prev_summary = self._rolling_summary
                gen = self._generation

                worker = threading.Thread(
                    target=self._run_summary_worker,
                    args=(prev_summary, batch_to_summarize, gen),
                    name="pai-rolling-summary",
                    daemon=True,
                )
                self._active_thread = worker
                worker.start()

    def _run_summary_worker(
        self,
        prev_summary: str,
        batch: list[ChatMessage],
        generation: int,
    ) -> None:
        new_summary = ""
        if self._summarizer_fn is not None:
            try:
                candidate = self._summarizer_fn(prev_summary, batch)
                if isinstance(candidate, str) and candidate.strip():
                    new_summary = candidate.strip()
            except Exception:
                new_summary = ""

        if not new_summary:
            new_summary = extractive_fallback_summary(
                prev_summary,
                batch,
                max_chars=self._rolling.max_summary_chars,
            )

        if len(new_summary) > self._rolling.max_summary_chars:
            new_summary = new_summary[: self._rolling.max_summary_chars - 3].rstrip() + "..."

        with self._lock:
            # Discard stale result if :reset occurred while summarizing
            if generation == self._generation:
                self._rolling_summary = new_summary
                self._in_flight_batch.clear()

    def wait_for_summary(self, timeout: float = 5.0) -> None:
        """Wait for any in-flight background summary thread to finish."""
        with self._lock:
            thread = self._active_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def reset(self) -> None:
        """Clear sliding window, overflow buffer, and rolling summary."""
        with self._lock:
            self._generation += 1
            self._history.clear()
            self._overflow_buffer.clear()
            self._in_flight_batch.clear()
            self._rolling_summary = ""

    def build_session_summary_text(self) -> str:
        """Produce a clean Markdown body summarizing the current session for `:save-session`."""
        self.wait_for_summary(timeout=3.0)
        with self._lock:
            prev = self._rolling_summary
            remaining = list(self._in_flight_batch) + list(self._overflow_buffer) + list(self._history)

        if not prev and not remaining:
            return ""

        if self._summarizer_fn is not None and remaining:
            try:
                generated = self._summarizer_fn(prev, remaining)
                if isinstance(generated, str) and generated.strip():
                    return generated.strip()
            except Exception:
                pass

        return extractive_fallback_summary(prev, remaining, max_chars=1600)
