"""Thread-safe in-memory telemetry for latency, token usage, and RAG quality signals."""

from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Any

import numpy as np


class MetricsCollector:
    """Tracks operational metrics for API responses and the Streamlit dashboard."""

    def __init__(self, max_samples: int = 500) -> None:
        self._lock = Lock()
        self._query_latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._ingest_latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._total_queries: int = 0
        self._refused_queries: int = 0
        self._blocked_injections: int = 0
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._total_ingested_docs: int = 0
        self._duplicate_skips: int = 0
        self._deleted_docs: int = 0
        self._errors: int = 0

    def record_query(
        self,
        *,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        refused: bool,
        injection_blocked: bool = False,
    ) -> None:
        with self._lock:
            self._total_queries += 1
            self._query_latencies_ms.append(latency_ms)
            self._total_prompt_tokens += max(0, prompt_tokens)
            self._total_completion_tokens += max(0, completion_tokens)
            if refused:
                self._refused_queries += 1
            if injection_blocked:
                self._blocked_injections += 1

    def record_ingestion(self, *, latency_ms: float, status: str) -> None:
        with self._lock:
            self._ingest_latencies_ms.append(latency_ms)
            if status in {"indexed", "reindexed"}:
                self._total_ingested_docs += 1
            elif status == "skipped_duplicate":
                self._duplicate_skips += 1

    def record_deletion(self) -> None:
        with self._lock:
            self._deleted_docs += 1

    def record_error(self) -> None:
        with self._lock:
            self._errors += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            q_lats = list(self._query_latencies_ms)
            i_lats = list(self._ingest_latencies_ms)
            avg_q = float(np.mean(q_lats)) if q_lats else 0.0
            p95_q = float(np.percentile(q_lats, 95)) if q_lats else 0.0
            avg_i = float(np.mean(i_lats)) if i_lats else 0.0
            total_tokens = self._total_prompt_tokens + self._total_completion_tokens
            return {
                "total_queries": self._total_queries,
                "refused_queries": self._refused_queries,
                "blocked_injections": self._blocked_injections,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "total_tokens": total_tokens,
                "avg_query_latency_ms": round(avg_q, 2),
                "p95_query_latency_ms": round(p95_q, 2),
                "avg_ingest_latency_ms": round(avg_i, 2),
                "total_ingested_docs": self._total_ingested_docs,
                "duplicate_skips": self._duplicate_skips,
                "deleted_docs": self._deleted_docs,
                "errors": self._errors,
            }
