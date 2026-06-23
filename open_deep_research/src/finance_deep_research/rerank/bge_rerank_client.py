"""BGE Rerank client for Finance Deep Research Agent.

Includes retry with exponential backoff and circuit breaker to handle
BGE Rerank service instability.
"""

import logging
import time
import threading
from typing import Any, Dict, List, Optional

import requests

from finance_deep_research.schemas import SearchResult

logger = logging.getLogger(__name__)


class CircuitBreaker:
    """Simple circuit breaker that trips after N consecutive failures.

    After tripping, it stays open for a cooldown period before allowing
    a single probe request. If the probe succeeds, the circuit closes
    again; otherwise it stays open.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 60.0,
    ):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._consecutive_failures = 0
        self._last_failure_time: float = 0.0
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        """Check whether the circuit breaker is currently tripped (open)."""
        with self._lock:
            if self._consecutive_failures < self.failure_threshold:
                return False
            # Cooldown expired → allow a probe (half-open)
            elapsed = time.monotonic() - self._last_failure_time
            return elapsed < self.cooldown_seconds

    def record_success(self) -> None:
        """Record a successful call — reset failure counter."""
        with self._lock:
            self._consecutive_failures = 0

    def record_failure(self) -> None:
        """Record a failed call — increment counter and timestamp."""
        with self._lock:
            self._consecutive_failures += 1
            self._last_failure_time = time.monotonic()
            if self._consecutive_failures == self.failure_threshold:
                logger.warning(
                    "Circuit breaker tripped after %d consecutive failures. "
                    "Rerank will be skipped for %.0f seconds.",
                    self.failure_threshold,
                    self.cooldown_seconds,
                )


class BgeRerankClient:
    """Client for BGE rerank API with retry and circuit breaker."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize the BGE rerank client.

        Args:
            config: Configuration dictionary with API settings
        """
        self.config = config
        self.url = config.get("url", "http://10.10.201.101:5600/getBgeRank")
        self.timeout = config.get("timeout", 20)
        self.headers = config.get(
            "headers",
            {"Content-Type": "application/json"}
        )
        self.top_k = config.get("top_k", 10)

        # Batch rerank settings — split large document sets into batches
        # to avoid overwhelming the rerank API
        self.batch_size = config.get("batch_size", 20)
        if self.batch_size < 1:
            self.batch_size = 20

        # Retry settings
        self.max_retries = config.get("max_retries", 3)
        self.retry_backoff = config.get("retry_backoff", [1.0, 2.0, 4.0])

        # Circuit breaker
        cb_failure_threshold = config.get("circuit_breaker_failure_threshold", 5)
        cb_cooldown = config.get("circuit_breaker_cooldown_seconds", 60.0)
        self._circuit_breaker = CircuitBreaker(
            failure_threshold=cb_failure_threshold,
            cooldown_seconds=cb_cooldown,
        )

        # Concurrency limiter -- caps in-flight API calls across all threads
        self.max_concurrency = max(config.get("max_concurrency", 5), 1)
        self._semaphore = threading.Semaphore(self.max_concurrency)

        # Concurrency stats for observability
        self._active_count = 0
        self._peak_count = 0
        self._stats_lock = threading.Lock()

        logger.info(
            "BgeRerankClient initialized: max_concurrency=%d, batch_size=%d, max_retries=%d, "
            "circuit_breaker_threshold=%d, circuit_breaker_cooldown=%ds",
            self.max_concurrency, self.batch_size, self.max_retries,
            self._circuit_breaker.failure_threshold,
            int(self._circuit_breaker.cooldown_seconds),
        )

        # Field mappings
        self.req_fields = config.get("request_fields", {
            "query": "query",
            "documents": "paras"
        })
        self.res_fields = config.get("response_fields", {
            "code": "code",
            "scores": "data",
            "message": "message"
        })

    # ------------------------------------------------------------------
    # Internal API call with retry + circuit breaker
    # ------------------------------------------------------------------

    def _call_api(
        self,
        query: str,
        paras: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Call the BGE Rerank API with retry and circuit breaker.

        Returns:
            Parsed JSON response dict on success, or None on failure
            (after all retries are exhausted or circuit is open).
        """
        # Circuit breaker check
        if self._circuit_breaker.is_open:
            logger.debug("Circuit breaker open, skipping rerank API call")
            return None

        payload = {
            self.req_fields["query"]: query,
            self.req_fields["documents"]: paras,
        }

        last_exception: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.url,
                    json=payload,
                    headers=self.headers,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                raw = response.json()

                code = raw.get(self.res_fields["code"])
                if code != 0:
                    msg = raw.get(self.res_fields["message"], "unknown rerank error")
                    logger.warning(
                        "Rerank API returned error (attempt %d/%d): "
                        "code=%s, message=%s",
                        attempt + 1, self.max_retries, code, msg,
                    )
                    last_exception = RuntimeError(
                        f"Rerank API error: code={code}, message={msg}"
                    )
                    # Service-side error — worth retrying
                    self._backoff(attempt)
                    continue

                # Success
                self._circuit_breaker.record_success()
                return raw

            except requests.exceptions.RequestException as e:
                last_exception = e
                logger.warning(
                    "Rerank API request failed (attempt %d/%d): %s",
                    attempt + 1, self.max_retries, e,
                )
                self._backoff(attempt)

        # All retries exhausted
        self._circuit_breaker.record_failure()
        if last_exception:
            logger.error(
                "Rerank API failed after %d retries: %s",
                self.max_retries, last_exception,
            )
        return None

    def _backoff(self, attempt: int) -> None:
        """Sleep with exponential backoff after a failed attempt."""
        if attempt < len(self.retry_backoff):
            delay = self.retry_backoff[attempt]
        else:
            delay = self.retry_backoff[-1] * (2 ** (attempt - len(self.retry_backoff) + 1))
        logger.debug("Retrying in %.1f seconds (attempt %d)", delay, attempt + 1)
        time.sleep(delay)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _rerank_batched(
        self,
        query: str,
        paras: List[str],
        top_k: int,
    ) -> Optional[List[float]]:
        """Call rerank API in batches, then merge scores.

        Splits documents into batches of self.batch_size, calls the API
        for each batch independently, and returns a merged list of scores
        aligned with the original document order.

        Returns:
            List of scores (one per document) on success, or None on
            failure (all batches failed or circuit breaker is open).
        """
        if not paras:
            return []

        if len(paras) <= self.batch_size:
            # Single batch — use original call path
            raw = self._call_api(query, paras)
            if raw is None:
                return None
            scores = raw.get(self.res_fields["scores"], [])
            if len(scores) != len(paras):
                logger.warning(
                    "Rerank score count mismatch: got %d scores for %d documents",
                    len(scores), len(paras),
                )
                return None
            return [float(s) for s in scores]

        # Multi-batch path
        batches: List[tuple] = []  # (start_idx, batch_paras)
        for i in range(0, len(paras), self.batch_size):
            batch_paras = paras[i:i + self.batch_size]
            batches.append((i, batch_paras))

        logger.info(
            "Rerank batching: %d documents split into %d batches (batch_size=%d)",
            len(paras), len(batches), self.batch_size,
        )

        # Collect scores per batch
        all_scores: List[Optional[float]] = [None] * len(paras)
        failed_batches = 0

        for start_idx, batch_paras in batches:
            raw = self._call_api(query, batch_paras)
            if raw is None:
                failed_batches += 1
                logger.warning(
                    "Rerank batch [%d:%d] failed, skipping %d docs",
                    start_idx, start_idx + len(batch_paras), len(batch_paras),
                )
                continue

            scores = raw.get(self.res_fields["scores"], [])
            if len(scores) != len(batch_paras):
                failed_batches += 1
                logger.warning(
                    "Rerank batch [%d:%d] score count mismatch: got %d, expected %d",
                    start_idx, start_idx + len(batch_paras),
                    len(scores), len(batch_paras),
                )
                continue

            for j, score in enumerate(scores):
                all_scores[start_idx + j] = float(score)

        # If all batches failed, treat as total failure
        if failed_batches == len(batches):
            logger.error("All %d rerank batches failed", len(batches))
            return None

        if failed_batches > 0:
            logger.warning(
                "Rerank: %d/%d batches failed, %d docs have no score",
                failed_batches, len(batches),
                sum(1 for s in all_scores if s is None),
            )

        return all_scores

    def rerank(
        self,
        query: str,
        documents: List[SearchResult],
        top_k: Optional[int] = None
    ) -> List[SearchResult]:
        """Rerank documents using BGE rerank API (batched).

        Documents are split into batches of self.batch_size to avoid
        overwhelming the API. Scores from each batch are merged and
        then sorted globally.

        Args:
            query: Query string for reranking
            documents: List of SearchResult objects to rerank
            top_k: Number of top results to return (default from config)

        Returns:
            Reranked list of SearchResult objects with rerank_score set.
            On failure, returns original documents (up to top_k) with
            rerank_error set on each.
        """
        if not documents:
            return []

        top_k = top_k or self.top_k

        # Build document texts for reranking
        paras = [self._build_doc_text(doc) for doc in documents]

        with self._semaphore:
            with self._stats_lock:
                self._active_count += 1
                self._peak_count = max(self._peak_count, self._active_count)
            try:
                scores = self._rerank_batched(query, paras, top_k)
            finally:
                with self._stats_lock:
                    self._active_count -= 1

        if scores is None:
            # API call failed (retries exhausted or circuit breaker open)
            for doc in documents:
                doc.metadata["rerank_error"] = "rerank_api_unavailable"
            return documents[:top_k]

        # Assign rerank scores
        for doc, score in zip(documents, scores):
            if score is not None:
                doc.rerank_score = score
            else:
                doc.metadata["rerank_error"] = "batch_failed"

        # Sort by rerank_score (higher is better), None scores go to bottom
        ranked_docs = sorted(
            documents,
            key=lambda x: x.rerank_score if x.rerank_score is not None else float("-inf"),
            reverse=True
        )

        return ranked_docs[:top_k]

    def rerank_dicts(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Rerank document dictionaries using BGE rerank API (batched).

        Documents are split into batches of self.batch_size to avoid
        overwhelming the API. Scores from each batch are merged and
        then sorted globally.

        Args:
            query: Query string for reranking
            documents: List of document dictionaries to rerank
            top_k: Number of top results to return

        Returns:
            Reranked list of document dictionaries with rerank_score set.
            On failure, returns original documents (up to top_k) with
            rerank_error set on each.
        """
        if not documents:
            return []

        top_k = top_k or self.top_k

        # Build document texts for reranking
        paras = [self._build_doc_text_from_dict(doc) for doc in documents]

        with self._semaphore:
            with self._stats_lock:
                self._active_count += 1
                self._peak_count = max(self._peak_count, self._active_count)
            try:
                scores = self._rerank_batched(query, paras, top_k)
            finally:
                with self._stats_lock:
                    self._active_count -= 1

        if scores is None:
            # API call failed (retries exhausted or circuit breaker open)
            for doc in documents:
                doc["rerank_error"] = "rerank_api_unavailable"
            return documents[:top_k]

        # Assign rerank scores
        for doc, score in zip(documents, scores):
            if score is not None:
                doc["rerank_score"] = float(score)
            else:
                doc["rerank_error"] = "batch_failed"

        # Sort by rerank_score (higher is better), None scores go to bottom
        ranked_docs = sorted(
            documents,
            key=lambda x: x.get("rerank_score", float("-inf")),
            reverse=True
        )

        return ranked_docs[:top_k]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_doc_text(self, doc: SearchResult) -> str:
        """Build text representation of a SearchResult for reranking."""
        title = doc.title or ""
        content = doc.content or ""
        text = f"{title}\n{content}".strip()
        return text[:2000]

    def _build_doc_text_from_dict(self, doc: Dict[str, Any]) -> str:
        """Build text representation of a document dict for reranking."""
        title = doc.get("title", "") or ""
        content = doc.get("content", "") or ""
        text = f"{title}\n{content}".strip()
        return text[:2000]


def load_rerank_config(config_path: str) -> Dict[str, Any]:
    """Load rerank configuration from YAML file."""
    from pathlib import Path
    import yaml

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Rerank config not found: {config_path}")

    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    return config.get("rerank", {})


def get_default_rerank_config_path() -> str:
    """Get the default path to rerank configuration."""
    return "configs/finance_rerank.yaml"
