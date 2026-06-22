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
            "BgeRerankClient initialized: max_concurrency=%d, max_retries=%d, "
            "circuit_breaker_threshold=%d, circuit_breaker_cooldown=%ds",
            self.max_concurrency, self.max_retries,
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

    def rerank(
        self,
        query: str,
        documents: List[SearchResult],
        top_k: Optional[int] = None
    ) -> List[SearchResult]:
        """Rerank documents using BGE rerank API.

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
                raw = self._call_api(query, paras)
            finally:
                with self._stats_lock:
                    self._active_count -= 1

        if raw is None:
            # API call failed (retries exhausted or circuit breaker open)
            for doc in documents:
                doc.metadata["rerank_error"] = "rerank_api_unavailable"
            return documents[:top_k]

        scores = raw.get(self.res_fields["scores"], [])

        # Check score count matches document count
        if len(scores) != len(documents):
            logger.warning(
                "Rerank score count mismatch: got %d scores for %d documents",
                len(scores), len(documents),
            )
            for doc in documents:
                doc.metadata["rerank_error"] = "score length mismatch"
            return documents[:top_k]

        # Assign rerank scores
        for doc, score in zip(documents, scores):
            doc.rerank_score = float(score)

        # Sort by rerank_score (higher is better)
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
        """Rerank document dictionaries using BGE rerank API.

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
                raw = self._call_api(query, paras)
            finally:
                with self._stats_lock:
                    self._active_count -= 1

        if raw is None:
            # API call failed (retries exhausted or circuit breaker open)
            for doc in documents:
                doc["rerank_error"] = "rerank_api_unavailable"
            return documents[:top_k]

        scores = raw.get(self.res_fields["scores"], [])

        if len(scores) != len(documents):
            logger.warning(
                "Rerank score count mismatch: got %d scores for %d documents",
                len(scores), len(documents),
            )
            for doc in documents:
                doc["rerank_error"] = "score length mismatch"
            return documents[:top_k]

        # Assign rerank scores
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)

        # Sort by rerank_score (higher is better)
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
