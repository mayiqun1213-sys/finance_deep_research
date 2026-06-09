"""BGE Rerank client for Finance Deep Research Agent."""

import requests
from typing import Any, Dict, List, Optional

from finance_deep_research.schemas import SearchResult


class BgeRerankClient:
    """Client for BGE rerank API."""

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
            Reranked list of SearchResult objects with rerank_score set
        """
        if not documents:
            return []

        top_k = top_k or self.top_k

        # Build document texts for reranking
        paras = [self._build_doc_text(doc) for doc in documents]

        # Build request payload
        payload = {
            self.req_fields["query"]: query,
            self.req_fields["documents"]: paras
        }

        try:
            response = requests.post(
                self.url,
                json=payload,
                headers=self.headers,
                timeout=self.timeout
            )
            response.raise_for_status()
            raw = response.json()

        except Exception as e:
            # On failure, return original documents without reranking
            for doc in documents:
                doc.metadata["rerank_error"] = str(e)
            return documents[:top_k]

        # Check response code
        code = raw.get(self.res_fields["code"])
        if code != 0:
            for doc in documents:
                doc.metadata["rerank_error"] = raw.get(
                    self.res_fields["message"], "unknown rerank error"
                )
            return documents[:top_k]

        scores = raw.get(self.res_fields["scores"], [])

        # Check score count matches document count
        if len(scores) != len(documents):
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
            Reranked list of document dictionaries with rerank_score set
        """
        if not documents:
            return []

        top_k = top_k or self.top_k

        # Build document texts for reranking
        paras = [self._build_doc_text_from_dict(doc) for doc in documents]

        # Build request payload
        payload = {
            self.req_fields["query"]: query,
            self.req_fields["documents"]: paras
        }

        try:
            response = requests.post(
                self.url,
                json=payload,
                headers=self.headers,
                timeout=self.timeout
            )
            response.raise_for_status()
            raw = response.json()

        except Exception as e:
            # On failure, return original documents without reranking
            for doc in documents:
                doc["rerank_error"] = str(e)
            return documents[:top_k]

        # Check response code
        code = raw.get(self.res_fields["code"])
        if code != 0:
            for doc in documents:
                doc["rerank_error"] = raw.get(
                    self.res_fields["message"], "unknown rerank error"
                )
            return documents[:top_k]

        scores = raw.get(self.res_fields["scores"], [])

        if len(scores) != len(documents):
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

    def _build_doc_text(self, doc: SearchResult) -> str:
        """Build text representation of a SearchResult for reranking.

        Args:
            doc: SearchResult object

        Returns:
            Text string for reranking
        """
        title = doc.title or ""
        content = doc.content or ""
        text = f"{title}\n{content}".strip()
        return text[:2000]  # Limit to 2000 chars

    def _build_doc_text_from_dict(self, doc: Dict[str, Any]) -> str:
        """Build text representation of a document dict for reranking.

        Args:
            doc: Document dictionary

        Returns:
            Text string for reranking
        """
        title = doc.get("title", "") or ""
        content = doc.get("content", "") or ""
        text = f"{title}\n{content}".strip()
        return text[:2000]  # Limit to 2000 chars


def load_rerank_config(config_path: str) -> Dict[str, Any]:
    """Load rerank configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    from pathlib import Path
    import yaml

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Rerank config not found: {config_path}")

    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    return config.get("rerank", {})


def get_default_rerank_config_path() -> str:
    """Get the default path to rerank configuration.

    Returns:
        Default configuration file path
    """
    return "configs/finance_rerank.yaml"