"""HTTP Search Tool for finance data sources.

A standalone HTTP-based search tool that can query various finance search APIs.
Supports GET and POST methods, configurable via YAML or dict.
"""

import time
import uuid
import logging
import requests
from typing import Any, Dict, List, Optional

from patical_agent.schemas import SearchResult

logger = logging.getLogger(__name__)


class HttpSearchTool:
    """HTTP-based search tool for finance data sources."""

    def __init__(self, name: str, config: Dict[str, Any]):
        """Initialize the search tool.

        Args:
            name: Tool name identifier
            config: Tool configuration dictionary
        """
        self.name = name
        self.config = config

    def search(
        self,
        query: str,
        sub_question_id: str = "default",
        top_k: Optional[int] = None,
        time_range: Optional[Dict[str, int]] = None,
    ) -> List[SearchResult]:
        """Execute search and return results.

        Args:
            query: Search query string
            sub_question_id: ID of the sub-question this search belongs to
            top_k: Maximum number of results to return
            time_range: Optional dict with 'pubTsStart' and 'pubTsEnd' Unix timestamps
                        to override the tool's default time range config.

        Returns:
            List of SearchResult objects
        """
        method = self.config.get("method", "GET").upper()
        url = self.config["url"]
        timeout = self.config.get("timeout", 10)
        params = self._build_params(query, time_range=time_range)

        logger.debug("%s - method=%s, url=%s, params=%s", self.name, method, url, params)

        try:
            if method == "GET":
                response = requests.get(url=url, params=params, timeout=timeout)
            elif method == "POST":
                response = requests.post(url=url, data=params, timeout=timeout)
            else:
                raise ValueError(f"Unsupported method: {method}")

            logger.debug("%s - status_code=%s", self.name, response.status_code)
            response.raise_for_status()
            raw_data = response.json()
            logger.debug(
                "%s - response keys=%s",
                self.name,
                list(raw_data.keys()) if isinstance(raw_data, dict) else "list"
            )

        except Exception as e:
            logger.warning(
                "Search tool %s failed for query '%s...': %s",
                self.name, query[:50], str(e)
            )
            return []

        return self._parse_response(
            raw_data=raw_data,
            query=query,
            sub_question_id=sub_question_id,
            top_k=top_k or self.config.get("max_results", 5)
        )

    def _build_params(self, query: str, time_range: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        """Build request parameters from config and query.

        Args:
            query: Search query string
            time_range: Optional dict with 'pubTsStart'/'pubTsEnd' Unix timestamps.
                        If provided, overrides the tool's default time range config.
        """
        query_param = self.config.get("query_param", "query")

        params = dict(self.config.get("fixed_params", {}))
        params[query_param] = query

        # Add time range for semantic searches
        if self.config.get("use_time_range", False):
            if time_range and "pubTsStart" in time_range and "pubTsEnd" in time_range:
                # Use time range from query_plan (computed by EffectivenessHelper)
                start_param = self.config.get("start_param", "pubTsStart")
                end_param = self.config.get("end_param", "pubTsEnd")
                params[start_param] = time_range["pubTsStart"]
                params[end_param] = time_range["pubTsEnd"]
            else:
                # Fallback: use tool's default time_range_days
                start_param = self.config.get("start_param", "pubTsStart")
                end_param = self.config.get("end_param", "pubTsEnd")
                days = int(self.config.get("time_range_days", 365))

                end_ts = int(time.time())
                start_ts = end_ts - days * 24 * 3600

                params[start_param] = start_ts
                params[end_param] = end_ts

        return params

    def _parse_response(
        self,
        raw_data: Any,
        query: str,
        sub_question_id: str,
        top_k: int
    ) -> List[SearchResult]:
        """Parse API response into SearchResult objects."""
        logger.debug("_parse_response: raw_data type=%s", type(raw_data))

        items = self._extract_items(raw_data)
        logger.debug("_parse_response: extracted %d items", len(items))

        results = []
        for item in items[:top_k]:
            title = self._get_first_existing(
                item,
                [
                    "title", "reportTitle", "announcementTitle", "newsTitle",
                    "fileName", "documentTitle", "name", "secName", "highlightTitle"
                ]
            )

            content = self._get_first_existing(
                item,
                ["content", "summary", "abstract", "text", "highlight", "desc",
                 "paragraph", "highlightBody", "highlightBodys"]
            )

            # Handle list content (e.g., highlightBodys is a list of dicts)
            if isinstance(content, list):
                if content and isinstance(content[0], dict):
                    content = " ".join(
                        str(c.get("highlightBody", ""))
                        for c in content
                        if isinstance(c, dict) and c.get("highlightBody")
                    )
                else:
                    content = " ".join(str(c) for c in content)
                if not content:
                    content = str(item)

            publish_time = self._get_first_existing(
                item,
                ["publish_time", "publishTime", "pubTime", "pubTs", "date",
                 "pubDate", "publishDate"]
            )

            source = self._get_first_existing(
                item,
                ["source", "sourceName", "orgName", "author", "institution"]
            )

            url = self._get_first_existing(
                item, ["url", "link", "docUrl", "sourceUrl", "downloadUrl", "s3Url"]
            )

            score = self._get_first_existing(
                item,
                ["score", "_score", "similarity", "relevanceScore", "relScore"]
            )

            doc_id = self._get_first_existing(
                item,
                ["id", "docId", "rid", "newsId", "infoId", "_id"]
            ) or str(uuid.uuid4())

            if not content:
                content = str(item)

            results.append(
                SearchResult(
                    doc_id=str(doc_id),
                    source_tool=self.name,
                    sub_question_id=sub_question_id,
                    query=query,
                    title=title,
                    content=content,
                    source=source,
                    publish_time=str(publish_time) if publish_time else None,
                    url=url,
                    raw_score=float(score) if self._is_number(score) else None,
                    metadata=item
                )
            )

        return results

    def _extract_items(self, raw_data: Any) -> List[Dict[str, Any]]:
        """Extract result items from various response formats."""
        if isinstance(raw_data, list):
            return raw_data

        if not isinstance(raw_data, dict):
            return []

        # Special handling for finance APIs with data.hits structure
        data = raw_data.get("data")
        if data and isinstance(data, dict):
            hits = data.get("hits")
            if hits and isinstance(hits, list):
                logger.debug("_extract_items: Found data.hits with %d items", len(hits))
                return hits
            dataitems = data.get("dataitems")
            if dataitems and isinstance(dataitems, list):
                logger.debug("_extract_items: Found data.dataitems with %d items", len(dataitems))
                return dataitems

        # Try common keys for result lists
        for key in ["hits", "data", "result", "results", "items", "list", "records", "docs", "dataitems"]:
            value = raw_data.get(key)

            if isinstance(value, list):
                logger.debug("_extract_items: Found %s with %d items", key, len(value))
                return value

            if isinstance(value, dict):
                nested = self._extract_items(value)
                if nested:
                    return nested

        logger.debug("_extract_items: No items found")
        return []

    @staticmethod
    def _get_first_existing(item: Dict[str, Any], keys: List[str]) -> Optional[Any]:
        """Get the first existing value from a list of keys."""
        for key in keys:
            value = item.get(key)
            if value not in [None, "", [], {}]:
                return value
        return None

    @staticmethod
    def _is_number(value: Any) -> bool:
        """Check if a value can be converted to a number."""
        try:
            float(value)
            return True
        except (TypeError, ValueError):
            return False