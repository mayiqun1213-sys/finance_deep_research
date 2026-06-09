"""HTTP Search Tool for Finance Deep Research Agent."""

import time
import uuid
import requests
from typing import Any, Dict, List, Optional

from finance_deep_research.schemas import SearchResult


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
        sub_question_id: str,
        top_k: Optional[int] = None
    ) -> List[SearchResult]:
        """Execute search and return results.

        Args:
            query: Search query string
            sub_question_id: ID of the sub-question this search belongs to
            top_k: Maximum number of results to return

        Returns:
            List of SearchResult objects
        """
        method = self.config.get("method", "GET").upper()
        url = self.config["url"]
        timeout = self.config.get("timeout", 10)
        params = self._build_params(query)

        print(f"DEBUG HttpSearchTool: {self.name} - method={method}, url={url}")
        print(f"DEBUG HttpSearchTool: {self.name} - params={params}")

        try:
            if method == "GET":
                response = requests.get(url=url, params=params, timeout=timeout)
            elif method == "POST":
                # POST 方式使用 form-urlencoded 格式（key-value pairs）
                response = requests.post(url=url, data=params, timeout=timeout)
            else:
                raise ValueError(f"Unsupported method: {method}")

            print(f"DEBUG HttpSearchTool: {self.name} - status_code={response.status_code}")
            response.raise_for_status()
            raw_data = response.json()
            print(f"DEBUG HttpSearchTool: {self.name} - response keys={list(raw_data.keys()) if isinstance(raw_data, dict) else 'list'}")

        except Exception as e:
            print(f"DEBUG HttpSearchTool: {self.name} - ERROR: {str(e)}")
            # Return error result instead of crashing
            return [
                SearchResult(
                    doc_id=str(uuid.uuid4()),
                    source_tool=self.name,
                    sub_question_id=sub_question_id,
                    query=query,
                    title="SEARCH_ERROR",
                    content=f"{self.name} search failed: {str(e)}",
                    metadata={
                        "error": True,
                        "tool": self.name,
                        "query": query,
                        "exception": str(e)
                    }
                )
            ]

        return self._parse_response(
            raw_data=raw_data,
            query=query,
            sub_question_id=sub_question_id,
            top_k=top_k or self.config.get("max_results", 5)
        )

    def _build_params(self, query: str) -> Dict[str, Any]:
        """Build request parameters from config and query.

        Args:
            query: Search query string

        Returns:
            Dictionary of request parameters
        """
        query_param = self.config.get("query_param", "query")

        # Start with fixed params
        params = dict(self.config.get("fixed_params", {}))
        params[query_param] = query

        # Add time range for semantic searches
        if self.config.get("use_time_range", False):
            start_param = self.config.get("start_param", "pubTsStart")
            end_param = self.config.get("end_param", "pubTsEnd")
            days = int(self.config.get("time_range_days", 365))

            # Unix timestamp in seconds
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
        """Parse API response into SearchResult objects.

        Args:
            raw_data: Raw API response data
            query: Original search query
            sub_question_id: Sub-question ID
            top_k: Maximum results to return

        Returns:
            List of SearchResult objects
        """
        print(f"DEBUG _parse_response: raw_data type={type(raw_data)}, keys={list(raw_data.keys()) if isinstance(raw_data, dict) else 'N/A'}")

        # Check if data has hits
        if isinstance(raw_data, dict):
            data = raw_data.get("data")
            if data:
                print(f"DEBUG _parse_response: data type={type(data)}, keys={list(data.keys()) if isinstance(data, dict) else 'N/A'}")
                hits = data.get("hits") if isinstance(data, dict) else None
                print(f"DEBUG _parse_response: hits={hits}, type={type(hits)}, len={len(hits) if isinstance(hits, list) else 'N/A'}")

        items = self._extract_items(raw_data)
        print(f"DEBUG _parse_response: extracted items count={len(items)}")

        results = []
        for item in items[:top_k]:
            # Extract common fields with fallback keys
            title = self._get_first_existing(
                item,
                ["title", "reportTitle", "newsTitle", "name", "secName", "highlightTitle"]
            )

            content = self._get_first_existing(
                item,
                ["content", "summary", "abstract", "text", "highlight", "desc", "paragraph", "highlightBody", "highlightBodys"]
            )

            # Handle list content (e.g., highlightBodys is a list of dicts)
            if isinstance(content, list):
                # Try to extract text from list of dicts with highlightBody field
                if content and isinstance(content[0], dict):
                    content = " ".join(
                        str(c.get("highlightBody", ""))
                        for c in content
                        if isinstance(c, dict) and c.get("highlightBody")
                    )
                else:
                    # Fallback: convert list to string
                    content = " ".join(str(c) for c in content)
                if not content:
                    content = str(item)

            publish_time = self._get_first_existing(
                item,
                ["publish_time", "publishTime", "pubTime", "pubTs", "date", "pubDate", "publishDate"]
            )

            source = self._get_first_existing(
                item,
                ["source", "sourceName", "orgName", "author", "institution"]
            )

            url = self._get_first_existing(item, ["url", "link", "docUrl", "s3Url"])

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
        """Extract result items from various response formats.

        Args:
            raw_data: Raw API response

        Returns:
            List of item dictionaries
        """
        print(f"DEBUG _extract_items: raw_data={raw_data}")

        if isinstance(raw_data, list):
            return raw_data

        if not isinstance(raw_data, dict):
            return []

        # Special handling for our finance APIs - they have data.hits structure
        data = raw_data.get("data")
        if data and isinstance(data, dict):
            hits = data.get("hits")
            if hits and isinstance(hits, list):
                print(f"DEBUG _extract_items: Found data.hits with {len(hits)} items")
                return hits
            # Also check dataitems for indicator_keyword
            dataitems = data.get("dataitems")
            if dataitems and isinstance(dataitems, list):
                print(f"DEBUG _extract_items: Found data.dataitems with {len(dataitems)} items")
                return dataitems

        # Try common keys for result lists
        for key in ["hits", "data", "result", "results", "items", "list", "records", "docs", "dataitems"]:
            value = raw_data.get(key)

            if isinstance(value, list):
                print(f"DEBUG _extract_items: Found {key} with {len(value)} items")
                return value

            if isinstance(value, dict):
                nested = self._extract_items(value)
                if nested:
                    return nested

        print(f"DEBUG _extract_items: No items found")
        return []

    def _get_first_existing(self, item: Dict[str, Any], keys: List[str]) -> Optional[Any]:
        """Get the first existing value from a list of keys.

        Args:
            item: Item dictionary
            keys: List of keys to try

        Returns:
            First existing value or None
        """
        for key in keys:
            value = item.get(key)
            if value not in [None, "", [], {}]:
                return value
        return None

    def _is_number(self, value: Any) -> bool:
        """Check if a value can be converted to a number.

        Args:
            value: Value to check

        Returns:
            True if value is numeric
        """
        try:
            float(value)
            return True
        except (TypeError, ValueError):
            return False