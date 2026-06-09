"""Tests for Finance Search Environment."""

import pytest
from pathlib import Path

from finance_deep_research.tools.search_registry import load_search_tools
from finance_deep_research.tools.search_env import SearchEnv
from finance_deep_research.tools.http_search_tool import HttpSearchTool


class TestHttpSearchTool:
    """Tests for HttpSearchTool."""

    def test_init(self):
        """Test tool initialization."""
        config = {
            "name": "test_tool",
            "url": "http://example.com/search",
            "method": "GET",
            "query_param": "q",
            "timeout": 10,
            "max_results": 5,
            "fixed_params": {"size": 5}
        }
        tool = HttpSearchTool(name="test_tool", config=config)
        assert tool.name == "test_tool"
        assert tool.config == config

    def test_build_params_simple(self):
        """Test parameter building without time range."""
        config = {
            "url": "http://example.com/search",
            "method": "GET",
            "query_param": "input",
            "fixed_params": {"size": 5, "highlight": "true"}
        }
        tool = HttpSearchTool(name="test", config=config)
        params = tool._build_params("test query")
        assert params["input"] == "test query"
        assert params["size"] == 5
        assert params["highlight"] == "true"

    def test_build_params_with_time_range(self):
        """Test parameter building with time range."""
        import time
        config = {
            "url": "http://example.com/search",
            "method": "GET",
            "query_param": "query",
            "use_time_range": True,
            "time_range_days": 365,
            "start_param": "pubTsStart",
            "end_param": "pubTsEnd",
            "fixed_params": {"topK": 5}
        }
        tool = HttpSearchTool(name="test", config=config)
        params = tool._build_params("test query")

        assert params["query"] == "test query"
        assert "pubTsStart" in params
        assert "pubTsEnd" in params

        # Check time range is approximately 365 days
        now = int(time.time())
        expected_start = now - 365 * 24 * 3600
        assert abs(params["pubTsStart"] - expected_start) < 100  # Allow small variance

    def test_extract_items_list(self):
        """Test extracting items from list response."""
        tool = HttpSearchTool(name="test", config={})
        raw_data = [{"id": 1, "title": "doc1"}, {"id": 2, "title": "doc2"}]
        items = tool._extract_items(raw_data)
        assert len(items) == 2

    def test_extract_items_dict_with_data(self):
        """Test extracting items from dict response with 'data' key."""
        tool = HttpSearchTool(name="test", config={})
        raw_data = {"data": [{"id": 1}], "code": 0}
        items = tool._extract_items(raw_data)
        assert len(items) == 1

    def test_extract_items_nested(self):
        """Test extracting items from nested response."""
        tool = HttpSearchTool(name="test", config={})
        raw_data = {"result": {"items": [{"id": 1}, {"id": 2}]}}
        items = tool._extract_items(raw_data)
        assert len(items) == 2


class TestSearchRegistry:
    """Tests for search tool registry."""

    def test_load_search_tools_from_config(self):
        """Test loading tools from config file."""
        config_path = "configs/finance_search_tools.yaml"
        if Path(config_path).exists():
            registry = load_search_tools(config_path)
            assert isinstance(registry, dict)
            # Check that enabled tools are loaded
            assert "report_keyword" in registry
            assert isinstance(registry["report_keyword"], HttpSearchTool)

    def test_disabled_tools_not_loaded(self):
        """Test that disabled tools are not loaded."""
        # This test would need a custom config file
        pass


class TestSearchEnv:
    """Tests for SearchEnv."""

    def test_init(self):
        """Test SearchEnv initialization."""
        registry = {"test_tool": HttpSearchTool("test", {"url": "http://test.com"})}
        env = SearchEnv(tool_registry=registry, concurrent=False)
        assert env.tool_registry == registry
        assert env.concurrent == False

    def test_run_empty_query_plan(self):
        """Test running with empty query plan."""
        registry = {}
        env = SearchEnv(tool_registry=registry, concurrent=False)
        results = env.run({"sub_questions": []}, top_k_per_tool=5)
        assert results == {}

    def test_run_with_null_queries(self):
        """Test handling null tool queries."""
        registry = {}
        env = SearchEnv(tool_registry=registry, concurrent=False)
        query_plan = {
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "tool_queries": {
                        "report_keyword": None,
                        "news_keyword": None
                    }
                }
            ]
        }
        results = env.run(query_plan, top_k_per_tool=5)
        assert results["SQ1"] == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])