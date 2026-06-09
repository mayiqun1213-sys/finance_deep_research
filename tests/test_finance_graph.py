"""Tests for Finance Deep Research Graph."""

import pytest
import json
from typing import Dict, Any

from finance_deep_research.finance_state import FinanceAgentState, FinanceInputState
from finance_deep_research.finance_graph import (
    parse_json_with_fallback,
    load_agent_config,
)


class TestJSONParsing:
    """Tests for JSON parsing with fallback."""

    def test_parse_valid_json(self):
        """Test parsing valid JSON."""
        text = '{"action": "search", "normalized_question": "test"}'
        result = parse_json_with_fallback(text)
        assert result["action"] == "search"
        assert result["normalized_question"] == "test"

    def test_parse_json_in_markdown_block(self):
        """Test parsing JSON from markdown code block."""
        text = '''
Here is the result:
```json
{"action": "search", "normalized_question": "test"}
```
'''
        result = parse_json_with_fallback(text)
        assert result["action"] == "search"

    def test_parse_json_in_generic_block(self):
        """Test parsing JSON from generic code block."""
        text = '''
```{"action": "search"}```
'''
        result = parse_json_with_fallback(text)
        assert result["action"] == "search"

    def test_fallback_for_invalid_json(self):
        """Test fallback for invalid JSON."""
        text = "This is not JSON at all"
        result = parse_json_with_fallback(text)
        assert "action" in result
        assert result["action"] == "search"
        assert "normalized_question" in result


class TestAgentConfigLoading:
    """Tests for agent configuration loading."""

    def test_load_agent_config_existing_file(self):
        """Test loading config from existing file."""
        from pathlib import Path
        config_path = "configs/finance_agent.yaml"
        if Path(config_path).exists():
            config = load_agent_config(config_path)
            assert "agent" in config
            assert "max_search_rounds" in config["agent"]

    def test_load_agent_config_missing_file(self):
        """Test loading config returns empty dict for missing file."""
        config = load_agent_config("nonexistent_config.yaml")
        assert config == {}

    def test_default_agent_config(self):
        """Test default agent config loading."""
        config = load_agent_config()
        # Should load from default path or return empty
        assert isinstance(config, dict)


class TestStateDefinitions:
    """Tests for state definitions."""

    def test_finance_input_state(self):
        """Test FinanceInputState structure."""
        state: FinanceInputState = {
            "question": "Test question",
            "max_search_rounds": 3
        }
        assert state["question"] == "Test question"
        assert state["max_search_rounds"] == 3

    def test_finance_agent_state_basic(self):
        """Test basic FinanceAgentState structure."""
        state: FinanceAgentState = {
            "question": "Test question",
            "round_id": 1,
            "next_action": "search",
            "trajectory": []
        }
        assert state["question"] == "Test question"
        assert state["round_id"] == 1


class TestSchemas:
    """Tests for schema definitions."""

    def test_search_result_schema(self):
        """Test SearchResult schema."""
        from finance_deep_research.schemas import SearchResult

        result = SearchResult(
            doc_id="test_1",
            source_tool="report_keyword",
            sub_question_id="SQ1",
            query="test query",
            content="Test content"
        )
        assert result.doc_id == "test_1"
        assert result.source_tool == "report_keyword"
        assert result.rerank_score is None

    def test_evidence_schema(self):
        """Test Evidence schema."""
        from finance_deep_research.schemas import Evidence

        evidence = Evidence(
            evidence_id="E1",
            source_doc_id="doc1",
            source_tool="report_keyword",
            sub_question_id="SQ1",
            support_level=3,
            evidence_type="fact",
            key_facts=["fact1", "fact2"],
            compressed_evidence="Compressed text",
            supported_claim="Claim text"
        )
        assert evidence.evidence_id == "E1"
        assert evidence.support_level == 3


class TestGraphBuilding:
    """Tests for graph building."""

    def test_build_graph_structure(self):
        """Test that graph can be built."""
        from finance_deep_research.finance_graph import build_finance_deep_researcher

        # This test may fail if configs don't exist
        try:
            graph = build_finance_deep_researcher(
                search_tools_config_path="configs/finance_search_tools.yaml",
                rerank_config_path="configs/finance_rerank.yaml",
                agent_config_path="configs/finance_agent.yaml"
            )
            # Graph should be compiled
            assert graph is not None
        except FileNotFoundError:
            pytest.skip("Config files not found")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])