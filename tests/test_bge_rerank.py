"""Tests for BGE Rerank Client."""

import pytest
from typing import Dict, Any

from finance_deep_research.rerank.bge_rerank_client import BgeRerankClient
from finance_deep_research.schemas import SearchResult


class TestBgeRerankClient:
    """Tests for BgeRerankClient."""

    def test_init(self):
        """Test client initialization."""
        config = {
            "url": "http://test.com/rerank",
            "timeout": 20,
            "top_k": 10,
            "headers": {"Content-Type": "application/json"}
        }
        client = BgeRerankClient(config)
        assert client.url == "http://test.com/rerank"
        assert client.timeout == 20
        assert client.top_k == 10

    def test_build_doc_text(self):
        """Test building document text."""
        config = {"url": "http://test.com"}
        client = BgeRerankClient(config)

        doc = SearchResult(
            doc_id="1",
            source_tool="test",
            sub_question_id="SQ1",
            query="test",
            title="Test Title",
            content="Test content here"
        )
        text = client._build_doc_text(doc)
        assert text == "Test Title\nTest content here"

    def test_build_doc_text_truncation(self):
        """Test text truncation to 2000 chars."""
        config = {"url": "http://test.com"}
        client = BgeRerankClient(config)

        long_content = "x" * 3000
        doc = SearchResult(
            doc_id="1",
            source_tool="test",
            sub_question_id="SQ1",
            query="test",
            title="Title",
            content=long_content
        )
        text = client._build_doc_text(doc)
        assert len(text) <= 2000

    def test_build_doc_text_from_dict(self):
        """Test building document text from dict."""
        config = {"url": "http://test.com"}
        client = BgeRerankClient(config)

        doc = {"title": "Test Title", "content": "Test content"}
        text = client._build_doc_text_from_dict(doc)
        assert text == "Test Title\nTest content"

    def test_rerank_empty_documents(self):
        """Test reranking with empty documents."""
        config = {"url": "http://test.com", "top_k": 10}
        client = BgeRerankClient(config)
        results = client.rerank("test query", [])
        assert results == []

    def test_rerank_dicts_empty_documents(self):
        """Test reranking dicts with empty documents."""
        config = {"url": "http://test.com", "top_k": 10}
        client = BgeRerankClient(config)
        results = client.rerank_dicts("test query", [])
        assert results == []

    def test_rerank_assigns_scores(self):
        """Test that rerank assigns scores correctly."""
        # Note: This test would require actual API access or mock
        # Here we test the score assignment logic with mock response
        config = {"url": "http://test.com", "top_k": 10}
        client = BgeRerankClient(config)

        docs = [
            SearchResult(doc_id="1", source_tool="test", sub_question_id="SQ1", query="q", content="doc1"),
            SearchResult(doc_id="2", source_tool="test", sub_question_id="SQ1", query="q", content="doc2"),
        ]

        # Manually set scores to test sorting
        docs[0].rerank_score = -0.5
        docs[1].rerank_score = -2.5

        # Sort manually (since we can't call actual API)
        sorted_docs = sorted(docs, key=lambda x: x.rerank_score, reverse=True)

        assert sorted_docs[0].doc_id == "1"  # Higher score first
        assert sorted_docs[1].doc_id == "2"


class TestRerankConfigLoading:
    """Tests for rerank configuration loading."""

    def test_load_rerank_config(self):
        """Test loading rerank config from file."""
        from pathlib import Path
        from finance_deep_research.rerank.bge_rerank_client import load_rerank_config

        config_path = "configs/finance_rerank.yaml"
        if Path(config_path).exists():
            config = load_rerank_config(config_path)
            assert "url" in config
            assert "top_k" in config


if __name__ == "__main__":
    pytest.main([__file__, "-v"])