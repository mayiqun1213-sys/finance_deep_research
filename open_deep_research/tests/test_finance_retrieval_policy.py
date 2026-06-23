"""Unit tests for deterministic finance retrieval policies."""

from finance_deep_research.retrieval_policy import (
    canonical_document_key,
    diversify_documents,
    enforce_selected_evidence_policy,
    route_query_pair,
)


def _doc(doc_id: str, tool: str, score: float = 1.0, title: str = ""):
    return {
        "doc_id": doc_id,
        "source_tool": tool,
        "title": title or doc_id,
        "content": f"content-{doc_id}",
        "rerank_score": score,
    }


def test_query_pair_routes_to_every_tool_using_its_query_mode():
    routed = route_query_pair(
        {"semantic_query": "公司的最新经营变化是什么", "keyword_query": "公司 经营 2026"},
    )
    assert all(value for value in routed.values())
    for tool, value in routed.items():
        if tool.endswith("_semantic"):
            assert value == ["公司的最新经营变化是什么"]
        elif tool.endswith("_keyword"):
            assert value == "公司 经营 2026"


def test_tool_suffix_determines_which_query_is_used():
    routed = route_query_pair(
        {"semantic_query": "查找业绩公告中的营收", "keyword_query": "公司 营收 业绩公告"},
    )
    assert routed["announcement_semantic"] == ["查找业绩公告中的营收"]
    assert routed["news_keyword"] == "公司 营收 业绩公告"


def test_diversification_deduplicates_same_file_across_tools_and_keeps_external():
    docs = [
        _doc("A", "report_semantic", 0.99),
        _doc("A", "report_keyword", 0.98),
        _doc("B", "report_semantic", 0.97),
        _doc("C", "news_keyword", 0.80),
        _doc("D", "announcement_semantic", 0.70),
    ]
    selected = diversify_documents(docs, limit=3, max_per_document=1, min_external=1)
    keys = [canonical_document_key(doc) for doc in selected]
    assert len(keys) == len(set(keys)) == 3
    assert any(doc["source_access"] == "external" for doc in selected)


def test_evidence_selection_auto_adds_available_external_and_deduplicates():
    docs = [
        _doc("A", "report_semantic"),
        _doc("A", "report_keyword"),
        _doc("C", "news_keyword"),
    ]
    indices = enforce_selected_evidence_policy([0, 1], docs, require_external=True)
    assert indices == [0, 2]
