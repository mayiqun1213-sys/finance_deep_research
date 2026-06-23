"""Regression tests for schema-v3 trajectory quality helpers."""

from finance_deep_research.quality_contracts import (
    assign_sub_question_ids,
    build_numbered_evidence,
    choose_rerank_top_k,
    derive_answer_status,
    extract_previous_queries,
    extract_used_evidence,
    parse_answer_text,
    query_fingerprint,
    source_metadata,
    uncovered_requirements,
)
from finance_deep_research.schemas import InitialPlannerOutput, SCHEMA_VERSION


def test_ids_are_engine_assigned_and_unique_across_rounds():
    first, next_index = assign_sub_question_ids([
        {"id": "SQ2", "question": "a", "query_pair": {"keyword_query": "a", "semantic_query": "a"}},
        {"id": "SQ2", "question": "b", "query_pair": {"keyword_query": "b", "semantic_query": "b"}},
    ])
    followup, final_index = assign_sub_question_ids([
        {"id": "SQ2", "question": "c", "query_pair": {"keyword_query": "c", "semantic_query": "c"}},
    ], start_index=next_index)
    assert [x["sub_question_id"] for x in first + followup] == ["SQ1", "SQ2", "SQ3"]
    assert final_index == 4
    assert all("id" not in x and "question" not in x for x in first + followup)


def test_history_exposes_query_pairs_to_followup():
    history = [{
        "round_id": 1,
        "planned_queries": [{
            "sub_question_id": "SQ1",
            "query_pair": {"keyword_query": "公司 营收", "semantic_query": "公司的营收是多少"},
        }],
    }]
    assert extract_previous_queries(history) == [{
        "round_id": 1,
        "sub_question_id": "SQ1",
        "keyword_query": "公司 营收",
        "semantic_query": "公司的营收是多少",
    }]


def test_fingerprint_is_cross_tool():
    assert query_fingerprint("公司 | 营收") == query_fingerprint("公司 营收")


def test_numbered_evidence_and_deterministic_citations():
    visible, mapping = build_numbered_evidence([
        {"evidence_id": "long-evidence-id-1", "source_tool": "announcement_semantic", "title": "公告", "content": "正文"},
        {"evidence_id": "long-evidence-id-2", "source_tool": "news_keyword", "content": "新闻"},
    ])
    assert visible[0]["number"] == 1
    assert visible[1]["title"]
    numbers, ids = extract_used_evidence("结论[2]，依据[1][2]。", mapping)
    assert numbers == [2, 1]
    assert ids == ["long-evidence-id-2", "long-evidence-id-1"]


def test_plain_markdown_and_old_json_are_both_parsed():
    assert parse_answer_text("## 结论\n内容[1]") == ("## 结论\n内容[1]", "plain_text", "success")
    assert parse_answer_text('{"answer":"旧答案[1]"}') == ("旧答案[1]", "json_fallback", "success")


def test_must_cover_and_status_rules():
    assert uncovered_requirements(["营收", "风险"], ["已覆盖营收"]) == ["风险"]
    assert derive_answer_status("evidence_sufficient", [], "ok") == "complete"
    assert derive_answer_status("max_round_forced", ["风险"], "ok") == "forced"


def test_source_metadata_and_dynamic_top_k():
    assert source_metadata("report_semantic") == {"source_type": "report", "retrieval_mode": "semantic"}
    assert choose_rerank_top_k({"question_type": "fact_lookup"}, {"sub_questions": [{}]}) == 5
    assert choose_rerank_top_k({"question_type": "document_retrieval"}, {}) == 20


def test_schema_v3_accepts_canonical_planner_contract():
    parsed = InitialPlannerOutput.model_validate({
        "question_type": "fact_lookup",
        "sub_questions": [{
            "sub_question_id": "SQ1",
            "sub_question": "查询营收",
            "query_pair": {"keyword_query": "公司 营收", "semantic_query": "公司的营收是多少"},
        }],
    })
    assert SCHEMA_VERSION == "3.0"
    assert parsed.sub_questions[0].sub_question_id == "SQ1"
