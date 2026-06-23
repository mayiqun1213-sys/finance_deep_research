"""Regression tests for schema-v3 trajectory quality helpers."""

from finance_deep_research.quality_contracts import (
    assign_sub_question_ids,
    build_numbered_evidence,
    calculate_query_similarity,
    choose_rerank_top_k,
    count_new_evidence,
    derive_answer_status,
    extract_previous_queries,
    extract_used_evidence,
    get_core_missing_subq_ids,
    normalize_autonomous_assessment,
    normalize_search_value_decision,
    parse_answer_text,
    query_fingerprint,
    query_pairs_similarity_to_history,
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
    assert derive_answer_status("max_round_reached", ["风险"], "ok") == "forced"
    assert derive_answer_status("search_exhausted", ["风险"], "ok") == "partial"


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


def test_partial_original_question_answers_with_limitation():
    result = normalize_autonomous_assessment(
        assessment={"action": "search", "missing": ["希望获得更多细节"]},
        coverage=[{
            "sub_question_id": "SQ1",
            "status": "partial",
            "limitation": "仅有年度口径，缺少季度拆分",
        }],
        original_sub_question_ids=["SQ1"],
        current_round=1,
        max_rounds=3,
    )
    assert result["action"] == "answer"
    assert result["critical_missing_aspects"] == []
    assert result["answer_limitations"] == ["仅有年度口径，缺少季度拆分"]


def test_only_missing_original_question_can_trigger_search():
    result = normalize_autonomous_assessment(
        assessment={
            "action": "search",
            "missing": ["缺少目标公司的核心营收数据"],
            "search_feasibility": {
                "worthwhile": True,
                "strategy_change": "改查公司年度报告的分部收入附注",
            },
        },
        coverage=[{
            "sub_question_id": "SQ1",
            "status": "missing",
            "missing_reason": "缺少目标公司的核心营收数据",
        }],
        original_sub_question_ids=["SQ1"],
        current_round=1,
        max_rounds=3,
    )
    assert result["action"] == "search"
    assert result["critical_missing_aspects"] == ["缺少目标公司的核心营收数据"]


def test_followup_missing_cannot_create_new_completion_criterion():
    result = normalize_autonomous_assessment(
        assessment={"action": "search", "missing": ["补搜问题仍缺少更多案例"]},
        coverage=[
            {"sub_question_id": "SQ1", "status": "covered"},
            {"sub_question_id": "SQ2", "status": "missing", "reason": "更多案例"},
        ],
        original_sub_question_ids=["SQ1"],
        current_round=2,
        max_rounds=3,
    )
    assert result["action"] == "answer"
    assert result["missing_aspects"] == []


def test_max_round_is_safety_bound_not_search_target():
    result = normalize_autonomous_assessment(
        assessment={"action": "search", "missing": ["核心事实不可得"]},
        coverage=[{"sub_question_id": "SQ1", "status": "missing", "reason": "核心事实不可得"}],
        original_sub_question_ids=["SQ1"],
        current_round=3,
        max_rounds=3,
    )
    assert result["action"] == "answer"
    assert result["stop_reason"] == "max_round_reached"
    assert result["missing_aspects"] == ["核心事实不可得"]


def test_answer_with_core_missing_becomes_search_exhausted_and_preserves_gap():
    result = normalize_autonomous_assessment(
        assessment={
            "action": "answer",
            "missing": ["缺少三明市目标政策原文"],
            "search_feasibility": {
                "worthwhile": False,
                "reason": "多轮已覆盖政策名称和发布机构，原文可能未公开",
                "strategy_change": "",
            },
        },
        coverage=[{
            "sub_question_id": "SQ1",
            "status": "missing",
            "missing_reason": "缺少三明市目标政策原文",
        }],
        original_sub_question_ids=["SQ1"],
        current_round=2,
        max_rounds=3,
    )
    assert result["action"] == "answer"
    assert result["stop_reason"] == "search_exhausted"
    assert result["missing_aspects"] == ["缺少三明市目标政策原文"]
    assert "缺少三明市目标政策原文" in result["answer_limitations"]


def test_search_without_actionable_strategy_becomes_exhausted():
    result = normalize_autonomous_assessment(
        assessment={"action": "search", "missing": ["缺少B站季度数据"]},
        coverage=[{"sub_question_id": "SQ1", "status": "missing", "reason": "缺少B站季度数据"}],
        original_sub_question_ids=["SQ1"],
        current_round=2,
        max_rounds=3,
    )
    assert result["action"] == "answer"
    assert result["stop_reason"] == "search_exhausted"


def test_model_answer_with_missing_and_new_strategy_is_normalized_to_search():
    result = normalize_autonomous_assessment(
        assessment={
            "action": "answer",
            "missing": ["缺少2023年数据"],
            "search_feasibility": {
                "worthwhile": True,
                "strategy_change": "改查2023年年报及交易所结构化财务字段",
            },
        },
        coverage=[{"sub_question_id": "SQ1", "status": "missing", "reason": "缺少2023年数据"}],
        original_sub_question_ids=["SQ1"],
        current_round=1,
        max_rounds=3,
    )
    assert result["action"] == "search"
    assert result["stop_reason"] is None


def test_search_yield_counts_only_new_deduplicated_evidence():
    previous = [{"canonical_doc_key": "doc-a", "evidence_id": "E1"}]
    current = [
        {"canonical_doc_key": "doc-a", "evidence_id": "E1"},
        {"canonical_doc_key": "doc-b", "evidence_id": "E2"},
    ]
    assert count_new_evidence(previous, current) == 1
    assert count_new_evidence(current, current) == 0


def test_core_missing_reduction_uses_original_subquestion_ids():
    coverage = [
        {"sub_question_id": "SQ1", "status": "missing"},
        {"sub_question_id": "SQ2", "status": "partial"},
        {"sub_question_id": "SQ3", "status": "missing"},
    ]
    assert get_core_missing_subq_ids(coverage, {"SQ1", "SQ2"}) == {"SQ1"}
    assert get_core_missing_subq_ids({
        "SQ1": {"status": "uncovered"},
        "SQ2": {"status": "partially_covered"},
    }, {"SQ1", "SQ2"}) == {"SQ1"}


def test_query_similarity_uses_full_queries_and_separate_modes():
    history = [{
        "keyword_query": "蔚来 2025 1月 2月 3月 4月 5月 交付量",
        "semantic_query": "蔚来三个品牌2025年1至5月每月交付数据",
    }]
    repeated = [{
        "keyword_query": "蔚来2025 1月2月3月4月5月交付量",
        "semantic_query": "蔚来三个品牌 2025年1至5月 每月交付数据",
    }]
    metrics = query_pairs_similarity_to_history(repeated, history)
    assert metrics["query_similarity_to_history"] >= 0.85
    assert metrics["all_queries_repeated"] is True
    assert calculate_query_similarity("完全不同的数据源查询", [history[0]["semantic_query"]]) < 0.85
    shared_prefix = "相同前缀" * 25
    assert calculate_query_similarity(
        shared_prefix + "公告持股比例" * 20,
        [shared_prefix + "月度交付数据" * 20],
    ) < 0.85


def test_two_consecutive_no_gain_rounds_force_search_exhausted():
    assessment = {
        "action": "search",
        "critical_missing_aspects": ["SQ1：缺少持股比例"],
        "missing_aspects": ["SQ1：缺少持股比例"],
        "answer_limitations": [],
    }
    first = normalize_search_value_decision(assessment, {
        "consecutive_no_gain_rounds": 1,
        "new_evidence_count": 0,
        "missing_aspects_reduced": 0,
    })
    assert first["action"] == "search"
    second = normalize_search_value_decision(assessment, {
        "consecutive_no_gain_rounds": 2,
        "new_evidence_count": 0,
        "missing_aspects_reduced": 0,
    })
    assert second["action"] == "answer"
    assert second["stop_reason"] == "search_exhausted"
    assert second["missing_aspects"] == ["SQ1：缺少持股比例"]
