"""Main LangGraph implementation for Finance Deep Research Agent.

优化版本：
1. 默认启用搜索并发（max_workers=20）
2. Rerank 按 sub_question 并发执行
3. Evidence Selector 输入瘦身（slim_docs_for_selector）
4. 使用 logging 替代 print
5. 统一时间统计体系（TimingLedger + ContextVar）- 完整账本，无缺口，并发安全
6. trajectory 兼容字段使用 node_total_time，禁止外层旧差分口径

修改说明（按技术文档）：
7. 合并 Evidence Selector 和 Sufficiency Judge 为 Evidence Assessor
8. Evidence Assessor 只输出单一 missing_aspects 缺口来源
9. Follow-up Query Planner 根据 missing_aspects 和完整历史 Query 生成下一轮 query_pair
"""

import asyncio
import copy
import json
import logging
import os
import re  # 新增：用于 query normalize 去重
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from finance_deep_research.finance_state import FinanceAgentState, FinanceInputState
from finance_deep_research.schemas import SCHEMA_VERSION
from finance_deep_research.quality_contracts import (
    assign_sub_question_ids,
    build_numbered_evidence,
    count_new_evidence,
    choose_rerank_top_k,
    clean_evidence_content,
    derive_answer_status,
    evidence_title,
    extract_previous_queries,
    extract_used_evidence,
    get_core_missing_subq_ids,
    parse_answer_text,
    normalize_autonomous_assessment,
    normalize_search_value_decision,
    query_fingerprint,
    query_overlap_ratio,
    query_pairs_similarity_to_history,
    source_metadata,
)
from finance_deep_research.finance_prompts import (
    FINANCE_PLANNER_PROMPT,
    EVIDENCE_ASSESSOR_PROMPT,
    FOLLOWUP_PLANNER_PROMPT,
    ANSWER_OUTLINE_PROMPT,
)
from finance_deep_research.tools.search_registry import load_search_tools
from finance_deep_research.tools.search_env import SearchEnv
from finance_deep_research.rerank.bge_rerank_client import BgeRerankClient, load_rerank_config
from finance_deep_research.retrieval_policy import (
    canonical_document_key,
    diversify_documents,
    enforce_selected_evidence_policy,
    evidence_diversity_stats,
    normalize_query_pair,
    route_query_pair,
    source_access,
)
from finance_deep_research.timing_ledger import (
    TimingLedger,
    reset_timing_ledger,
    get_timing_ledger,
    format_timing_report,
)

# 配置 logger
logger = logging.getLogger(__name__)


# Configuration loader
def load_agent_config(config_path: str = "configs/finance_agent.yaml") -> Dict[str, Any]:
    """Load agent configuration from YAML file."""
    config_file = Path(config_path)
    if config_file.exists():
        return yaml.safe_load(config_file.read_text(encoding="utf-8"))
    return {}


# JSON parsing helper with fallback
def parse_json_with_fallback(text: str, fallback: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Parse JSON from LLM output with error handling.

    支持传入 fallback 参数，不同节点可以使用不同的 fallback 值。
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 尝试从 markdown code block 中提取
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    pass
        if "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    pass
        # 使用传入的 fallback 或默认 fallback
        if fallback is not None:
            return fallback
        return {
            "action": "search",
            "sub_questions": []
        }


def fallback_evidence_assessment(
    original_question: str,
    current_round: int,
    max_search_rounds: int,
    raw_text: str = "",
    original_sub_question_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Fallback for Evidence Assessor when JSON parsing fails."""
    coverage = [
        {
            "sub_question_id": sqid,
            "status": "missing",
            "missing_reason": "证据评估结果解析失败，无法确认核心字段是否覆盖",
        }
        for sqid in original_sub_question_ids or []
    ]
    if current_round >= max_search_rounds:
        return {
            "action": "answer",
            "stop_reason": "max_round_reached",
            "selected": [],
            "retained_evidence_ids": [],
            "coverage": coverage,
            "missing": ["证据评估结果解析失败"],
        }

    return {
        "action": "search",
        "selected": [],
        "retained_evidence_ids": [],
        "coverage": coverage,
        "missing": ["当前证据评估失败，尚未形成可验证的核心证据闭环"],
        "search_feasibility": {
            "worthwhile": True,
            "strategy_change": "修正评估输出后，针对原始核心字段重新检索权威来源",
        },
    }


def fallback_followup_plan(state: FinanceAgentState, next_round: int) -> Dict[str, Any]:
    """Build one contract-compliant query pair when follow-up JSON is invalid."""
    original_question = state.get("question", "")
    last_assessment = state.get("last_assessment", {})
    missing_aspects = last_assessment.get("missing_aspects", []) or state.get("coverage_state", {}).get("missing_aspects", []) or []
    focus = "；".join(str(x) for x in missing_aspects) or original_question
    keyword_parts = missing_aspects[:2] or [original_question]
    keyword = " ".join(str(x) for x in keyword_parts if x).strip()[:100]
    strategy_change = (last_assessment.get("followup") or {}).get("strategy_change") or "改用原始公告或结构化字段"
    original_ids = {str(x) for x in state.get("original_sub_question_ids", []) if x}
    missing_parent_ids = [
        str(item.get("sub_question_id"))
        for item in last_assessment.get("coverage_by_sub_question", []) or []
        if str(item.get("sub_question_id")) in original_ids
        and normalize_coverage_status(item.get("status")) == "uncovered"
    ]
    parent_id = missing_parent_ids[0] if missing_parent_ids else ""

    return {
        "sub_questions": [
            {
                "parent_sub_question_id": parent_id,
                "sub_question": focus,
                "why_critical": "该缺口已被 Evidence Assessor 判定为原始核心问题的必要事实",
                "why_previous_search_failed": "上一轮未获得直接证据",
                "strategy_change": strategy_change,
                "target_missing": missing_aspects[:3],
                "query_pair": {
                    "semantic_query": f"{focus}；检索策略：{strategy_change}",
                    "keyword_query": f"{keyword or original_question[:80]} 原始来源",
                },
            }
        ]
    }


def evidence_dedup_key(ev: Dict[str, Any]) -> tuple:
    """Build dedup key for evidence.

    基于源文档去重，而不是基于 evidence_id。
    同一文档可以支持不同 sub_question。
    """
    # A document is identical even when it was returned by another endpoint or
    # used for another sub-question.  Query/sub-question IDs must not be part of
    # the identity; otherwise one file can occupy many evidence slots.
    return (canonical_document_key(ev),)


# ============================================================================
# 新增解析函数和辅助函数（按技术文档）
# ============================================================================

def now_iso() -> str:
    """Get current time in ISO format."""
    return datetime.now().isoformat()


def dedup_list(lst: List[Any]) -> List[Any]:
    """Deduplicate a list while preserving order."""
    seen = set()
    result = []
    for item in lst:
        key = str(item) if isinstance(item, dict) else item
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def ensure_list(value: Any) -> List[Any]:
    """Normalize an optional scalar/list value to list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def normalize_coverage_status(status: Optional[str]) -> str:
    """Normalize coverage status to a stable vocabulary."""
    mapping = {
        "missing": "uncovered",
        "not_covered": "uncovered",
        "not covered": "uncovered",
        "partial": "partially_covered",
    }
    status_text = str(status or "").strip().lower()
    normalized = mapping.get(status_text, status_text)
    if normalized not in {"covered", "partially_covered", "uncovered", "resolved"}:
        return "partially_covered"
    return normalized


def normalize_coverage_entries(
    coverage_entries: List[Dict[str, Any]],
    evidence_pool: List[Dict[str, Any]],
    round_id: int,
) -> List[Dict[str, Any]]:
    """Normalize current-round coverage entries and backfill evidence IDs."""
    normalized_entries: List[Dict[str, Any]] = []
    for item in coverage_entries or []:
        if not isinstance(item, dict):
            continue
        sqid = item.get("sub_question_id")
        if not sqid:
            continue
        status = normalize_coverage_status(item.get("status"))
        supporting_ids = dedup_list(
            (item.get("supporting_evidence_ids") or [])
            + find_evidence_ids_for_sub_question(evidence_pool, sqid)
        )
        if status == "uncovered":
            supporting_ids = []
        normalized_entries.append({
            "sub_question_id": sqid,
            "status": status,
            "reason": item.get("reason") or "",
            "missing_reason": item.get("missing_reason") or "",
            "limitation": item.get("limitation") or "",
            "supporting_evidence_ids": supporting_ids,
            "round_id": round_id,
            "is_active": True,
        })
    return normalized_entries


def derive_core_missing_aspects(
    coverage_entries: List[Dict[str, Any]],
    sub_questions: List[Dict[str, Any]],
) -> List[str]:
    """Derive core missing aspects when the model outputs search without them."""
    sq_text_by_id = {
        sq.get("sub_question_id"): sq.get("sub_question", "")
        for sq in sub_questions or []
        if isinstance(sq, dict)
    }
    missing: List[str] = []
    for cov in coverage_entries or []:
        status = normalize_coverage_status(cov.get("status"))
        if status not in {"partially_covered", "uncovered"}:
            continue
        reason = (cov.get("reason") or "").strip()
        sqid = cov.get("sub_question_id") or ""
        if reason:
            missing.append(f"{sqid}：{reason}")
        elif sq_text_by_id.get(sqid):
            missing.append(f"{sqid}：{sq_text_by_id[sqid]}")

    return dedup_list([str(x) for x in missing if x])


def compact_coverage_state_for_assessor(coverage_state: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the latest active coverage snapshot in assessor input."""
    coverage_state = coverage_state or {}
    by_subq = coverage_state.get("by_sub_question", {}) or {}
    if not isinstance(by_subq, dict):
        by_subq = {}
    active_by_subq = {
        sqid: data
        for sqid, data in by_subq.items()
        if not isinstance(data, dict) or data.get("is_active", True)
    }
    return {
        "by_sub_question": active_by_subq,
        "covered_aspects": coverage_state.get("covered_aspects", []) or [],
        "missing_aspects": coverage_state.get("missing_aspects", []) or [],
        "contradictions": coverage_state.get("contradictions", []) or [],
        "active_sub_question_ids": coverage_state.get("active_sub_question_ids", []) or [],
    }


def normalize_assessor_output(assessment: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize Evidence Assessor LLM output to internal processing format.

    Maps the new slim prompt output schema to the internal processing fields:
    - selected (with indices) → selected_evidence (with useful_indices)
    - coverage (list) → coverage_update (dict with by_sub_question)
    - missing → missing_aspects
    """
    if not isinstance(assessment, dict):
        return assessment

    # Already in old format (has coverage_update or selected_evidence)
    if "coverage_update" in assessment or "selected_evidence" in assessment or "evidence_selection" in assessment:
        return assessment

    result = dict(assessment)

    # Map selected → selected_evidence + evidence_selection
    if "selected" in assessment and "selected_evidence" not in assessment:
        selected = assessment["selected"]
        if isinstance(selected, list):
            mapped = []
            for s in selected:
                if isinstance(s, dict):
                    mapped.append({
                        "sub_question_id": s.get("sub_question_id"),
                        "useful_indices": s.get("indices", []),
                        "evidence_quality": s.get("evidence_quality", []),
                        "evidence_roles": s.get("evidence_roles", []),
                        "reasons": s.get("reasons", []),
                        "directness": s.get("directness", []),
                    })
            result["selected_evidence"] = mapped
            result["evidence_selection"] = mapped

    # Map coverage → coverage_update
    if "coverage" in assessment and "coverage_update" not in assessment:
        coverage = assessment["coverage"]
        if isinstance(coverage, list):
            by_sub_question = []
            for c in coverage:
                if isinstance(c, dict):
                    status = c.get("status", "not_covered")
                    # Normalize status names
                    if status == "partial":
                        status = "partially_covered"
                    elif status in {"missing", "not_covered"}:
                        status = "uncovered"
                    by_sub_question.append({
                        "sub_question_id": c.get("sub_question_id"),
                        "status": status,
                        "reason": (
                            c.get("reason")
                            or c.get("missing_reason")
                            or c.get("limitation")
                            or ""
                        ),
                        "missing_reason": c.get("missing_reason", ""),
                        "limitation": c.get("limitation", ""),
                        "missing_entities": c.get("missing_entities", []),
                    })
            result["coverage_update"] = {"by_sub_question": by_sub_question}

    # Map missing → missing_aspects
    if "missing" in assessment and "missing_aspects" not in assessment:
        result["missing_aspects"] = assessment["missing"] if isinstance(assessment["missing"], list) else [str(assessment["missing"])]

    # Map retained_evidence_ids (passed through, used later)
    # stop_reason is already in the same format

    return result


def finalize_evidence_assessment(
    assessment: Dict[str, Any],
    current_coverage: List[Dict[str, Any]],
    sub_questions: List[Dict[str, Any]],
    current_round: int,
    max_search_rounds: int,
    force_answer_on_max_round: bool,
    must_cover: Optional[List[str]] = None,
    original_sub_question_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Preserve Assessor autonomy; only validate that search has an original core missing."""
    assessment = assessment if isinstance(assessment, dict) else {}
    coverage_update = assessment.get("coverage_update") or {}
    covered_aspects = (
        assessment.get("covered_aspects")
        or coverage_update.get("covered_aspects")
        or []
    )
    contradictions = (
        assessment.get("contradictions")
        or coverage_update.get("contradictions")
        or []
    )
    original_ids = original_sub_question_ids or [
        item.get("sub_question_id") for item in current_coverage if item.get("sub_question_id")
    ]
    normalized = normalize_autonomous_assessment(
        assessment={
            **assessment,
            "covered_aspects": dedup_list([str(x) for x in ensure_list(covered_aspects) if x]),
            "contradictions": dedup_list([str(x) for x in ensure_list(contradictions) if x]),
        },
        coverage=current_coverage,
        original_sub_question_ids=original_ids,
        current_round=current_round,
        max_rounds=max_search_rounds,
    )
    return {
        "action": normalized["action"],
        "decision_reason": normalized.get("decision_reason") or "",
        "stop_reason": normalized.get("stop_reason"),
        "covered_aspects": normalized.get("covered_aspects", []),
        "missing_aspects": normalized.get("critical_missing_aspects", []),
        "critical_missing_aspects": normalized.get("critical_missing_aspects", []),
        "contradictions": normalized.get("contradictions", []),
        "answer_limitations": normalized.get("answer_limitations", []),
        "limitations": normalized.get("answer_limitations", []),
        "next_search_strategy": normalized.get("next_search_strategy", ""),
        "freshness_status": assessment.get("freshness_status") or "unknown",
        "freshness_reason": assessment.get("freshness_reason") or "",
    }


def make_evidence_id(round_id: int, sub_question_id: str, doc_id: str, source_tool: str) -> str:
    """Generate unique evidence ID."""
    return f"E_{round_id}_{sub_question_id}_{doc_id}_{source_tool}_{uuid.uuid4().hex[:6]}"


def evidence_exists(evidence_pool: List[Dict[str, Any]], evidence_id: str) -> bool:
    """Check if evidence already exists in pool."""
    return any(ev.get("evidence_id") == evidence_id for ev in evidence_pool)


def find_evidence_ids_for_sub_question(evidence_pool: List[Dict[str, Any]], sub_question_id: str) -> List[str]:
    """Find all evidence IDs supporting a sub_question."""
    return [
        ev.get("evidence_id")
        for ev in evidence_pool
        if (
            ev.get("source_sub_question_id") == sub_question_id
            or ev.get("sub_question_id") == sub_question_id
            or sub_question_id in (ev.get("supporting_sub_question_ids") or [])
        )
    ]


def convert_queries_to_tool_queries(
    sub_questions: List[Dict[str, Any]],
    available_tools: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Expand the canonical query_pair to the fixed seven-tool execution plan."""
    converted = []
    for sq in sub_questions or []:
        if not isinstance(sq, dict):
            continue
        sq_copy = dict(sq)
        sq_copy["query_pair"] = normalize_query_pair(
            sq_copy.get("query_pair"), fallback=sq_copy.get("sub_question") or ""
        )
        sq_copy["tool_queries"] = route_query_pair(
            sq_copy["query_pair"], available_tools=available_tools
        )
        converted.append(sq_copy)
    return converted


def normalize_sub_questions(sub_questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize to the schema-v3 abstract query-pair contract."""
    normalized = []
    for sq in sub_questions or []:
        if not isinstance(sq, dict):
            continue
        sub_question = sq.get("sub_question") or sq.get("question") or ""
        sq_copy = {
            "sub_question": sub_question,
            "query_pair": normalize_query_pair(sq.get("query_pair"), fallback=sub_question),
        }
        for key in (
            "target_missing",
            "why_critical",
            "why_previous_search_failed",
            "strategy_change",
            "parent_sub_question_id",
        ):
            if sq.get(key):
                sq_copy[key] = sq[key]
        normalized.append(sq_copy)
    return normalized


def strip_nested_current_query_plan(obj: Any) -> Any:
    """Recursively remove nested current_query_plan keys from planner/search plan payloads.

    The model and earlier compatibility code may accidentally create structures like
    current_query_plan.current_query_plan.  For downstream trajectory training,
    current_query_plan must be a legacy alias of active_plan only, never a wrapper.
    """
    if isinstance(obj, list):
        return [strip_nested_current_query_plan(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    cleaned = {}
    for k, v in obj.items():
        if k == "current_query_plan":
            continue
        cleaned[k] = strip_nested_current_query_plan(v)
    return cleaned


def unwrap_planner_payload(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten repeatedly nested planner payloads.

    Preferred schema is {action, question_context, search_plan}.  This helper
    tolerates older outputs where the useful schema was placed under one or
    more current_query_plan wrappers.
    """
    if not isinstance(raw, dict):
        return {}

    payload = raw
    seen_ids = set()
    while isinstance(payload, dict) and payload.get("current_query_plan") and not (payload.get("question_context") and payload.get("search_plan")):
        obj_id = id(payload)
        if obj_id in seen_ids:
            break
        seen_ids.add(obj_id)
        nxt = payload.get("current_query_plan")
        if not isinstance(nxt, dict):
            break
        payload = nxt

    # If the current level is still a wrapper containing another proper wrapper, prefer the deepest proper schema.
    while isinstance(payload, dict) and isinstance(payload.get("current_query_plan"), dict):
        nested = payload.get("current_query_plan")
        if nested.get("question_context") and nested.get("search_plan"):
            payload = nested
        else:
            break

    return payload if isinstance(payload, dict) else {}


def build_planner_output_for_trace(question_context: Dict[str, Any], active_plan: Dict[str, Any]) -> Dict[str, Any]:
    """Build a flat, training-friendly planner output for trajectory/node_trace.

    IMPORTANT: current_query_plan is kept only as a legacy alias of active_plan.
    It must not contain question_context/search_plan/current_query_plan again.
    """
    clean_plan = strip_nested_current_query_plan(active_plan or {})
    clean_qc = strip_nested_current_query_plan(question_context or {})
    sub_questions = clean_plan.get("sub_questions", []) or []
    return {
        "action": clean_plan.get("action", "search"),
        "question_context": clean_qc,
        "search_plan": clean_plan,
        "normalized_question": clean_qc.get("normalized_question"),
        "question_type": clean_qc.get("question_type"),
        "intent": clean_qc.get("intent"),
        "entities": clean_qc.get("entities", []),
        "time_scope": clean_qc.get("time_scope"),
        "sub_questions": sub_questions,
        "decomposition_needed": clean_plan.get("decomposition_needed", bool(sub_questions)),
        "global_constraints": clean_plan.get("global_constraints", {}),
        "current_query_plan": clean_plan,
    }


def compact_sub_questions_for_trace(sub_questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compact sub_questions for Evidence Assessor / trajectory input.

    Keep IDs aligned with reranked_results keys, but remove heavy tool_queries
    because assessor training should focus on question/result/coverage.
    """
    compact = []
    for sq in sub_questions or []:
        if not isinstance(sq, dict):
            continue
        compact.append({
            "sub_question_id": sq.get("sub_question_id"),
            "sub_question": sq.get("sub_question"),
            "target_missing": sq.get("target_missing", []),
            "parent_sub_question_id": sq.get("parent_sub_question_id"),
        })
    return compact


def parse_planner_output(
    raw: Dict[str, Any], question: str, current_date: str, max_sub_questions: int = 6
) -> Dict[str, Any]:
    """Parse Planner LLM output into question_context + active_plan.

    This parser is deliberately defensive. It accepts:
    1. new schema: {action, question_context, search_plan}
    2. old wrapper: {current_query_plan: {question_context, search_plan}}
    3. accidentally nested wrapper: {current_query_plan: {current_query_plan: ...}}
    4. legacy flat schema: {normalized_question, sub_questions, ...}

    The returned active_plan is always the only executable search plan. It never
    contains current_query_plan, so trajectory cannot contain multi-level nesting.
    """
    raw = raw if isinstance(raw, dict) else {}
    payload = unwrap_planner_payload(raw)

    if payload.get("question_context") and payload.get("search_plan"):
        qc = payload.get("question_context") or {}
        sp = payload.get("search_plan") or {}
        action = payload.get("action", sp.get("action", "search"))
    else:
        qc = {
            "normalized_question": payload.get("normalized_question") or raw.get("normalized_question"),
            "question_type": payload.get("question_type") or raw.get("question_type"),
            "intent": payload.get("intent") or raw.get("intent"),
            "entities": payload.get("entities") or raw.get("entities") or [],
            "time_scope": payload.get("time_scope") or raw.get("time_scope"),
        }
        sp = {
            "round_id": payload.get("round_id", 1),
            "plan_type": payload.get("plan_type", "initial"),
            "decomposition_needed": payload.get("decomposition_needed", True),
            "sub_questions": payload.get("sub_questions") or raw.get("sub_questions") or [],
            "global_constraints": payload.get("global_constraints") or payload.get("constraints") or {},
        }
        action = payload.get("action") or raw.get("action") or "search"

    normalized_question = qc.get("normalized_question") or question
    question_context = strip_nested_current_query_plan({
        "original_question": qc.get("original_question") or question,
        "question": qc.get("question") or normalized_question,
        "normalized_question": normalized_question,
        "question_type": qc.get("question_type") or "fact_lookup",
        "intent": qc.get("intent") or "",
        "entities": qc.get("entities") or [],
        "time_scope": qc.get("time_scope") or "",
        "current_date": qc.get("current_date") or current_date,
        "global_constraints": sp.get("global_constraints", {}),
        "output_requirements": payload.get("output_requirements") or raw.get("output_requirements") or {},
        "hypotheses_to_verify": payload.get("hypotheses_to_verify") or raw.get("hypotheses_to_verify") or [],
    })

    sub_questions = normalize_sub_questions(sp.get("sub_questions", []))[:max_sub_questions]
    if not sub_questions:
        sub_questions = normalize_sub_questions([{
            "id": "SQ1",
            "question": normalized_question,
            "query_pair": {
                "semantic_query": normalized_question,
                "keyword_query": normalized_question,
            },
        }])
    sub_questions, next_sub_question_index = assign_sub_question_ids(sub_questions, start_index=1)
    global_constraints = copy.deepcopy(sp.get("global_constraints", {}) or {})
    output_requirements = payload.get("output_requirements") or raw.get("output_requirements") or {}
    if output_requirements:
        global_constraints["output_requirements"] = output_requirements
    active_plan = strip_nested_current_query_plan({
        "round_id": sp.get("round_id", 1),
        "plan_type": sp.get("plan_type", "initial"),
        "action": sp.get("action", action),
        "decomposition_needed": sp.get("decomposition_needed", bool(sub_questions)),
        "sub_questions": sub_questions,
        "global_constraints": global_constraints,
    })

    return {
        "question_context": question_context,
        "active_plan": active_plan,
        "next_sub_question_index": next_sub_question_index,
    }


def summarize_plan(active_plan: Dict[str, Any]) -> Dict[str, Any]:
    """Generate round_plans summary entry from active_plan."""
    return {
        "round_id": active_plan.get("round_id"),
        "plan_type": active_plan.get("plan_type"),
        "sub_questions": [
            {
                key: sq.get(key)
                for key in (
                    "sub_question_id", "parent_sub_question_id", "sub_question",
                    "target_missing", "why_critical", "why_previous_search_failed", "strategy_change", "query_pair"
                )
                if sq.get(key) not in (None, "", [])
            }
            for sq in active_plan.get("sub_questions", [])
        ],
        "query_fingerprints": [],
        "created_by": "planner" if active_plan.get("plan_type") == "initial" else "followup_planner",
    }


def compact_active_plan_for_assessor(active_plan: Dict[str, Any]) -> Dict[str, Any]:
    """Compact active_plan for Evidence Assessor input.

    移除 tool_queries，保留必要信息。
    """
    compact_sub_questions = []
    for sq in active_plan.get("sub_questions", []):
        compact_sub_questions.append({
            "sub_question_id": sq.get("sub_question_id"),
            "sub_question": sq.get("sub_question"),
            "query_pair": sq.get("query_pair", {}),
            "executed_tool_queries": {
                name: value
                for name, value in (sq.get("tool_queries") or {}).items()
                if value
            },
        })

    return {
        "round_id": active_plan.get("round_id"),
        "plan_type": active_plan.get("plan_type"),
        "sub_questions": compact_sub_questions,
        "global_constraints": active_plan.get("global_constraints", {}),
    }


def compact_reranked_results(
    reranked_results: Dict[str, List[Dict[str, Any]]],
    top_k: int = 8,
    content_max_chars: int = 1200
) -> Dict[str, List[Dict[str, Any]]]:
    """Compact reranked_results for Evidence Assessor input.

    只保留必要字段，限制内容长度。
    """
    compact = {}
    for sub_question_id, results in reranked_results.items():
        compact[sub_question_id] = []
        for idx, item in enumerate(results[:top_k]):
            content = item.get("content") or ""
            compact[sub_question_id].append({
                "index": idx,
                "doc_id": item.get("doc_id"),
                "source_tool": item.get("source_tool"),
                "query": item.get("query"),
                "title": item.get("title"),
                "content": content[:content_max_chars],
                "source": item.get("source"),
                "publish_time": item.get("publish_time"),
                "rerank_score": item.get("rerank_score"),
                "rerank_error": item.get("rerank_error"),
            })
    return compact


def summarize_evidence_pool(evidence_pool: List[Dict[str, Any]], max_preview_chars: int = 200) -> List[Dict[str, Any]]:
    """Summarize evidence_pool for input.

    只保留必要信息，避免完整 content。
    """
    return [
        {
            "evidence_id": ev.get("evidence_id"),
            "sub_question_id": ev.get("source_sub_question_id") or ev.get("sub_question_id"),
            "source_tool": ev.get("source_tool"),
            "title": ev.get("title"),
            "content": (ev.get("content") or ev.get("content_preview") or "")[:max_preview_chars],
            "quality": ev.get("quality", "medium"),
            "directness": ev.get("directness", "indirect"),
        }
        for ev in evidence_pool
    ]


def build_initial_planner_input(state: Dict[str, Any]) -> Dict[str, Any]:
    """Build minimal input for Initial Planner.

    按技术文档：Initial Planner 只需要 question + current_date。
    """
    current_date = state.get("current_date") or datetime.now().strftime("%Y年%m月%d日")
    return {
        "question": state["question"],
        "current_date": current_date,
    }


def build_answer_input(state: Dict[str, Any]) -> Dict[str, Any]:
    """Build minimal input for Answer Generator.

    按技术文档：Answer Generator 只需要 question + evidence + missing（可选）。
    """
    result = {
        "question": state["question"],
        "evidence": state.get("evidence_pool", []),
    }

    assessment = state.get("last_assessment", {}) or {}
    limitations = assessment.get("answer_limitations") or assessment.get("limitations") or []
    if assessment.get("stop_reason") in {"max_round_reached", "max_round_forced"}:
        limitations = dedup_list([
            *limitations,
            *(assessment.get("critical_missing_aspects") or assessment.get("missing_aspects") or []),
        ])
    if limitations:
        result["missing"] = limitations

    return result


def build_evidence_assessor_input(
    state: Dict[str, Any],
    reranked_results: Dict[str, List[Dict[str, Any]]],
    max_doc_chars: int = 1200
) -> Dict[str, Any]:
    """Build standardized input for Evidence Assessor.

    修改说明（按第三轮修复说明）：
    - 新增明确的 sub_questions 字段，确保与 reranked_results 的 key 对齐
    - 不再只放在 active_plan.sub_questions 中，而是顶层明确展示
    """
    active_plan = state.get("active_plan", {})
    compact_active_plan = compact_active_plan_for_assessor(active_plan)

    # 从 active_plan 获取真实的 sub_questions，并使用轻量版落盘，保证与 reranked_results key 对齐
    sub_questions = compact_sub_questions_for_trace(active_plan.get("sub_questions", []))

    original_ids = {str(x) for x in state.get("original_sub_question_ids", []) if x}
    original_sub_questions = []
    for plan in state.get("round_plans", []) or []:
        for sq in plan.get("sub_questions", []) or []:
            if str(sq.get("sub_question_id")) in original_ids:
                original_sub_questions.append({
                    "sub_question_id": sq.get("sub_question_id"),
                    "sub_question": sq.get("sub_question"),
                })
        if original_sub_questions:
            break

    history = state.get("search_history_summary", []) or []
    history_before_current = history[:-1] if history else []
    previous_query_pairs = extract_previous_queries(history_before_current)
    current_query_pairs = [
        sq.get("query_pair") or {}
        for sq in active_plan.get("sub_questions", [])
    ]
    query_similarity = query_pairs_similarity_to_history(
        current_query_pairs,
        previous_query_pairs,
    )
    previous_yield = (state.get("last_assessment") or {}).get("search_yield", {}) or {}
    previous_coverage = (state.get("coverage_state") or {}).get("by_sub_question", {}) or {}
    search_progress = {
        "current_round": state.get("round_id", 1),
        "new_evidence_count": previous_yield.get("new_evidence_count", 0),
        "missing_aspects_reduced": previous_yield.get("missing_aspects_reduced", 0),
        "consecutive_no_gain_rounds": state.get("consecutive_no_gain_rounds", 0),
        "previous_core_missing_subq_ids": sorted(get_core_missing_subq_ids(
            previous_coverage,
            state.get("original_sub_question_ids", []),
        )),
        "query_similarity_to_history": query_similarity["query_similarity_to_history"],
        "all_queries_repeated": query_similarity["all_queries_repeated"],
        "measurement_scope": "latest_completed_round_before_current_assessment",
    }

    return {
        "question_context": state.get("question_context", {}),
        "active_plan": compact_active_plan,
        # 明确的 sub_questions 字段（与 reranked_results 的 key 对齐）
        "sub_questions": sub_questions,
        "original_sub_question_ids": state.get("original_sub_question_ids", []),
        "original_sub_questions": original_sub_questions,
        "reranked_results": compact_reranked_results(reranked_results, content_max_chars=max_doc_chars),
        "candidate_quality": {
            sqid: evidence_diversity_stats(docs)
            for sqid, docs in reranked_results.items()
        },
        "evidence_pool_summary": summarize_evidence_pool(state.get("evidence_pool", [])),
        "coverage_state": compact_coverage_state_for_assessor(state.get("coverage_state", {})),
        "search_history_summary": state.get("search_history_summary", []),
        "search_progress": search_progress,
        "round_info": {
            "current_round": state.get("round_id", 1),
            "max_search_rounds": state.get("max_search_rounds", 3),
        },
    }


def update_evidence_pool_from_assessment(
    state: Dict[str, Any],
    assessment: Dict[str, Any],
    reranked_results: Dict[str, List[Dict[str, Any]]],
    max_content_chars: int = 500
) -> List[str]:
    """Update evidence_pool from Evidence Assessor assessment.

    根据 useful_indices 从 reranked_results 回填证据。
    返回新增的 evidence_ids 列表。
    """
    added_evidence_ids = []
    evidence_pool = state.get("evidence_pool", [])

    for selection in assessment.get("evidence_selection", []) or assessment.get("selected_evidence", []):
        sub_question_id = selection.get("sub_question_id")
        useful_indices = selection.get("useful_indices", [])
        qualities = selection.get("evidence_quality", [])
        roles = selection.get("evidence_roles", [])
        reasons = selection.get("reasons", [])

        results = reranked_results.get(sub_question_id, [])

        for pos, idx in enumerate(useful_indices):
            if idx < 0 or idx >= len(results):
                continue

            source_item = results[idx]
            evidence_id = make_evidence_id(
                round_id=state.get("round_id", 1),
                sub_question_id=sub_question_id,
                doc_id=source_item.get("doc_id", f"doc_{idx}"),
                source_tool=source_item.get("source_tool", "unknown"),
            )

            if evidence_exists(evidence_pool, evidence_id):
                continue

            content = source_item.get("content") or ""
            evidence = {
                "evidence_id": evidence_id,
                "round_id": state.get("round_id", 1),
                "sub_question_id": sub_question_id,
                "source_tool": source_item.get("source_tool"),
                "doc_id": source_item.get("doc_id"),
                "title": source_item.get("title"),
                "source": source_item.get("source"),
                "publish_time": source_item.get("publish_time"),
                "content": content[:max_content_chars],
                "rerank_score": source_item.get("rerank_score"),
                "evidence_quality": qualities[pos] if pos < len(qualities) else "medium",
                "evidence_role": roles[pos] if pos < len(roles) else "supporting",
                "selection_reason": reasons[pos] if pos < len(reasons) else "",
            }

            evidence_pool.append(evidence)
            added_evidence_ids.append(evidence_id)

    return added_evidence_ids


def merge_coverage_state(
    state: Dict[str, Any],
    assessment: Dict[str, Any],
    added_evidence_ids: List[str]
) -> None:
    """Merge current-round coverage into cumulative coverage_state.

    设计原则：
    - coverage_state 保留历史用于审计；
    - 历史条目在新一轮评估后标记为 is_active=False；
    - 当前轮条目标记为 is_active=True；
    - Evidence Assessor 的 node_output 只返回当前轮 coverage，避免把历史
      uncovered/partially_covered 与本轮 answer 同时塞进训练样本。
    """
    coverage_update = assessment.get("coverage_update", {}) or {
        "by_sub_question": assessment.get("coverage_by_sub_question", []),
        "covered_aspects": assessment.get("covered_aspects", []),
        "missing_aspects": assessment.get("missing_aspects", []),
        "contradictions": assessment.get("contradictions", []),
    }

    if "coverage_state" not in state or not state.get("coverage_state"):
        state["coverage_state"] = {
            "by_sub_question": {},
            "covered_aspects": [],
            "missing_aspects": [],
            "contradictions": [],
            "active_sub_question_ids": [],
        }

    coverage_state = state["coverage_state"]
    by_subq = coverage_state.get("by_sub_question")
    if not isinstance(by_subq, dict):
        by_subq = {}
        coverage_state["by_sub_question"] = by_subq
    current_round = state.get("round_id")

    # 历史 coverage 仍保留，但不再作为当前轮有效状态。
    for old_data in by_subq.values():
        if isinstance(old_data, dict):
            old_data["is_active"] = False

    active_ids: List[str] = []
    evidence_pool = state.get("evidence_pool", [])

    for item in coverage_update.get("by_sub_question", []) or []:
        if not isinstance(item, dict):
            continue
        sqid = item.get("sub_question_id")
        if not sqid:
            continue

        status = normalize_coverage_status(item.get("status"))
        supporting_ids = dedup_list(
            (item.get("supporting_evidence_ids") or [])
            + find_evidence_ids_for_sub_question(evidence_pool, sqid)
        )
        if status == "uncovered":
            supporting_ids = []

        by_subq[sqid] = {
            "status": status,
            "reason": item.get("reason") or "",
            "supporting_evidence_ids": supporting_ids,
            "round_id": current_round,
            "is_active": True,
        }
        active_ids.append(sqid)

    coverage_state["active_sub_question_ids"] = active_ids
    coverage_state["covered_aspects"] = dedup_list(
        (coverage_state.get("covered_aspects") or [])
        + (coverage_update.get("covered_aspects") or [])
    )
    # missing_aspects 是当前仍未解决的核心缺口，因此按本轮结果替换。
    coverage_state["missing_aspects"] = coverage_update.get("missing_aspects", []) or []
    coverage_state["contradictions"] = coverage_update.get("contradictions", []) or []


def make_query_fingerprint(source_tool: str, query: str) -> str:
    """Generate a cross-tool query fingerprint (source_tool kept for API compatibility)."""
    return query_fingerprint(query)


def compute_result_stats(raw_results: Dict[str, List], reranked_results: Dict[str, List]) -> Dict[str, Any]:
    """Compute search result statistics."""
    total_raw = sum(len(docs) for docs in raw_results.values())
    total_reranked = sum(len(docs) for docs in reranked_results.values())
    api_failed = sum(
        1 for docs in reranked_results.values() for doc in docs
        if doc.get("rerank_error")
    )

    scores = []
    for docs in reranked_results.values():
        for doc in docs:
            score = doc.get("rerank_score")
            if score is not None:
                scores.append(score)

    return {
        "rerank_input_count": total_raw,
        "rerank_selected_count": total_reranked,
        "rerank_filtered_count": max(total_raw - total_reranked, 0),
        "rerank_api_failed_count": api_failed,
        "top_score": max(scores) if scores else None,
    }


def summarize_search_round(
    round_id: int,
    active_plan: Dict[str, Any],
    raw_results: Dict[str, List],
    reranked_results: Dict[str, List]
) -> Dict[str, Any]:
    """Generate search_history_summary entry."""
    executed_queries = []
    planned_queries = []

    for sq in active_plan.get("sub_questions", []):
        sqid = sq.get("sub_question_id")
        pair = sq.get("query_pair") or {}
        planned_queries.append({
            "sub_question_id": sqid,
            "query_pair": {
                "keyword_query": pair.get("keyword_query", ""),
                "semantic_query": pair.get("semantic_query", ""),
            },
        })
        tool_queries = sq.get("tool_queries", {})

        for source_tool, query_value in tool_queries.items():
            if not query_value:
                continue

            if isinstance(query_value, list):
                for q in query_value:
                    executed_queries.append({
                        "sub_question_id": sqid,
                        "source_tool": source_tool,
                        "query": q,
                        "normalized_query": normalize_query(q),
                        **source_metadata(source_tool),
                    })
            else:
                executed_queries.append({
                    "sub_question_id": sqid,
                    "source_tool": source_tool,
                    "query": query_value,
                    "normalized_query": normalize_query(query_value),
                    **source_metadata(source_tool),
                })

    for item in executed_queries:
        item["result_count"] = sum(
            1
            for doc in raw_results.get(item["sub_question_id"], [])
            if doc.get("source_tool") == item["source_tool"]
            and normalize_query(doc.get("query", "")) == item["normalized_query"]
        )

    query_fingerprints = dedup_list([
        make_query_fingerprint(x["source_tool"], x["query"])
        for x in executed_queries
    ])

    result_stats = compute_result_stats(raw_results, reranked_results)

    return {
        "round_id": round_id,
        "planned_queries": planned_queries,
        "executed_queries": executed_queries,
        "query_fingerprints": query_fingerprints,
        "result_stats": result_stats,
        "selected_evidence_ids": [],  # 待 Evidence Assessor 补充
        "new_covered_aspects": [],  # 待 Evidence Assessor 补充
        "remaining_missing_aspects": [],  # 待 Evidence Assessor 补充
    }


def build_query_overlap_hints(state: Dict[str, Any]) -> Dict[str, Any]:
    """Build query overlap hints for Follow-up Planner."""
    search_history_summary = state.get("search_history_summary", [])
    avoid_queries = []

    for summary in search_history_summary:
        avoid_queries.extend(summary.get("query_fingerprints", []))

    return {
        "avoid_queries": avoid_queries[:20],  # 限制数量，避免过长
    }


def compute_query_overlap_for_plan(
    plan: Dict[str, Any],
    search_history_summary: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Compute query overlap metrics for a plan."""
    previous_fingerprints = set()
    for summary in search_history_summary:
        previous_fingerprints.update(summary.get("query_fingerprints", []))

    new_queries = 0
    repeated_queries = 0

    for sq in plan.get("sub_questions", []):
        pair = sq.get("query_pair") or {}
        for q in (pair.get("keyword_query"), pair.get("semantic_query")):
            if not q:
                continue
            fp = query_fingerprint(q)
            if fp in previous_fingerprints:
                repeated_queries += 1
            else:
                new_queries += 1

    return {
        "new_queries": new_queries,
        "repeated_queries": repeated_queries,
        "overlap_ratio": repeated_queries / (new_queries + repeated_queries) if (new_queries + repeated_queries) > 0 else 0,
    }


def build_followup_planner_input(state: Dict[str, Any]) -> Dict[str, Any]:
    """Build schema-v3 Follow-up input with complete historical query pairs."""
    last_assessment = state.get("last_assessment", {})
    coverage_state = state.get("coverage_state", {})
    missing_aspects = last_assessment.get("missing_aspects", []) or coverage_state.get("missing_aspects", [])
    if not missing_aspects:
        logger.warning("Follow-up Planner input has no missing_aspects despite action=search")
    history = state.get("search_history_summary", []) or []

    return {
        "question_context": state.get("question_context", {}),
        "global_constraints": (state.get("active_plan") or {}).get("global_constraints", {}),
        "missing_aspects": missing_aspects,
        "original_sub_question_ids": state.get("original_sub_question_ids", []),
        "previous_queries": extract_previous_queries(history),
        "search_history_summary": history,
        "query_overlap_hints": build_query_overlap_hints(state),
        "round_info": {
            "next_round": state.get("round_id", 1) + 1,
            "max_search_rounds": state.get("max_search_rounds", 3),
        },
    }


def parse_followup_output(raw: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    """Parse Follow-up Planner output into active_plan.

    Output is normalized to the same executable search_plan schema used by the
    initial Planner. No nested current_query_plan is allowed.
    """
    raw = raw if isinstance(raw, dict) else {}
    search_plan = raw.get("search_plan") if isinstance(raw.get("search_plan"), dict) else raw
    search_plan = strip_nested_current_query_plan(search_plan)

    next_round = state.get("round_id", 1) + 1
    search_plan.setdefault("round_id", next_round)
    search_plan.setdefault("plan_type", "followup")
    search_plan.setdefault("action", "search")
    search_plan["global_constraints"] = copy.deepcopy(
        (state.get("active_plan") or {}).get("global_constraints")
        or (state.get("question_context") or {}).get("global_constraints")
        or {}
    )
    normalized = normalize_sub_questions(search_plan.get("sub_questions", []))[:2]
    original_ids = {str(x) for x in state.get("original_sub_question_ids", []) if x}
    last_coverage = (state.get("last_assessment") or {}).get("coverage_by_sub_question", []) or []
    missing_original_ids = [
        str(item.get("sub_question_id"))
        for item in last_coverage
        if str(item.get("sub_question_id")) in original_ids
        and normalize_coverage_status(item.get("status")) == "uncovered"
    ]
    valid_followups = []
    for item in normalized:
        parent_id = str(item.get("parent_sub_question_id") or "")
        if parent_id not in missing_original_ids and len(missing_original_ids) == 1:
            item["parent_sub_question_id"] = missing_original_ids[0]
            parent_id = missing_original_ids[0]
        if parent_id in missing_original_ids:
            valid_followups.append(item)
    normalized = valid_followups
    assigned, next_index = assign_sub_question_ids(
        normalized,
        start_index=state.get("next_sub_question_index", 1),
    )
    search_plan["sub_questions"] = assigned
    search_plan["next_sub_question_index"] = next_index

    return search_plan


def append_node_trace(
    state: Dict[str, Any],
    node_name: str,
    round_id: int,
    node_input: Dict[str, Any],
    node_output: Dict[str, Any],
    state_delta: Dict[str, Any],
    quality_flags: Optional[Dict[str, Any]] = None
) -> None:
    """Append node trace to state.

    统一的节点trace记录函数。
    """
    trace = {
        "schema_version": SCHEMA_VERSION,
        "node_name": node_name,
        "round_id": round_id,
        "node_input": node_input,
        "node_output": node_output,
        "state_delta": state_delta,
        "quality_flags": quality_flags or {},
        "created_at": now_iso(),
    }

    state.setdefault("node_traces", []).append(trace)


def slim_docs_for_assessor(docs: List[Dict[str, Any]], max_doc_chars: int = 800) -> List[Dict[str, Any]]:
    """Slim down documents for Evidence Assessor input.

    Evidence Assessor 需要看到更多内容来判断证据质量，
    默认 max_doc_chars=800 比 selector 的 500 更长。
    """
    slim_docs = []
    for i, d in enumerate(docs):
        content = clean_evidence_content(d.get("content") or d.get("text") or "", max_doc_chars)
        metadata = d.get("metadata") or {}
        publish_time = (
            d.get("publish_time")
            or d.get("pub_time")
            or metadata.get("publish_time")
            or metadata.get("pubTs")
            or ""
        )

        slim_docs.append({
            "idx": i,
            "doc_id": d.get("doc_id", f"doc_{i}"),
            "title": evidence_title(d)[:160],
            "source_tool": d.get("source_tool", ""),
            **source_metadata(d.get("source_tool", "")),
            "source_access": d.get("source_access") or source_access(d),
            "publish_time": str(publish_time)[:30] if publish_time else "",
            "url": d.get("url"),
            "rerank_score": d.get("rerank_score"),
            "rerank_error": d.get("rerank_error"),
            "content": content,
        })

    return slim_docs


def slim_docs_for_selector(docs: List[Dict[str, Any]], max_doc_chars: int = 500) -> List[Dict[str, Any]]:
    slim_docs = []
    for i, d in enumerate(docs):
        content = d.get("content") or d.get("text") or ""
        title = d.get("title") or ""
        metadata = d.get("metadata") or {}
        publish_time = (
            d.get("publish_time")
            or d.get("pub_time")
            or metadata.get("publish_time")
            or metadata.get("pubTs")
            or ""
        )
        slim_docs.append({
            "idx": i,
            "title": title[:100],
            "source_tool": d.get("source_tool", ""),
            "publish_time": str(publish_time)[:30] if publish_time else "",
            "rerank_score": d.get("rerank_score"),
            "content": content[:max_doc_chars],
        })
    return slim_docs


# Initialize configurable model
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key", "base_url"),
)

# Global components (graph 需要复用，不随问题重建)
_global_search_env: Optional[SearchEnv] = None
_global_reranker: Optional[BgeRerankClient] = None
_global_agent_config: Optional[Dict[str, Any]] = None
_global_initialized: bool = False
_global_graph: Optional[Any] = None


def initialize_components(
    search_tools_config_path: str = "configs/finance_search_tools.yaml",
    rerank_config_path: str = "configs/finance_rerank.yaml",
    agent_config_path: str = "configs/finance_agent.yaml",
    force: bool = False
) -> None:
    """Initialize global components (graph 可以复用)."""
    global _global_search_env, _global_reranker, _global_agent_config, _global_initialized

    if _global_initialized and not force:
        return

    _global_agent_config = load_agent_config(agent_config_path)
    search_cfg = _global_agent_config.get("search", {})
    concurrent = search_cfg.get("concurrent", True)
    max_workers = search_cfg.get("max_workers", 20)

    tool_registry = load_search_tools(search_tools_config_path)
    _global_search_env = SearchEnv(
        tool_registry=tool_registry,
        concurrent=concurrent,
        max_workers=max_workers
    )

    rerank_config = load_rerank_config(rerank_config_path)
    _global_reranker = BgeRerankClient(config=rerank_config)
    _global_initialized = True

    logger.info(f"Components initialized: concurrent={concurrent}, max_workers={max_workers}")


def get_search_env(config: RunnableConfig) -> SearchEnv:
    """Get search environment from config or global."""
    search_env = config.get("configurable", {}).get("search_env")
    if search_env is None:
        if _global_search_env is None:
            initialize_components()
        return _global_search_env
    return search_env


def get_reranker(config: RunnableConfig) -> BgeRerankClient:
    """Get reranker from config or global."""
    reranker = config.get("configurable", {}).get("reranker")
    if reranker is None:
        if _global_reranker is None:
            initialize_components()
        return _global_reranker
    return reranker


def get_agent_config(config: RunnableConfig) -> Dict[str, Any]:
    """Get agent config from config or global."""
    agent_cfg = config.get("configurable", {}).get("agent_config")
    if agent_cfg is None:
        if _global_agent_config is None:
            initialize_components()
        return _global_agent_config
    return agent_cfg


def get_model_config(model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Get model configuration with base_url from config or environment."""
    base_url = model_cfg.get("base_url") or os.environ.get("OPENAI_BASE_URL")
    api_key = model_cfg.get("api_key") or os.environ.get("OPENAI_API_KEY")
    return {"base_url": base_url, "api_key": api_key}


async def question_planner_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Plan the question and generate tool queries.

    修改说明（按技术文档重构）：
    - 使用 parse_planner_output() 标准化输出
    - 新增标准字段：question_context、active_plan、round_plans、node_traces
    - 兼容旧字段：normalized_question、sub_questions、current_query_plan 由新字段派生
    """
    ledger = get_timing_ledger()
    ledger.start_stage("planner", state.get("round_id", 1))

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})

    # Input preparation（使用 build_initial_planner_input 适配函数）
    with ledger.timing_block("input_prepare_time"):
        planner_input = build_initial_planner_input(state)
        current_date = planner_input["current_date"]

    # Prompt construction
    with ledger.timing_block("prompt_build_time"):
        prompt = FINANCE_PLANNER_PROMPT.format(
            question=planner_input["question"],
            history_state=json.dumps({}, ensure_ascii=False, indent=2),
            current_date=current_date
        )
        model_base_config = get_model_config(model_cfg)
        planner_model = configurable_model.with_config({
            "model": model_cfg.get("planner_model", "openai:deepseek-v4-pro"),
            "max_tokens": model_cfg.get("planner_model_max_tokens", 2000),
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"]
        })

    # LLM call (真实计时)
    llm_start = time.perf_counter()
    response = await planner_model.ainvoke([HumanMessage(content=prompt)])
    llm_elapsed = time.perf_counter() - llm_start
    ledger.add_time("llm_call_time", llm_elapsed)

    # JSON parse
    with ledger.timing_block("json_parse_time"):
        raw_output = parse_json_with_fallback(response.content)

    # 使用新解析函数标准化输出（按技术文档）
    with ledger.timing_block("parse_output_time"):
        parsed = parse_planner_output(
            raw_output,
            state["question"],
            current_date,
            max_sub_questions=agent_cfg.get("agent", {}).get("max_sub_questions", 6),
        )
        question_context = parsed["question_context"]
        active_plan = parsed["active_plan"]

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Planner completed: llm_time={llm_elapsed:.2f}s")

    ledger.set_api_time(llm_elapsed)
    ledger.set_input_summary({"question_length": len(state["question"])})
    ledger.set_output_summary({
        "normalized_question": question_context.get("normalized_question"),
        "sub_questions_count": len(active_plan.get("sub_questions", []))
    })
    ledger.end_stage()

    # Node trace（新格式，按技术文档）
    node_trace = {
        "schema_version": SCHEMA_VERSION,
        "node_name": "planner",
        "round_id": 0,
        "node_input": planner_input,
        "node_output": {
            "schema_version": SCHEMA_VERSION,
            "question_context": question_context,
            "active_plan": active_plan,
        },
        "state_delta": {
            "question_context": question_context,
            "active_plan": active_plan,
            "sub_questions_count": len(active_plan.get("sub_questions", [])),
        },
        "quality_flags": {
            "parsed_active_plan": True,
            "sub_questions_count": len(active_plan.get("sub_questions", [])),
        },
        "created_at": now_iso(),
    }

    # 设置 max_search_rounds（从配置或默认）
    max_search_rounds = state.get("max_search_rounds") or agent_cfg.get("agent", {}).get("max_search_rounds", 3)

    # 返回结果：只保留标准字段，删除 legacy 兼容字段
    return {
        # 标准字段
        "question_context": question_context,
        "active_plan": active_plan,
        "next_sub_question_index": parsed["next_sub_question_index"],
        "original_sub_question_ids": [
            sq.get("sub_question_id") for sq in active_plan.get("sub_questions", [])
        ],
        "round_plans": [summarize_plan(active_plan)],
        "node_traces": [node_trace],
        "max_search_rounds": max_search_rounds,
        "current_date": current_date,
        # 轮次控制
        "round_id": 1,
        "next_action": "search",
    }


async def search_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Execute searches across all configured tools.

    修改说明（按技术文档重构）：
    - 统一读取 state["active_plan"]（如果存在），否则读取兼容字段
    - 输出 search_history_summary（按技术文档）
    - 调用 append_node_trace() 记录 trace
    - 兼容新旧两种模式
    """
    ledger = get_timing_ledger()
    ledger.start_stage("search", state["round_id"])

    search_env = get_search_env(config)
    agent_cfg = get_agent_config(config)

    # Input preparation - 统一从 active_plan 读取
    with ledger.timing_block("input_prepare_time"):
        active_plan = state.get("active_plan", {})
        sub_questions = active_plan.get("sub_questions", [])
        # 将新 queries 格式转换为 tool_queries 格式（SearchEnv 需要）
        sub_questions = convert_queries_to_tool_queries(
            sub_questions,
            available_tools=list(search_env.tool_registry) if search_env else None,
        )
        sub_question_ids = [sq.get("sub_question_id") for sq in sub_questions]
        if not all(sub_question_ids) or len(sub_question_ids) != len(set(sub_question_ids)):
            raise ValueError(f"sub_question_id must be non-empty and unique: {sub_question_ids}")
        active_plan = {**active_plan, "sub_questions": sub_questions}

        top_k_per_tool = agent_cfg.get("agent", {}).get("search_top_k_per_tool", 5)

    if search_env is None or not sub_questions:
        ledger.end_stage(status="error")
        error_trace = {
            "schema_version": SCHEMA_VERSION,
            "node_name": "search",
            "round_id": state["round_id"],
            "node_input": {"active_plan": active_plan},
            "node_output": {"schema_version": SCHEMA_VERSION, "error": "search_env is None or no sub_questions"},
            "state_delta": {},
            "quality_flags": {},
            "created_at": now_iso(),
        }
        return {"raw_results_by_round": [{}], "node_traces": [error_trace]}

    # Search execution (真实计时)
    search_start = time.perf_counter()
    raw_results = search_env.run(query_plan=active_plan, top_k_per_tool=top_k_per_tool)
    search_elapsed = time.perf_counter() - search_start
    ledger.add_time("tool_api_time", search_elapsed)

    # Result normalization
    with ledger.timing_block("result_normalize_time"):
        raw_results_dump = {
            k: [doc.model_dump() if hasattr(doc, "model_dump") else doc for doc in v]
            for k, v in raw_results.items()
        }
        total_count = sum(len(v) for v in raw_results.values())

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Search completed: {total_count} results, elapsed={search_elapsed:.2f}s")

    ledger.set_api_time(search_elapsed)
    ledger.set_input_summary({"sub_questions_count": len(sub_questions)})
    ledger.set_output_summary({"raw_results_count": total_count})
    ledger.end_stage()

    # Node trace（新格式，按技术文档）
    node_trace = {
        "schema_version": SCHEMA_VERSION,
        "node_name": "search",
        "round_id": state.get("round_id", 1),
        "node_input": {
            "active_plan": compact_active_plan_for_assessor(active_plan),
            "top_k_per_tool": top_k_per_tool,
        },
        "node_output": {
            "schema_version": SCHEMA_VERSION,
            "raw_results_count": total_count,
            "sub_question_ids": list(raw_results.keys()),
        },
        "state_delta": {
            "raw_results_by_round": raw_results_dump,
        },
        "quality_flags": {
            "sub_questions_count": len(sub_questions),
            "total_results": total_count,
            "concurrent": search_env.concurrent,
        },
        "created_at": now_iso(),
    }

    # 返回结果
    result = {
        "raw_results_by_round": [raw_results_dump],
        "node_traces": [node_trace],
    }

    # 生成 search_history_summary（待 rerank_node 和 Evidence Assessor 补充）
    round_summary = summarize_search_round(
        round_id=active_plan.get("round_id", state.get("round_id", 1)),
        active_plan=active_plan,
        raw_results=raw_results_dump,
        reranked_results={},  # 空，待 rerank_node 补充
    )
    accumulated_history = copy.deepcopy(state.get("search_history_summary", []) or [])
    accumulated_history.append(round_summary)
    result["search_history_summary"] = {
        "type": "override",
        "value": accumulated_history,
    }
    round_plans = copy.deepcopy(state.get("round_plans", []) or [])
    current_round_id = round_summary["round_id"]
    updated = False
    for plan in round_plans:
        if plan.get("round_id") == current_round_id:
            plan["query_fingerprints"] = round_summary["query_fingerprints"]
            updated = True
            break
    if not updated:
        plan = summarize_plan(active_plan)
        plan["query_fingerprints"] = round_summary["query_fingerprints"]
        round_plans.append(plan)
    result["round_plans"] = {"type": "override", "value": round_plans}

    return result


async def rerank_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Rerank search results using BGE rerank API (concurrent).

    修改说明（按技术文档重构）：
    - 补充 search_history_summary 的 reranked_results（如果使用新 schema）
    - 调用 append_node_trace() 记录 trace
    """
    ledger = get_timing_ledger()
    ledger.start_stage("rerank", state["round_id"])

    reranker = get_reranker(config)
    agent_cfg = get_agent_config(config)
    configured_top_k = agent_cfg.get("agent", {}).get("rerank_top_k_per_sub_question")
    top_k = configured_top_k or choose_rerank_top_k(
        state.get("question_context", {}), state.get("active_plan", {})
    )
    rerank_candidate_pool = max(
        agent_cfg.get("agent", {}).get("rerank_candidate_pool", top_k * 3),
        top_k,
    )
    max_per_document = agent_cfg.get("evidence", {}).get("max_per_document", 1)
    min_external = agent_cfg.get("evidence", {}).get("min_external_candidates", 1)
    minimum_score = agent_cfg.get("agent", {}).get("rerank_minimum_score")

    # Input preparation
    with ledger.timing_block("input_prepare_time"):
        raw_results_dump = state["raw_results_by_round"][-1] if state.get("raw_results_by_round") else {}
        sub_questions = (state.get("active_plan", {}) or {}).get("sub_questions", [])

    async def rerank_one_subq(subq: dict) -> tuple:
        sub_question_id = subq.get("sub_question_id")
        sub_question = subq.get("sub_question")
        docs = raw_results_dump.get(sub_question_id, [])

        if not docs:
            return (sub_question_id, [], {"doc_count": 0, "api_time": 0})

        rerank_query = f"原始问题：{state['question']}\n当前子问题：{sub_question}"

        try:
            api_start = time.perf_counter()
            ranked_docs = await asyncio.to_thread(
                reranker.rerank_dicts,
                query=rerank_query,
                documents=docs,
                top_k=rerank_candidate_pool
            )
            api_elapsed = time.perf_counter() - api_start
            # Rerank relevance alone must not erase all public/external context.
            # Add the best raw external result to the diversity pool when needed.
            if min_external and not any(source_access(doc) == "external" for doc in ranked_docs):
                external_supplement = next(
                    (doc for doc in docs if source_access(doc) == "external"),
                    None,
                )
                if external_supplement:
                    ranked_docs = list(ranked_docs) + [external_supplement]
            if minimum_score is not None:
                ranked_docs = [
                    doc for doc in ranked_docs
                    if doc.get("rerank_score") is None
                    or doc.get("rerank_score") >= float(minimum_score)
                ]
            diverse_docs = diversify_documents(
                ranked_docs,
                limit=top_k,
                max_per_document=max_per_document,
                min_external=min_external,
            )
            return (sub_question_id, diverse_docs, {
                "doc_count": len(docs),
                "api_time": api_elapsed,
                "diversity": evidence_diversity_stats(diverse_docs),
            })
        except Exception as e:
            logger.warning(f"Rerank failed for {sub_question_id}: {str(e)}")
            return (sub_question_id, [], {"doc_count": len(docs), "api_time": 0, "error": str(e)})

    # Concurrent rerank (真实计时)
    rerank_start = time.perf_counter()
    tasks = [rerank_one_subq(subq) for subq in sub_questions]
    results = await asyncio.gather(*tasks)
    rerank_elapsed = time.perf_counter() - rerank_start
    ledger.add_time("rerank_api_time", rerank_elapsed)

    # Result collection
    with ledger.timing_block("result_collect_time"):
        reranked = {}
        api_timings = []
        total_reranked = 0
        for sub_question_id, ranked_docs, timing_info in results:
            reranked[sub_question_id] = ranked_docs
            api_timings.append(timing_info)
            total_reranked += len(ranked_docs)

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Rerank completed: {len(reranked)} sub_questions, elapsed={rerank_elapsed:.2f}s")

    ledger.set_api_time(sum(t.get("api_time", 0) for t in api_timings))
    ledger.set_input_summary({"sub_questions_count": len(sub_questions)})
    ledger.set_output_summary({"reranked_results_count": total_reranked})
    ledger.end_stage()

    # Node trace（新格式，按技术文档）
    node_trace = {
        "schema_version": SCHEMA_VERSION,
        "node_name": "rerank",
        "round_id": state.get("round_id", 1),
        "node_input": {
            "raw_results_count": sum(len(docs) for docs in raw_results_dump.values()),
            "sub_question_ids": list(raw_results_dump.keys()),
            "top_k": top_k,
        },
        "node_output": {
            "schema_version": SCHEMA_VERSION,
            "reranked_results_count": total_reranked,
            "sub_question_ids": list(reranked.keys()),
        },
        "state_delta": {
            "reranked_results_by_round": reranked,
        },
        "quality_flags": {
            "rerank_api_time": sum(t.get("api_time", 0) for t in api_timings),
            "failed_sub_questions": sum(1 for t in api_timings if t.get("error")),
            "diversity_by_sub_question": {
                sqid: evidence_diversity_stats(docs) for sqid, docs in reranked.items()
            },
        },
        "created_at": now_iso(),
    }

    # 返回结果
    result = {
        "reranked_results_by_round": [reranked],
        "node_traces": [node_trace],
    }

    # 更新 search_history_summary（补充 result_stats）
    if state.get("search_history_summary"):
        search_history_summary = copy.deepcopy(state.get("search_history_summary", []) or [])
        if search_history_summary:
            last_summary = search_history_summary[-1]
            result_stats = compute_result_stats(raw_results_dump, reranked)
            last_summary["result_stats"] = result_stats
            result["search_history_summary"] = {
                "type": "override",
                "value": search_history_summary
            }

    return result


async def evidence_assessor_node(
    state: FinanceAgentState,
    config: RunnableConfig
) -> Command[Literal["answer_node", "followup_query_planner_node"]]:
    """Evidence Assessor node - 合并 Evidence Selector 和 Sufficiency Judge 的职责。

    修改说明（按技术文档重构）：
    - 使用 build_evidence_assessor_input() 构建标准化输入（如果存在 question_context 和 active_plan）
    - 使用 update_evidence_pool_from_assessment() 更新证据池
    - 使用 merge_coverage_state() 更新覆盖状态
    - 新增 last_assessment 字段
    - 调用 append_node_trace() 记录 trace
    - 兼容新旧两种输入模式

    职责：
    1. 从 reranked_results 中选择 useful evidence
    2. 更新 evidence_pool
    3. 判断每个 sub_question 是否被覆盖
    4. 判断整体信息是否足够回答原始问题
    5. 如果不足，只输出 missing_aspects 和 strategy_change
    6. 如果足够，直接路由至 Markdown Answer Generator
    7. 不生成具体 next_round_query_plan（由 Follow-up Planner 负责）
    """
    ledger = get_timing_ledger()
    ledger.start_stage("evidence_assessor", state["round_id"])

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})
    max_search_rounds = state.get("max_search_rounds", agent_cfg.get("agent", {}).get("max_search_rounds", 3))
    max_doc_chars = agent_cfg.get("assessor", {}).get("max_doc_chars", 800)
    force_answer_on_max_round = agent_cfg.get("judge", {}).get("force_answer_on_max_round", True)
    require_external = agent_cfg.get("evidence", {}).get("require_external", True)
    max_evidence_per_subq = agent_cfg.get("evidence", {}).get("max_per_sub_question", 5)

    # Input preparation - 统一从标准字段读取
    with ledger.timing_block("input_prepare_time"):
        reranked = state["reranked_results_by_round"][-1] if state.get("reranked_results_by_round") else {}
        evidence_pool = state.get("evidence_pool", [])

        # 使用标准化输入（按技术文档）
        question_context = state.get("question_context", {})
        active_plan = state.get("active_plan", {})
        sub_questions = active_plan.get("sub_questions", [])
        coverage_state = state.get("coverage_state", {})
        search_history_summary = state.get("search_history_summary", [])
        coverage_state_json = json.dumps(
            compact_coverage_state_for_assessor(coverage_state),
            ensure_ascii=False,
            indent=2,
        )

        # 构建标准化输入（用于训练样本切分和 node_trace）
        standardized_input = build_evidence_assessor_input(state, reranked, max_doc_chars)

        # 对 reranked 输入做 slim 处理
        slim_reranked = {
            subq_id: slim_docs_for_assessor(docs, max_doc_chars=max_doc_chars)
            for subq_id, docs in reranked.items()
        }

        reranked_json = json.dumps(slim_reranked, ensure_ascii=False, indent=2)
        sub_questions_json = json.dumps(sub_questions, ensure_ascii=False, indent=2)
        evidence_pool_json = json.dumps(evidence_pool, ensure_ascii=False, indent=2)
        search_history_json = json.dumps(search_history_summary, ensure_ascii=False, indent=2)

        normalized_question = question_context.get("normalized_question", state["question"])

    # Prompt build（暂时使用原有 prompt 格式，Step 2 修改）
    with ledger.timing_block("prompt_build_time"):
        prompt = EVIDENCE_ASSESSOR_PROMPT.format(
            original_question=state["question"],
            normalized_question=normalized_question,
            sub_questions=sub_questions_json,
            original_sub_question_ids=json.dumps(
                state.get("original_sub_question_ids", []), ensure_ascii=False
            ),
            original_sub_questions=json.dumps(
                standardized_input.get("original_sub_questions", []), ensure_ascii=False
            ),
            reranked_results=reranked_json,
            evidence_pool=evidence_pool_json,
            coverage_state=coverage_state_json,
            search_history=search_history_json,
            search_progress=json.dumps(
                standardized_input.get("search_progress", {}), ensure_ascii=False, indent=2
            ),
            current_round=state.get("round_id", 1),
            max_search_rounds=max_search_rounds
        )
        model_base_config = get_model_config(model_cfg)
        assessor_model = configurable_model.with_config({
            "model": model_cfg.get("assessor_model", model_cfg.get("judge_model", "openai:deepseek-v4-pro")),
            "max_tokens": model_cfg.get("assessor_model_max_tokens", model_cfg.get("judge_model_max_tokens", 3000)),
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"]
        })

    # LLM call
    llm_start = time.perf_counter()
    response = await assessor_model.ainvoke([HumanMessage(content=prompt)])
    llm_elapsed = time.perf_counter() - llm_start
    ledger.add_time("llm_call_time", llm_elapsed)

    # Parse - 使用节点级 fallback
    with ledger.timing_block("parse_time"):
        assessment = parse_json_with_fallback(
            response.content,
            fallback=fallback_evidence_assessment(
                original_question=state["question"],
                current_round=state.get("round_id", 1),
                max_search_rounds=max_search_rounds,
                raw_text=response.content,
                original_sub_question_ids=state.get("original_sub_question_ids", []),
            )
        )
        # 将新 Prompt 输出格式映射到内部处理格式
        assessment = normalize_assessor_output(assessment)

    # Evidence ID generation and pool update - 支持新旧两种方式
    with ledger.timing_block("evidence_gen_time"):
        selected_evidence = assessment.get("selected_evidence", []) or assessment.get("evidence_selection", [])
        new_evidence = []
        selected_keys_by_subq = {}  # 记录每个 sub_question 选择了哪些 dedup_key
        evidence_quality_by_subq = {}  # 记录每个 sub_question 的 evidence_quality
        evidence_roles_by_subq = {}  # 记录每个 sub_question 的 evidence_roles
        evidence_directness_by_subq = {}
        reasons_by_subq = {}  # 记录每个 sub_question 的 reasons

        # 处理 selected_evidence（支持 evidence_selection 和 selected_evidence 两种字段名）
        for selection in selected_evidence:
            sub_question_id = selection.get("sub_question_id")
            useful_indices = selection.get("useful_indices", [])
            qualities = selection.get("evidence_quality", [])
            roles = selection.get("evidence_roles", [])
            reasons = selection.get("reasons", [])
            directness_values = selection.get("directness", [])
            docs = reranked.get(sub_question_id, [])
            useful_indices = enforce_selected_evidence_policy(
                useful_indices,
                docs,
                max_evidence=max_evidence_per_subq,
                require_external=require_external,
            )
            selection["useful_indices"] = useful_indices

            # 记录 quality、roles、reasons
            evidence_quality_by_subq[sub_question_id] = qualities
            evidence_roles_by_subq[sub_question_id] = roles
            reasons_by_subq[sub_question_id] = reasons
            evidence_directness_by_subq[sub_question_id] = directness_values

            for idx, doc_idx in enumerate(useful_indices):
                # 安全检查
                if not isinstance(doc_idx, int):
                    continue
                if doc_idx < 0 or doc_idx >= len(docs):
                    continue

                doc = docs[doc_idx]
                evidence_id = make_evidence_id(
                    round_id=state.get("round_id", 1),
                    sub_question_id=sub_question_id,
                    doc_id=doc.get("doc_id", f"doc_{doc_idx}"),
                    source_tool=doc.get("source_tool", "unknown"),
                )
                reason = reasons[idx] if idx < len(reasons) else "Selected by Evidence Assessor"
                quality = qualities[idx] if idx < len(qualities) else "medium"
                role = roles[idx] if idx < len(roles) else "supporting"
                directness = directness_values[idx] if idx < len(directness_values) else "indirect"

                metadata = doc.get("metadata") or {}
                evidence = {
                    "evidence_id": evidence_id,
                    "round_id": state.get("round_id", 1),
                    "sub_question_id": sub_question_id,
                    "source_sub_question_id": sub_question_id,
                    "supporting_sub_question_ids": [sub_question_id],
                    "document_index": doc_idx,
                    "source_doc_id": doc.get("doc_id", f"doc_{doc_idx}"),
                    "source_tool": doc.get("source_tool", "unknown"),
                    "rerank_score": doc.get("rerank_score"),
                    "title": evidence_title(doc),
                    "source": doc.get("source") or metadata.get("sourceName") or metadata.get("orgName"),
                    "content": clean_evidence_content(doc.get("content", ""), max_chars=1200),
                    "reason_to_keep": reason,
                    "quality": quality if quality in {"high", "medium", "low"} else "medium",
                    "role": role if role in {"primary", "supporting", "background", "contradictory"} else "supporting",
                    "directness": directness if directness in {"direct", "indirect", "inferred"} else "indirect",
                    "publish_time": doc.get("publish_time") or metadata.get("publish_time") or metadata.get("pubTs"),
                    "url": doc.get("url"),
                    "url_status": "available" if doc.get("url") else "not_available",
                    "publish_date": doc.get("publish_time") or metadata.get("publish_time") or metadata.get("pubTs"),
                    **source_metadata(doc.get("source_tool", "unknown")),
                    "metadata": {
                        key: metadata.get(key)
                        for key in ("page", "author", "institution", "orgName", "fileId", "documentId")
                        if metadata.get(key) not in (None, "", [], {})
                    },
                    "canonical_doc_key": canonical_document_key(doc),
                    "source_access": doc.get("source_access"),
                }

                # 记录 dedup_key 用于去重后回填
                key = evidence_dedup_key(evidence)
                selected_keys_by_subq.setdefault(sub_question_id, []).append(key)
                new_evidence.append(evidence)

        # Merge and deduplicate evidence pool
        merged_evidence = list(evidence_pool) + new_evidence
        seen_keys = set()
        deduped_evidence = []
        evidence_by_key = {}
        for ev in merged_evidence:
            key = evidence_dedup_key(ev)
            if key not in seen_keys:
                seen_keys.add(key)
                deduped_evidence.append(ev)
                evidence_by_key[key] = ev
            else:
                retained = evidence_by_key[key]
                supporting = retained.get("supporting_sub_question_ids") or [
                    retained.get("sub_question_id")
                ]
                supporting.extend(ev.get("supporting_sub_question_ids") or [ev.get("sub_question_id")])
                retained["supporting_sub_question_ids"] = dedup_list([x for x in supporting if x])

        for ev in deduped_evidence:
            ev["title"] = evidence_title(ev)
            ev.update(source_metadata(ev.get("source_tool", "unknown")))
            ev["url_status"] = "available" if ev.get("url") else "not_available"
            ev["content"] = clean_evidence_content(
                ev.get("content") or ev.get("content_preview"), max_chars=1200
            )
            ev.pop("content_preview", None)
            if isinstance(ev.get("metadata"), dict):
                for noisy_key in ("paragraph", "content", "text", "highlightBody", "highlightBodys"):
                    ev["metadata"].pop(noisy_key, None)

        # 建立 retained_key_to_evidence_id 映射（去重后）
        retained_key_to_evidence_id = {
            evidence_dedup_key(ev): ev.get("evidence_id")
            for ev in deduped_evidence
            if ev.get("evidence_id")
        }

        # 规范化当前轮 coverage，并回填 supporting_evidence_ids。
        raw_coverage = (
            assessment.get("coverage_by_sub_question")
            or (assessment.get("coverage_update") or {}).get("by_sub_question")
            or []
        )

        for cov in raw_coverage:
            if not isinstance(cov, dict):
                continue
            subq_id = cov.get("sub_question_id")
            cov["status"] = normalize_coverage_status(cov.get("status"))
            selected_keys = selected_keys_by_subq.get(subq_id, [])
            selected_ids = [
                retained_key_to_evidence_id.get(key)
                for key in selected_keys
                if retained_key_to_evidence_id.get(key)
            ]
            cov["supporting_evidence_ids"] = dedup_list(
                selected_ids
                + find_evidence_ids_for_sub_question(deduped_evidence, subq_id)
            )
            if cov["status"] == "uncovered":
                cov["supporting_evidence_ids"] = []

        current_round = state.get("round_id", 1)
        coverage_by_sub_question = normalize_coverage_entries(
            raw_coverage,
            deduped_evidence,
            current_round,
        )

        previous_evidence_keys = {evidence_dedup_key(ev) for ev in evidence_pool}
        actual_new_evidence = [
            ev for ev in deduped_evidence
            if evidence_dedup_key(ev) not in previous_evidence_keys
        ]
        added_evidence_ids = dedup_list([
            ev.get("evidence_id") for ev in actual_new_evidence if ev.get("evidence_id")
        ])

        # 累计 coverage_state 仅用于状态追踪；本轮 node_output 只保留当前 active_plan 的 coverage。
        state_copy = {
            "coverage_state": copy.deepcopy(state.get("coverage_state", {})),
            "evidence_pool": deduped_evidence,
            "round_id": current_round,
        }
        coverage_update = assessment.get("coverage_update") or {}
        assessment_for_merge = dict(assessment)
        assessment_for_merge["coverage_update"] = {
            "by_sub_question": coverage_by_sub_question,
            "covered_aspects": (
                assessment.get("covered_aspects")
                or coverage_update.get("covered_aspects")
                or []
            ),
            "missing_aspects": (
                assessment.get("missing_aspects")
                or coverage_update.get("missing_aspects")
                or []
            ),
            "contradictions": (
                assessment.get("contradictions")
                or coverage_update.get("contradictions")
                or []
            ),
        }
        merge_coverage_state(state_copy, assessment_for_merge, added_evidence_ids)
        coverage_state = state_copy["coverage_state"]

        # 统一选中证据结构，并把 evidence_id 与索引选择对齐。
        normalized_selected_evidence = []
        for sel in selected_evidence:
            sqid = sel.get("sub_question_id")
            normalized_selected_evidence.append({
                "sub_question_id": sqid,
                "useful_indices": sel.get("useful_indices", []),
                "evidence_quality": evidence_quality_by_subq.get(sqid, []),
                "evidence_roles": evidence_roles_by_subq.get(sqid, []),
                "directness": evidence_directness_by_subq.get(sqid, []),
                "reasons": reasons_by_subq.get(sqid, []),
                "supporting_evidence_ids": dedup_list([
                    retained_key_to_evidence_id.get(key)
                    for key in selected_keys_by_subq.get(sqid, [])
                    if retained_key_to_evidence_id.get(key)
                ]),
            })

        # 先统一 decision 语义，再构造 trajectory，避免 trace 中 action/stop_reason 不一致。
        decision_part = finalize_evidence_assessment(
            assessment=assessment,
            current_coverage=coverage_by_sub_question,
            sub_questions=sub_questions,
            current_round=current_round,
            max_search_rounds=max_search_rounds,
            force_answer_on_max_round=force_answer_on_max_round,
            original_sub_question_ids=state.get("original_sub_question_ids", []),
        )

        final_assessment = {
            "schema_version": SCHEMA_VERSION,
            **decision_part,
            "selected_evidence": normalized_selected_evidence,
            "coverage_by_sub_question": coverage_by_sub_question,
            # Canonical persisted contract.  The expanded fields above remain
            # runtime conveniences; these three are the recommended SFT target.
            "selected": [
                {
                    "sub_question_id": sel.get("sub_question_id"),
                    "indices": sel.get("useful_indices", []),
                }
                for sel in normalized_selected_evidence
            ],
            "coverage": [
                {
                    "sub_question_id": cov.get("sub_question_id"),
                    "status": {
                        "partially_covered": "partial",
                        "uncovered": "missing",
                    }.get(cov.get("status"), cov.get("status")),
                }
                for cov in coverage_by_sub_question
            ],
            "missing": decision_part.get("missing_aspects", []),
        }
        if assessment.get("followup"):
            final_assessment["followup"] = assessment["followup"]
        if assessment.get("search_feasibility"):
            final_assessment["search_feasibility"] = assessment["search_feasibility"]

        history_before_current = (search_history_summary or [])[:-1]
        previous_query_records = extract_previous_queries(history_before_current)
        current_query_pairs = [
            sq.get("query_pair") or {} for sq in active_plan.get("sub_questions", [])
        ]
        similarity_metrics = query_pairs_similarity_to_history(
            current_query_pairs,
            previous_query_records,
        )
        original_ids = state.get("original_sub_question_ids", [])
        previous_coverage = (state.get("coverage_state") or {}).get("by_sub_question", {}) or {}
        previous_missing_ids = get_core_missing_subq_ids(previous_coverage, original_ids)
        current_missing_ids = get_core_missing_subq_ids(coverage_by_sub_question, original_ids)
        missing_reduced = len(previous_missing_ids - current_missing_ids)
        verified_new_evidence_count = count_new_evidence(evidence_pool, deduped_evidence)
        no_gain = verified_new_evidence_count == 0 and missing_reduced == 0
        consecutive_no_gain_rounds = (
            state.get("consecutive_no_gain_rounds", 0) + 1 if no_gain else 0
        )
        search_yield = {
            "new_evidence_count": verified_new_evidence_count,
            "new_high_quality_evidence_count": sum(
                1 for ev in actual_new_evidence if ev.get("quality") == "high"
            ),
            "missing_aspects_reduced": missing_reduced,
            "previous_core_missing_subq_ids": sorted(previous_missing_ids),
            "current_core_missing_subq_ids": sorted(current_missing_ids),
            "consecutive_no_gain_rounds": consecutive_no_gain_rounds,
            "query_similarity_to_history": similarity_metrics["query_similarity_to_history"],
            "all_queries_repeated": similarity_metrics["all_queries_repeated"],
            "query_similarity_details": similarity_metrics["per_query_pair"],
        }
        final_assessment = normalize_search_value_decision(final_assessment, search_yield)
        final_assessment["search_yield"] = search_yield


    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(
            f"Evidence Assessor: round={state.get('round_id')}/{max_search_rounds}, "
            f"action={final_assessment.get('action')}, selected={len(added_evidence_ids)}, "
            f"deduped_pool={len(deduped_evidence)}"
        )

    ledger.set_api_time(llm_elapsed)
    ledger.set_input_summary({
        "sub_questions_count": len(sub_questions),
        "reranked_docs_count": sum(len(docs) for docs in reranked.values()),
        "max_doc_chars": max_doc_chars,
    })
    ledger.set_output_summary({
        "decision": final_assessment.get("action"),
        "selected_evidence_count": len(added_evidence_ids),
        "deduped_pool_count": len(deduped_evidence),
        "covered_aspects_count": len(final_assessment.get("covered_aspects", [])),
        "missing_aspects_count": len(final_assessment.get("missing_aspects", []))
    })
    ledger.end_stage()

    # Node trace（新格式，按技术文档）
    node_trace = {
        "schema_version": SCHEMA_VERSION,
        "node_name": "evidence_assessor",
        "round_id": state.get("round_id", 1),
        "node_input": standardized_input,
        "node_output": final_assessment,
        "state_delta": {
            "added_evidence_ids": added_evidence_ids,
            "evidence_pool_count": len(deduped_evidence),
            "updated_coverage_sub_questions": [cov.get("sub_question_id") for cov in coverage_by_sub_question],
            "next_action": final_assessment.get("action"),
        },
        "quality_flags": {
            "selected_evidence_count": len(added_evidence_ids),
            "has_incremental_evidence": len(added_evidence_ids) > 0,
            "max_round_reached_answer": final_assessment.get("stop_reason") in {"max_round_reached", "max_round_forced"},
            "evidence_sufficient_answer": final_assessment.get("stop_reason") == "evidence_sufficient",
            "search_exhausted_answer": final_assessment.get("stop_reason") == "search_exhausted",
            "evidence_diversity": evidence_diversity_stats(deduped_evidence),
            "assessor_requested_followup": final_assessment.get("action") == "search",
            "search_yield": search_yield,
        },
        "created_at": now_iso(),
    }

    # 构建 update 字典 - evidence_pool 使用 override 格式
    update = {
        "selected_evidence": final_assessment.get("selected_evidence", []),
        "evidence_pool": {
            "type": "override",
            "value": deduped_evidence
        },
        "last_assessment": final_assessment,
        "coverage_state": coverage_state,
        "consecutive_no_gain_rounds": consecutive_no_gain_rounds,
        "node_traces": [node_trace],
    }

    # 更新 search_history_summary（补充 Evidence Assessor 输出）
    search_history_summary = copy.deepcopy(state.get("search_history_summary", []) or [])
    if search_history_summary:
        last_summary = search_history_summary[-1]
        last_summary["selected_evidence_ids"] = added_evidence_ids
        last_summary["remaining_missing_aspects"] = final_assessment.get("missing_aspects", [])
        last_summary["search_yield"] = final_assessment.get("search_yield", {})
        update["search_history_summary"] = {
            "type": "override",
            "value": search_history_summary
        }

    # 路由只依赖已经规范化后的 action。
    if final_assessment.get("action") == "answer":
        update["next_action"] = "answer"
        if final_assessment.get("stop_reason") in {"max_round_reached", "max_round_forced"}:
            logger.info(
                "Evidence Assessor: MAX_ROUND_REACHED at round %s, missing_aspects=%s",
                current_round,
                final_assessment.get("missing_aspects", []),
            )
        return Command(goto="answer_node", update=update)

    update["next_action"] = "search"
    return Command(goto="followup_query_planner_node", update=update)


# Legacy nodes - STRONGLY DEPRECATED, raise RuntimeError when called
async def evidence_selector_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """[DEPRECATED] This node is deprecated. Use evidence_assessor_node instead.

    此节点已强废弃，调用时会立即抛出 RuntimeError。
    请使用 evidence_assessor_node 代替。
    """
    raise RuntimeError(
        "evidence_selector_node is deprecated and cannot be executed. "
        "Use evidence_assessor_node instead."
    )


# Legacy node stub - evidence_selector_node implementation removed
# The following code block was the original implementation and has been removed
# to prevent any accidental execution of deprecated logic.


async def sufficiency_judge_node(
    state: FinanceAgentState,
    config: RunnableConfig
) -> Command[Literal["answer_node", "followup_query_planner_node"]]:
    """[DEPRECATED] This node is deprecated. Use evidence_assessor_node instead.

    此节点已强废弃，调用时会立即抛出 RuntimeError。
    请使用 evidence_assessor_node 代替。
    """
    raise RuntimeError(
        "sufficiency_judge_node is deprecated and cannot be executed. "
        "Use evidence_assessor_node instead."
    )


# Legacy node stub - sufficiency_judge_node implementation removed
# The following code block was the original implementation and has been removed
# to prevent any accidental execution of deprecated logic involving next_round_query_plan.


async def followup_query_planner_node(
    state: FinanceAgentState,
    config: RunnableConfig,
) -> Command[Literal["search_node", "answer_node"]]:
    """Plan follow-up queries for the next search round.

    修改说明（按技术文档重构）：
    - 使用 build_followup_planner_input() 构建标准化输入（如果存在新字段）
    - 使用 parse_followup_output() 解析输出为 active_plan
    - 输出只生成 search_plan，不再重复输出 normalized_question 等
    - 调用 append_node_trace() 记录 trace
    - 兼容新旧两种输入模式

    计时说明：
    - 使用真实计时，不人为添加耗时
    """
    ledger = get_timing_ledger()
    next_round = state.get("round_id", 1) + 1
    ledger.start_stage("followup_query_planner", next_round)

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})

    # Input preparation - 统一从标准字段读取
    with ledger.timing_block("input_prepare_time"):
        original_question = state["question"]

        standardized_input = build_followup_planner_input(state)

        question_context = state.get("question_context", {})
        last_assessment = state.get("last_assessment", {})

        missing_aspects = standardized_input.get("missing_aspects", [])
        previous_query_records = standardized_input.get("previous_queries", [])
        previous_queries = []
        for item in previous_query_records:
            previous_queries.extend([item.get("keyword_query", ""), item.get("semantic_query", "")])
        previous_queries = [q for q in previous_queries if q]
        search_history_summary = state.get("search_history_summary", [])

        missing_aspects_json = json.dumps(missing_aspects, ensure_ascii=False, indent=2)
        search_history_json = json.dumps(search_history_summary, ensure_ascii=False, indent=2)
        previous_queries_json = json.dumps(previous_query_records, ensure_ascii=False, indent=2)
        global_constraints_json = json.dumps(standardized_input.get("global_constraints", {}), ensure_ascii=False, indent=2)

    # Prompt build（暂时使用原有 prompt 格式，Step 2 修改）
    with ledger.timing_block("prompt_build_time"):
        prompt = FOLLOWUP_PLANNER_PROMPT.format(
            original_question=original_question,
            missing_aspects=missing_aspects_json,
            original_sub_question_ids=json.dumps(
                standardized_input.get("original_sub_question_ids", []), ensure_ascii=False
            ),
            global_constraints=global_constraints_json,
            search_history=search_history_json,
            previous_queries=previous_queries_json
        )
        model_base_config = get_model_config(model_cfg)
        planner_model = configurable_model.with_config({
            "model": model_cfg.get("followup_planner_model", model_cfg.get("planner_model", "openai:deepseek-v4-pro")),
            "max_tokens": model_cfg.get("followup_planner_model_max_tokens", model_cfg.get("planner_model_max_tokens", 2000)),
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"]
        })

    # LLM call
    llm_start = time.perf_counter()
    response = await planner_model.ainvoke([HumanMessage(content=prompt)])
    llm_elapsed = time.perf_counter() - llm_start
    ledger.add_time("llm_call_time", llm_elapsed)

    # Parse - 使用节点级 fallback
    with ledger.timing_block("parse_time"):
        raw_output = parse_json_with_fallback(
            response.content,
            fallback=fallback_followup_plan(state, next_round)
        )

        # 使用解析函数标准化输出
        active_plan = parse_followup_output(raw_output, state)

    # Cross-round fuzzy novelty validation. Tool broadcasting remains unchanged.
    with ledger.timing_block("dedup_check_time"):
        generated_sub_questions = list(active_plan.get("sub_questions", []))
        deduped_sub_questions = []
        for sq in generated_sub_questions:
            pair = sq.get("query_pair") or {}
            novelty = query_pairs_similarity_to_history([pair], previous_query_records)
            if not novelty["all_queries_repeated"]:
                deduped_sub_questions.append(sq)

        no_novel_queries = not deduped_sub_questions
        active_plan["sub_questions"] = deduped_sub_questions
        if no_novel_queries:
            logger.warning(
                "Followup planner: no query differs sufficiently from search history at round %s",
                next_round
            )
        similarity_metrics = query_pairs_similarity_to_history(
            [sq.get("query_pair") or {} for sq in generated_sub_questions],
            previous_query_records,
        )
        overlap_ratio = similarity_metrics["query_similarity_to_history"]

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(
            f"Followup query planner: round {next_round}, "
            f"sub_questions={len(deduped_sub_questions)}, llm_time={llm_elapsed:.2f}s"
        )

    ledger.set_api_time(llm_elapsed)
    ledger.set_input_summary({
        "missing_aspects_count": len(missing_aspects),
        "previous_queries_count": len(previous_queries),
    })
    ledger.set_output_summary({
        "round_increment": next_round,
        "sub_questions_count": len(deduped_sub_questions),
        "llm_time": llm_elapsed
    })
    ledger.end_stage()

    # Node trace（新格式，按技术文档）
    node_trace = {
        "schema_version": SCHEMA_VERSION,
        "node_name": "followup_planner",
        "round_id": next_round,
        "node_input": standardized_input,
        "node_output": {
            "schema_version": SCHEMA_VERSION,
            "search_plan": active_plan,
            "sub_questions": active_plan.get("sub_questions", []),
        },
        "state_delta": {
            "active_plan": active_plan,
            "sub_questions_count": len(active_plan.get("sub_questions", [])),
        },
        "quality_flags": {
            "query_overlap_metrics": compute_query_overlap_for_plan(
                active_plan,
                state.get("search_history_summary", [])
            ),
            "query_similarity_to_history": overlap_ratio,
            "all_queries_repeated": similarity_metrics["all_queries_repeated"],
            "query_similarity_details": similarity_metrics["per_query_pair"],
        },
        "created_at": now_iso(),
    }

    # 返回结果：只保留标准字段
    result = {
        "round_id": next_round,
        "active_plan": active_plan,
        "round_plans": {
            "type": "override",
            "value": (state.get("round_plans", []) or []) + [summarize_plan(active_plan)],
        },
        "next_sub_question_index": active_plan.pop(
            "next_sub_question_index", state.get("next_sub_question_index", 1)
        ),
        "node_traces": [node_trace],
        "next_action": "search" if not no_novel_queries else "answer",
    }

    if no_novel_queries:
        exhausted_assessment = copy.deepcopy(state.get("last_assessment", {}) or {})
        missing = list(
            exhausted_assessment.get("critical_missing_aspects")
            or exhausted_assessment.get("missing_aspects")
            or []
        )
        exhausted_assessment.update({
            "action": "answer",
            "stop_reason": "search_exhausted",
            "decision_reason": "Follow-up Planner未生成区别于历史搜索的有效Query。",
            "critical_missing_aspects": missing,
            "missing_aspects": missing,
            "missing": missing,
            "next_search_strategy": "",
        })
        limitations = list(
            exhausted_assessment.get("answer_limitations")
            or exhausted_assessment.get("limitations")
            or []
        )
        for item in missing:
            if item not in limitations:
                limitations.append(item)
        exhausted_assessment["answer_limitations"] = limitations
        exhausted_assessment["limitations"] = limitations
        result["last_assessment"] = exhausted_assessment
        return Command(goto="answer_node", update=result)

    return Command(goto="search_node", update=result)


def normalize_query(query: str) -> str:
    """Normalize query for deduplication check.

    简单的 query 标准化，用于去重判断。
    """
    if not query:
        return ""
    # 移除多余空格，转小写，移除常见标点
    normalized = query.lower().strip()
    normalized = re.sub(r'[^\w\s]', '', normalized)
    normalized = re.sub(r'\s+', ' ', normalized)
    return normalized[:100]  # 截断，避免过长



def build_standardized_trajectory(state: Dict[str, Any], final_answer: Optional[Dict[str, Any]] = None, question_id: Optional[str] = None) -> Dict[str, Any]:
    """Build the non-redundant schema-v3 training trajectory."""
    question_context = state.get("question_context", {}) or {}
    final_answer = final_answer or state.get("final_answer") or {}
    last_assessment = state.get("last_assessment", {}) or {}
    return {
        "question_id": question_id or state.get("question_id") or uuid.uuid4().hex[:8],
        "question_context": {
            "question": state.get("question"),
            "question_type": question_context.get("question_type"),
            "entities": question_context.get("entities", []),
            "time_scope": question_context.get("time_scope", ""),
            "global_constraints": question_context.get("global_constraints", {}),
            "output_requirements": question_context.get("output_requirements", {}),
            "hypotheses_to_verify": question_context.get("hypotheses_to_verify", []),
        },
        "round_plans": state.get("round_plans", []) or [],
        "search_history": state.get("search_history_summary", []) or [],
        "evidence_pool": state.get("evidence_pool", []) or [],
        "assessment": {
            "action": last_assessment.get("action"),
            "covered_aspects": last_assessment.get("covered_aspects", []),
            "missing_aspects": last_assessment.get("missing_aspects", []),
            "contradictions": last_assessment.get("contradictions", []),
            "stop_reason": last_assessment.get("stop_reason"),
            "freshness_status": last_assessment.get("freshness_status", "unknown"),
            "freshness_reason": last_assessment.get("freshness_reason", ""),
            "search_yield": last_assessment.get("search_yield", {}),
        },
        "final_answer": final_answer,
        "total_rounds": state.get("round_id"),
        "execution_status": state.get("execution_status", "success"),
        "answer_status": state.get("answer_status", "partial"),
        "schema_status": state.get("schema_status", "valid"),
        "citation_status": state.get("citation_status", "valid"),
        "schema_version": SCHEMA_VERSION,
    }


async def answer_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Generate the final answer from evidence pool.

    修改说明（按技术文档重构）：
    - 调用 append_node_trace() 记录 trace
    - 如果使用新 schema，保存完整的 trajectory 结构（包含 question_context、round_plans 等）
    """
    ledger = get_timing_ledger()
    ledger.start_stage("answer", state.get("round_id"))

    agent_cfg = get_agent_config(config)
    save_trajectory = agent_cfg.get("agent", {}).get("save_trajectory", True)
    model_cfg = agent_cfg.get("model", {})

    # Input preparation（使用 build_answer_input 适配函数）
    with ledger.timing_block("input_prepare_time"):
        answer_input = build_answer_input(state)
        missing = answer_input.get("missing", [])
        numbered_evidence, evidence_number_map = build_numbered_evidence(answer_input.get("evidence", []))
        answer_input = {
            "question": answer_input["question"],
            "question_type": (state.get("question_context") or {}).get("question_type", "fact_lookup"),
            "numbered_evidence": numbered_evidence,
            "remaining_missing_aspects": missing,
            "output_requirements": (state.get("question_context") or {}).get("output_requirements", {}),
        }

    with ledger.timing_block("prompt_build_time"):
        prompt = ANSWER_OUTLINE_PROMPT.format(
            question=answer_input["question"],
            question_type=answer_input["question_type"],
            evidence_pool=json.dumps(numbered_evidence, ensure_ascii=False, indent=2),
            missing_section=(
                f"<known_missing>{json.dumps(missing, ensure_ascii=False)}</known_missing>"
                if missing else ""
            ),
        )
        model_base_config = get_model_config(model_cfg)
        answer_model = configurable_model.with_config({
            "model": model_cfg.get("answer_model", "openai:deepseek-v4-pro"),
            "max_tokens": model_cfg.get("answer_model_max_tokens", 2000),
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"],
        })

    llm_start = time.perf_counter()
    response = await answer_model.ainvoke([HumanMessage(content=prompt)])
    llm_elapsed = time.perf_counter() - llm_start
    ledger.add_time("llm_call_time", llm_elapsed)

    with ledger.timing_block("json_parse_time"):
        answer_text, parse_mode, parse_status = parse_answer_text(response.content)
        used_numbers, used_evidence_ids = extract_used_evidence(answer_text, evidence_number_map)
        evidence_by_id = {
            ev.get("evidence_id"): ev
            for ev in state.get("evidence_pool", [])
            if ev.get("evidence_id")
        }
        citations = []
        for number in used_numbers:
            evidence_id = evidence_number_map.get(number)
            ev = evidence_by_id.get(evidence_id, {})
            citations.append({
                "number": number,
                "evidence_id": evidence_id,
                "title": evidence_title(ev),
                "url": ev.get("url"),
            })
        stop_reason = (state.get("last_assessment") or {}).get("stop_reason") or "evidence_sufficient"
        answer_status = derive_answer_status(stop_reason, missing, answer_text)
        citation_status = (
            "valid"
            if (not state.get("evidence_pool") or (used_evidence_ids and len(citations) == len(used_evidence_ids)))
            else "invalid"
        )
        final_answer = {
            "schema_version": SCHEMA_VERSION,
            "answer": answer_text,
            "citations": citations,
            "used_evidence_ids": used_evidence_ids,
            "limitations": dedup_list([str(x) for x in missing]),
            "parse_mode": parse_mode,
            "parse_status": parse_status,
        }

    # Trajectory save (真实计时)
    with ledger.timing_block("trajectory_save_time"):
        if save_trajectory:
            trajectory_dir = Path(agent_cfg.get("agent", {}).get("trajectory_dir", "outputs/finance_trajectories"))
            trajectory_dir.mkdir(parents=True, exist_ok=True)
            trajectory_file = trajectory_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.json"

            # 构建标准化 trajectory。旧 rounds 只作为 legacy_rounds 保留，主结构从 node_traces/state 派生。
            trajectory_data = build_standardized_trajectory(
                state={
                    **state,
                    "execution_status": "success",
                    "answer_status": answer_status,
                    "schema_status": "valid",
                    "citation_status": citation_status,
                },
                final_answer=final_answer,
            )

            trajectory_file.write_text(json.dumps(trajectory_data, ensure_ascii=False, indent=2))

    # Logging (真实计时)
    with ledger.timing_block("logging_time"):
        logger.info("Answer generated: used_evidence=%d", len(used_evidence_ids))

    ledger.set_api_time(llm_elapsed)
    ledger.set_output_summary({
        "evidence_pool_size": len(state.get("evidence_pool", [])),
        "answer_length": len(final_answer.get("answer", "")),
    })
    ledger.end_stage()

    # Node trace（新格式，按技术文档）
    node_trace = {
        "schema_version": SCHEMA_VERSION,
        "node_name": "answer",
        "round_id": state.get("round_id", 1),
        "node_input": answer_input,
        "node_output": {
            "schema_version": SCHEMA_VERSION,
            "final_answer": final_answer,
        },
        "state_delta": {
            "final_answer": final_answer,
        },
        "quality_flags": {
            "evidence_pool_count": len(state.get("evidence_pool", [])),
            "used_evidence_count": len(used_evidence_ids),
            "citation_status": citation_status,
        },
        "created_at": now_iso(),
    }

    # 重新保存包含 answer node_trace 的标准化 trajectory
    standardized_trajectory = build_standardized_trajectory(
        state={
            **state,
            "execution_status": "success",
            "answer_status": answer_status,
            "schema_status": "valid",
            "citation_status": citation_status,
            "final_answer": final_answer,
            "node_traces": (state.get("node_traces", []) or []) + [node_trace],
        },
        final_answer=final_answer,
    )

    if save_trajectory and "trajectory_file" in locals():
        try:
            trajectory_file.write_text(json.dumps(standardized_trajectory, ensure_ascii=False, indent=2))
        except Exception:
            logger.exception("Failed to rewrite standardized trajectory with answer trace")

    return {
        "final_answer": final_answer,
        "execution_status": "success",
        "answer_status": answer_status,
        "schema_status": "valid",
        "citation_status": citation_status,
        "node_traces": [node_trace],
    }


def build_finance_deep_researcher(
    search_tools_config_path: str = "configs/finance_search_tools.yaml",
    rerank_config_path: str = "configs/finance_rerank.yaml",
    agent_config_path: str = "configs/finance_agent.yaml"
) -> StateGraph:
    """Build the finance deep researcher graph.

    修改说明（按技术文档）：
    - 使用 evidence_assessor 替代 evidence_selector + sufficiency_judge
    - rerank -> evidence_assessor -> followup_query_planner_node / answer_node

    注意：
    - 组件初始化统一通过 initialize_components() 完成；
    - 不在本函数中创建未使用的局部 search_env / reranker，避免重复初始化和计时归因混乱；
    - 节点运行时通过 get_search_env()/get_reranker()/get_agent_config() 读取全局或 config 注入组件。
    """
    initialize_components(
        search_tools_config_path=search_tools_config_path,
        rerank_config_path=rerank_config_path,
        agent_config_path=agent_config_path,
        force=False,
    )

    agent_config = _global_agent_config or load_agent_config(agent_config_path)
    search_cfg = agent_config.get("search", {})
    concurrent = search_cfg.get("concurrent", True)
    max_workers = search_cfg.get("max_workers", 20)
    logger.info(f"Building graph: concurrent={concurrent}, max_workers={max_workers}")

    builder = StateGraph(
        FinanceAgentState,
        input=FinanceInputState,
        config_schema=RunnableConfig
    )

    # 新架构：使用 evidence_assessor 替代 evidence_selector + sufficiency_judge
    builder.add_node("question_planner", question_planner_node)
    builder.add_node("search_node", search_node)
    builder.add_node("rerank_node", rerank_node)
    builder.add_node("evidence_assessor", evidence_assessor_node)  # 新节点
    builder.add_node("followup_query_planner_node", followup_query_planner_node)
    builder.add_node("answer_node", answer_node)

    # 新路由逻辑
    builder.add_edge(START, "question_planner")
    builder.add_edge("question_planner", "search_node")
    builder.add_edge("search_node", "rerank_node")
    builder.add_edge("rerank_node", "evidence_assessor")  # rerank -> evidence_assessor
    # evidence_assessor 使用 Command 路由，不需要显式 add_edge
    # followup_query_planner_node uses Command to route novel queries to search,
    # or exhausted repeated queries directly to answer.
    builder.add_edge("answer_node", END)

    return builder.compile()


# Wrapper function with timing (包含 graph_build 计时)
async def run_with_timing(question: str, config: Optional[Dict] = None) -> Dict[str, Any]:
    """Run the finance deep researcher with complete timing tracking.

    修复点：
    - 声明 global _global_graph，避免 UnboundLocalError；
    - graph_build 放入 pipeline 内部，避免 stage_stats_sum 与 pipeline_total_time 口径不一致；
    - 无论 graph_build 或 graph.ainvoke 是否失败，都在 finally 中关闭 stage/pipeline/question 并输出 timing_report；
    - runtime_config 兼容传入 {"configurable": ...} 或直接传 configurable 内容两种方式。
    """
    global _global_graph

    ledger = reset_timing_ledger()
    ledger.start_question()

    status = "success"
    result: Dict[str, Any] = {}
    pipeline_started = False

    try:
        ledger.start_pipeline()
        pipeline_started = True

        # Graph build / reuse stage. 即使复用 graph，也记录一个极小 stage，保证 pipeline 账本闭合。
        ledger.start_stage("graph_build", round_id=0)
        graph_reused = _global_graph is not None
        try:
            if _global_graph is None:
                _global_graph = build_finance_deep_researcher()
            ledger.set_output_summary({"reused": graph_reused})
            ledger.end_stage()
        except Exception:
            logger.exception("Graph build failed")
            ledger.end_stage(status="failed")
            raise

        initial_state = {
            "question": question,
            "current_date": datetime.now().strftime("%Y年%m月%d日"),
        }
        if config and "configurable" in config:
            runtime_config = config
        else:
            runtime_config = {"configurable": config or {}}

        invoke_result = await _global_graph.ainvoke(initial_state, runtime_config)
        result = dict(invoke_result or {})

    except Exception as e:
        status = "failed"
        result = {"error": str(e)}
        logger.exception("Pipeline failed")

        # 如果异常发生时仍有未关闭 stage，尽量关闭，保证 timing_report 可用。
        if getattr(ledger, "_current_stage", None) is not None:
            try:
                ledger.end_stage(status="failed")
            except Exception:
                logger.exception("Failed to close current timing stage after exception")

    finally:
        if pipeline_started:
            try:
                ledger.end_pipeline()
            except Exception:
                logger.exception("Failed to end pipeline timing")

        try:
            ledger.end_question()
        except Exception:
            logger.exception("Failed to end question timing")

        timing_report = ledger.build_full_report()
        # 生成标准化 trajectory，供测试脚本和后续数据构建直接使用。
        try:
            if status == "success":
                result["standardized_trajectory"] = build_standardized_trajectory(
                    state={**result, "status": status},
                    final_answer=result.get("final_answer"),
                )
        except Exception:
            logger.exception("Failed to build standardized_trajectory")
        # 兼容旧测试脚本：直接提供 timing_data，避免外层再用相邻 timestamp 差分重新计算。
        result["timing_report"] = timing_report
        result["timing_data"] = timing_report
        result["status"] = status
        result["timing_source"] = "timing_report_node_total_time"

        # 打印格式化报告。如果 format 失败，不影响主流程。
        try:
            print(format_timing_report(timing_report))
        except Exception:
            logger.exception("Failed to format timing report")

    return result


# Default compiled graph for langgraph.json
# LangGraph 配置需要暴露 compiled graph；同时让 run_with_timing 复用该 graph，避免重复构建。
finance_deep_researcher = build_finance_deep_researcher()
_global_graph = finance_deep_researcher
