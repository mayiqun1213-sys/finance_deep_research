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
8. Evidence Assessor 输出 query_requirements，不生成具体 next_round_query_plan
9. Follow-up Query Planner 根据 query_requirements 生成下一轮 query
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
from finance_deep_research.finance_prompts import (
    FINANCE_PLANNER_PROMPT,
    EVIDENCE_ASSESSOR_PROMPT,
    FOLLOWUP_PLANNER_PROMPT,
    ANSWER_OUTLINE_PROMPT,
)
from finance_deep_research.tools.search_registry import load_search_tools
from finance_deep_research.tools.search_env import SearchEnv
from finance_deep_research.rerank.bge_rerank_client import BgeRerankClient, load_rerank_config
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
            "normalized_question": text[:200],
            "sub_questions": []
        }


def fallback_evidence_assessment(
    original_question: str,
    current_round: int,
    max_search_rounds: int,
    raw_text: str = ""
) -> Dict[str, Any]:
    """Fallback for Evidence Assessor when JSON parsing fails."""
    if current_round >= max_search_rounds:
        return {
            "action": "answer",
            "decision_reason": "Evidence Assessor 输出 JSON 解析失败，且已达到最大搜索轮次，转入回答阶段并明确限制。",
            "stop_reason": "max_round_forced",
            "evidence_selection": [],
            "coverage_update": {
                "by_sub_question": [],
                "covered_aspects": [],
                "missing_aspects": ["证据评估结果解析失败"],
                "contradictions": [],
            },
            "next_round_search_focus": None,
            "query_requirements": None,
            "answer_outline": [
                "基于已检索证据谨慎回答原始问题",
                "明确说明当前证据评估失败及信息限制",
            ],
            "limitations": ["Evidence Assessor 输出解析失败，当前回答仅能基于已检索证据。"],
        }

    return {
        "action": "search",
        "decision_reason": "Evidence Assessor 输出 JSON 解析失败，当前无法确认核心信息已经充分，需要继续补充直接证据。",
        "stop_reason": None,
        "evidence_selection": [],
        "coverage_update": {
            "by_sub_question": [],
            "covered_aspects": [],
            "missing_aspects": ["当前证据评估失败，尚未形成可验证的核心证据闭环"],
            "contradictions": [],
        },
        "next_round_search_focus": f"围绕原始问题补充可直接支持核心结论的证据：{original_question}",
        "query_requirements": {
            "entities": [],
            "time_scope": "",
            "missing_info_types": ["核心事实", "直接证据"],
            "preferred_sources": ["report", "news", "announcement"],
            "must_cover": ["原始问题核心意图"],
            "avoid": ["重复无效 query"],
            "avoid_repeated_queries": True,
        },
        "answer_outline": [],
        "limitations": [],
    }


def fallback_followup_plan(state: FinanceAgentState, next_round: int) -> Dict[str, Any]:
    """Fallback for Follow-up Query Planner when JSON parsing fails or all queries are deduplicated.

    增强版：充分利用 query_requirements 中的 entities、missing_info_types、must_cover、preferred_sources。
    """
    original_question = state.get("question", "")
    missing_aspects = state.get("missing_aspects", []) or []
    next_round_search_focus = state.get("next_round_search_focus") or ""
    query_requirements = state.get("query_requirements") or {}

    # 从 query_requirements 提取更多信息
    entities = query_requirements.get("entities") or []
    missing_info_types = query_requirements.get("missing_info_types") or []
    must_cover = query_requirements.get("must_cover") or []
    preferred_sources = query_requirements.get("preferred_sources") or []

    # 构建补搜焦点
    focus = (
        next_round_search_focus
        or "；".join(missing_aspects)
        or "；".join(must_cover)
        or original_question
    )

    # 构建关键词，充分利用 entities、missing_info_types、must_cover
    keyword_parts = []
    keyword_parts.extend(entities[:3])
    keyword_parts.extend(missing_info_types[:4])
    keyword_parts.extend(must_cover[:3])

    if not keyword_parts:
        keyword_parts.extend(missing_aspects[:3])

    if not keyword_parts:
        keyword_parts.append(original_question)

    keyword = " ".join(str(x) for x in keyword_parts if x).strip()[:100]

    if not keyword:
        keyword = original_question[:100]

    # 根据 preferred_sources 决定使用哪些工具
    use_report = not preferred_sources or "report" in preferred_sources
    use_news = not preferred_sources or "news" in preferred_sources
    use_announcement = not preferred_sources or "announcement" in preferred_sources
    use_meeting = "meeting" in preferred_sources
    use_indicator = "indicator" in preferred_sources

    return {
        "sub_questions": [
            {
                "sub_question_id": f"SQ_next_{next_round}_fallback",
                "sub_question": focus,
                "reason": "Follow-up Planner 输出为空或 query 全部重复，使用 Evidence Assessor 的缺失信息和 query_requirements 构造兜底补搜问题。",
                "tool_queries": {
                    "report_keyword": keyword if use_report else None,
                    "news_keyword": keyword if use_news else None,
                    "indicator_keyword": " ".join(missing_info_types[:3]) if use_indicator and missing_info_types else None,
                    "report_semantic": [focus] if use_report else None,
                    "news_semantic": [focus] if use_news else None,
                    "meeting_semantic": [focus] if use_meeting else None,
                    "announcement_semantic": [focus] if use_announcement else None
                }
            }
        ]
    }


def evidence_dedup_key(ev: Dict[str, Any]) -> tuple:
    """Build dedup key for evidence.

    基于源文档去重，而不是基于 evidence_id。
    同一文档可以支持不同 sub_question。
    """
    return (
        ev.get("source_tool", ""),
        ev.get("source_doc_id", ""),
        ev.get("source_sub_question_id") or ev.get("sub_question_id", "")
    )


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
    }
    status_text = str(status or "").strip().lower()
    normalized = mapping.get(status_text, status_text)
    if normalized not in {"covered", "partially_covered", "uncovered", "resolved"}:
        return "uncovered"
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
            "supporting_evidence_ids": supporting_ids,
            "round_id": round_id,
            "is_active": True,
        })
    return normalized_entries


def derive_core_missing_aspects(
    coverage_entries: List[Dict[str, Any]],
    sub_questions: List[Dict[str, Any]],
    query_requirements: Optional[Dict[str, Any]],
    next_round_search_focus: Optional[str],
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

    if not missing and isinstance(query_requirements, dict):
        missing.extend(query_requirements.get("missing_info_types") or [])
        missing.extend(query_requirements.get("must_cover") or [])

    if not missing and next_round_search_focus:
        missing.append(next_round_search_focus)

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


def finalize_evidence_assessment(
    assessment: Dict[str, Any],
    current_coverage: List[Dict[str, Any]],
    sub_questions: List[Dict[str, Any]],
    current_round: int,
    max_search_rounds: int,
    force_answer_on_max_round: bool,
) -> Dict[str, Any]:
    """Normalize the assessor decision and enforce consistent routing semantics.

    Key invariants:
    - missing_aspects contains only core gaps;
    - limitations contains non-core limitations;
    - normal answer uses stop_reason=evidence_sufficient;
    - max round always routes to answer;
    - search requires a concrete core gap.
    """
    assessment = assessment if isinstance(assessment, dict) else {}
    coverage_update = assessment.get("coverage_update") or {}

    action = assessment.get("action")
    if action not in {"search", "answer"}:
        action = "search"

    covered_aspects = (
        assessment.get("covered_aspects")
        or coverage_update.get("covered_aspects")
        or []
    )
    missing_aspects = (
        assessment.get("missing_aspects")
        or coverage_update.get("missing_aspects")
        or []
    )
    contradictions = (
        assessment.get("contradictions")
        or coverage_update.get("contradictions")
        or []
    )
    limitations = assessment.get("limitations") or []
    query_requirements = assessment.get("query_requirements")
    next_round_search_focus = assessment.get("next_round_search_focus")

    missing_aspects = dedup_list([str(x) for x in ensure_list(missing_aspects) if x])
    limitations = dedup_list([str(x) for x in ensure_list(limitations) if x])
    contradictions = dedup_list([str(x) for x in ensure_list(contradictions) if x])
    covered_aspects = dedup_list([str(x) for x in ensure_list(covered_aspects) if x])

    if action == "search" and not missing_aspects:
        missing_aspects = derive_core_missing_aspects(
            current_coverage,
            sub_questions,
            query_requirements,
            next_round_search_focus,
        )

    all_covered = bool(current_coverage) and all(
        normalize_coverage_status(cov.get("status")) in {"covered", "resolved"}
        for cov in current_coverage
    )

    # Guardrail: a search decision without any core gap/conflict is internally inconsistent.
    if action == "search" and not missing_aspects and not contradictions and all_covered:
        action = "answer"
        assessment_reason = assessment.get("decision_reason") or ""
        assessment["decision_reason"] = (
            assessment_reason
            + " 当前轮必要子问题均已覆盖，且没有明确核心缺口，代码层将决策规范化为 answer。"
        ).strip()

    # Maximum round is a hard routing constraint.
    if force_answer_on_max_round and current_round >= max_search_rounds:
        original_action = action
        action = "answer"
        if missing_aspects or contradictions or original_action == "search":
            stop_reason = "max_round_forced"
            if "当前仍存在核心信息缺口，但已达到最大搜索轮次。" not in limitations:
                limitations.append("当前仍存在核心信息缺口，但已达到最大搜索轮次。")
        else:
            stop_reason = "evidence_sufficient"
    elif action == "answer":
        # Before max round, answer cannot coexist with unresolved core gaps.
        if missing_aspects or contradictions:
            action = "search"
            stop_reason = None
            if not next_round_search_focus:
                next_round_search_focus = "补齐仍未解决的核心信息缺口"
        else:
            stop_reason = "evidence_sufficient"
            next_round_search_focus = None
            query_requirements = None
    else:
        stop_reason = None

    if action == "search" and not missing_aspects:
        missing_aspects = ["未形成足以回答核心问题的证据闭环"]

    if action == "search" and not next_round_search_focus:
        next_round_search_focus = "围绕核心缺口补充直接证据"

    if action == "search" and not isinstance(query_requirements, dict):
        query_requirements = {
            "entities": [],
            "time_scope": "",
            "missing_info_types": missing_aspects[:4],
            "preferred_sources": ["report", "news", "announcement"],
            "must_cover": missing_aspects[:4],
            "avoid": covered_aspects[:6],
            "avoid_repeated_queries": True,
        }

    if action == "answer" and stop_reason == "evidence_sufficient":
        # By contract, non-core gaps belong in limitations, not missing_aspects.
        missing_aspects = []
        next_round_search_focus = None
        query_requirements = None

    return {
        "action": action,
        "decision_reason": assessment.get("decision_reason") or "",
        "stop_reason": stop_reason,
        "covered_aspects": covered_aspects,
        "missing_aspects": missing_aspects,
        "contradictions": contradictions,
        "next_round_search_focus": next_round_search_focus,
        "query_requirements": query_requirements,
        "answer_outline": assessment.get("answer_outline") or [],
        "limitations": limitations,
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
        if ev.get("source_sub_question_id") == sub_question_id or ev.get("sub_question_id") == sub_question_id
    ]


def normalize_tool_queries(tool_queries: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize tool_queries field types.

    keyword 类型字段统一为 str 或 None。
    semantic 类型字段统一为 list[str] 或 None。
    """
    if not tool_queries:
        return {
            "report_keyword": None,
            "news_keyword": None,
            "indicator_keyword": None,
            "report_semantic": None,
            "news_semantic": None,
            "meeting_semantic": None,
            "announcement_semantic": None,
        }

    keyword_fields = ["report_keyword", "news_keyword", "indicator_keyword"]
    semantic_fields = ["report_semantic", "news_semantic", "meeting_semantic", "announcement_semantic"]

    normalized = {}

    for field in keyword_fields:
        value = tool_queries.get(field)
        if isinstance(value, list):
            value = " ".join(str(x) for x in value)
        normalized[field] = value or None

    for field in semantic_fields:
        value = tool_queries.get(field)
        if value is None or value == "":
            normalized[field] = None
        elif isinstance(value, str):
            normalized[field] = [value]
        elif isinstance(value, list):
            normalized[field] = [str(x) for x in value if x]
        else:
            normalized[field] = None

    return normalized


def normalize_sub_questions(sub_questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize sub_question structure.

    确保 tool_queries 字段类型统一。
    """
    normalized = []
    for idx, sq in enumerate(sub_questions or []):
        if not isinstance(sq, dict):
            continue
        sq_copy = sq.copy()
        sq_copy["sub_question_id"] = sq_copy.get("sub_question_id") or f"SQ{idx + 1}"
        sq_copy["sub_question"] = sq_copy.get("sub_question") or ""
        sq_copy["reason"] = sq_copy.get("reason") or ""
        sq_copy["required_info_types"] = sq_copy.get("required_info_types") or []
        sq_copy["tool_queries"] = normalize_tool_queries(sq.get("tool_queries", {}))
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
            "reason": sq.get("reason"),
            "required_info_types": sq.get("required_info_types", []),
            "target_missing_aspects": sq.get("target_missing_aspects", []),
        })
    return compact


def parse_planner_output(raw: Dict[str, Any], question: str, current_date: str) -> Dict[str, Any]:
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
            "global_constraints": payload.get("global_constraints", {}),
        }
        action = payload.get("action") or raw.get("action") or "search"

    normalized_question = qc.get("normalized_question") or question
    question_context = strip_nested_current_query_plan({
        "original_question": qc.get("original_question") or question,
        "question": qc.get("question") or normalized_question,
        "normalized_question": normalized_question,
        "question_type": qc.get("question_type") or "unknown",
        "intent": qc.get("intent") or "",
        "entities": qc.get("entities") or [],
        "time_scope": qc.get("time_scope") or "",
        "current_date": qc.get("current_date") or current_date,
    })

    sub_questions = normalize_sub_questions(sp.get("sub_questions", []))
    active_plan = strip_nested_current_query_plan({
        "round_id": sp.get("round_id", 1),
        "plan_type": sp.get("plan_type", "initial"),
        "action": sp.get("action", action),
        "decomposition_needed": sp.get("decomposition_needed", bool(sub_questions)),
        "sub_questions": sub_questions,
        "global_constraints": sp.get("global_constraints", {}),
    })

    return {"question_context": question_context, "active_plan": active_plan}


def summarize_plan(active_plan: Dict[str, Any]) -> Dict[str, Any]:
    """Generate round_plans summary entry from active_plan."""
    return {
        "round_id": active_plan.get("round_id"),
        "plan_type": active_plan.get("plan_type"),
        "sub_question_ids": [sq.get("sub_question_id") for sq in active_plan.get("sub_questions", [])],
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
            "reason": sq.get("reason"),
            "required_info_types": sq.get("required_info_types", []),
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
            "content_preview": (ev.get("content_preview") or "")[:max_preview_chars],
            "evidence_quality": ev.get("evidence_quality", "medium"),
        }
        for ev in evidence_pool
    ]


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

    return {
        "question_context": state.get("question_context", {}),
        "active_plan": compact_active_plan,
        # 明确的 sub_questions 字段（与 reranked_results 的 key 对齐）
        "sub_questions": sub_questions,
        "reranked_results": compact_reranked_results(reranked_results, content_max_chars=max_doc_chars),
        "evidence_pool_summary": summarize_evidence_pool(state.get("evidence_pool", [])),
        "coverage_state": compact_coverage_state_for_assessor(state.get("coverage_state", {})),
        "search_history_summary": state.get("search_history_summary", []),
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
    """Generate query fingerprint for deduplication."""
    normalized = normalize_query(query)
    return f"{source_tool}:{normalized}"


def compute_result_stats(raw_results: Dict[str, List], reranked_results: Dict[str, List]) -> Dict[str, Any]:
    """Compute search result statistics."""
    total_raw = sum(len(docs) for docs in raw_results.values())
    total_reranked = sum(len(docs) for docs in reranked_results.values())
    rerank_failed = total_raw - total_reranked

    scores = []
    for docs in reranked_results.values():
        for doc in docs:
            score = doc.get("rerank_score")
            if score is not None:
                scores.append(score)

    return {
        "total_results": total_raw,
        "rerank_success_count": total_reranked,
        "rerank_failed_count": rerank_failed,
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

    for sq in active_plan.get("sub_questions", []):
        sqid = sq.get("sub_question_id")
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
                    })
            else:
                executed_queries.append({
                    "sub_question_id": sqid,
                    "source_tool": source_tool,
                    "query": query_value,
                })

    query_fingerprints = [
        make_query_fingerprint(x["source_tool"], x["query"])
        for x in executed_queries
    ]

    result_stats = compute_result_stats(raw_results, reranked_results)

    return {
        "round_id": round_id,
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
        tool_queries = sq.get("tool_queries", {})
        for source_tool, query_value in tool_queries.items():
            if not query_value:
                continue
            if isinstance(query_value, list):
                queries = query_value
            else:
                queries = [query_value]

            for q in queries:
                fp = make_query_fingerprint(source_tool, q)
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
    """Build standardized input for Follow-up Planner.

    修改说明（按技术文档）：
    - 优先从 last_assessment.missing_aspects 获取缺口
    - 其次从 coverage_state.missing_aspects 获取
    - 如果都为空，使用 fallback 规则生成 missing_aspects
    """
    last_assessment = state.get("last_assessment", {})
    coverage_state = state.get("coverage_state", {})
    query_requirements = last_assessment.get("query_requirements", {})
    next_round_search_focus = last_assessment.get("next_round_search_focus", "")

    # 优先从 last_assessment 获取 missing_aspects
    missing_aspects = last_assessment.get("missing_aspects", [])

    # 如果为空，从 coverage_state 获取
    if not missing_aspects:
        missing_aspects = coverage_state.get("missing_aspects", [])

    # 如果仍为空，使用 fallback 规则（按技术文档）
    if not missing_aspects:
        # fallback 1: 从 query_requirements.missing_info_types + must_cover
        fallback_parts = []
        if query_requirements:
            missing_info_types = query_requirements.get("missing_info_types", [])
            must_cover = query_requirements.get("must_cover", [])
            fallback_parts.extend(missing_info_types)
            fallback_parts.extend(must_cover)

        if fallback_parts:
            missing_aspects = fallback_parts

        # fallback 2: 使用 next_round_search_focus
        if not missing_aspects and next_round_search_focus:
            missing_aspects = [next_round_search_focus]

    # 确保 missing_aspects 非空（如果 action=search）
    # 如果最终还是空，添加警告标记
    if not missing_aspects:
        logger.warning(
            "Follow-up Planner input: missing_aspects is empty despite action=search. "
            f"query_requirements={query_requirements}, next_round_search_focus={next_round_search_focus}"
        )

    return {
        "question_context": state.get("question_context", {}),
        "coverage_state": coverage_state,
        "last_assessment": {
            "missing_aspects": missing_aspects,  # 使用处理后的 missing_aspects
            "next_round_search_focus": next_round_search_focus,
            "query_requirements": query_requirements,
        },
        "search_history_summary": state.get("search_history_summary", []),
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
    search_plan.setdefault("global_constraints", {})
    search_plan["sub_questions"] = normalize_sub_questions(search_plan.get("sub_questions", []))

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
        content = d.get("content") or d.get("text") or ""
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
            "title": (d.get("title") or "")[:120],
            "source_tool": d.get("source_tool", ""),
            "publish_time": str(publish_time)[:30] if publish_time else "",
            "rerank_score": d.get("rerank_score"),
            "content": content[:max_doc_chars],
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

    # Input preparation
    with ledger.timing_block("input_prepare_time"):
        history_state = {
            "search_history": state.get("search_history", []),
            "missing_aspects": state.get("missing_aspects", [])
        }
        current_date = datetime.now().strftime("%Y年%m月%d日")

    # Prompt construction
    with ledger.timing_block("prompt_build_time"):
        prompt = FINANCE_PLANNER_PROMPT.format(
            question=state["question"],
            history_state=json.dumps(history_state, ensure_ascii=False, indent=2),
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
        parsed = parse_planner_output(raw_output, state["question"], current_date)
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

    # ========== 关键修改：构建拍平后的 Planner 输出 ==========
    # current_query_plan 仅作为 active_plan 的 legacy alias，不能再包装 question_context/search_plan。
    normalized_output = build_planner_output_for_trace(question_context, active_plan)

    # Trajectory record（旧格式，保留兼容）- 使用规范化输出
    trajectory_record = {
        "stage": "planner",
        "round_id": 0,
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"query_plan": normalized_output},  # 使用规范化输出（包含回填字段）
        "observation": {"raw_response": response.content, "llm_time": llm_elapsed}
    }

    # Node trace（新格式，按技术文档）- 使用规范化输出
    node_trace = {
        "node_name": "planner",
        "round_id": 0,
        "node_input": {
            "question": state["question"],
            "history_state": history_state,
            "current_date": current_date,
        },
        "node_output": normalized_output,  # 使用规范化输出（包含回填字段）
        "state_delta": {
            "question_context": question_context,
            "active_plan": active_plan,
            "sub_questions_count": len(active_plan.get("sub_questions", [])),  # 新增
        },
        "quality_flags": {
            "parsed_active_plan": True,  # 新增
            "sub_questions_count": len(active_plan.get("sub_questions", [])),  # 新增
        },
        "created_at": now_iso(),
    }

    # 设置 max_search_rounds（从配置或默认）
    max_search_rounds = agent_cfg.get("agent", {}).get("max_search_rounds", 3)

    # 返回结果：新增标准字段，兼容旧字段
    return {
        # 新增标准字段
        "question_context": question_context,
        "active_plan": active_plan,
        "round_plans": [summarize_plan(active_plan)],
        "node_traces": [node_trace],
        "max_search_rounds": max_search_rounds,
        # 兼容旧字段（由新字段派生）
        "round_id": 1,
        "normalized_question": question_context.get("normalized_question"),
        "question_type": question_context.get("question_type"),
        "intent": question_context.get("intent"),
        "entities": question_context.get("entities", []),
        "time_scope": question_context.get("time_scope"),
        "sub_questions": active_plan.get("sub_questions", []),
        "current_query_plan": active_plan,
        # 其他字段
        "next_action": "search",
        "search_history": [raw_output],  # 兼容旧逻辑
        "trajectory": [trajectory_record],  # 兼容旧逻辑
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

    # Input preparation - 支持新旧两种模式
    with ledger.timing_block("input_prepare_time"):
        # 检查是否使用新的标准字段
        use_new_schema = bool(state.get("active_plan"))

        if use_new_schema:
            # 统一读取 active_plan
            active_plan = state.get("active_plan", {})
            sub_questions = active_plan.get("sub_questions", [])
        else:
            # 兼容旧逻辑
            query_plan = state.get("current_query_plan", {})
            sub_questions = query_plan.get("sub_questions", [])
            active_plan = query_plan

        top_k_per_tool = agent_cfg.get("agent", {}).get("search_top_k_per_tool", 5)

    if search_env is None or not sub_questions:
        ledger.end_stage(status="error")
        error_record = {
            "stage": "search",
            "round_id": state["round_id"],
            "timestamp": datetime.now().isoformat(),
            "node_start_time": ledger.stages[-1]["node_start_time"],
            "node_end_time": ledger.stages[-1]["node_end_time"],
            "node_total_time": ledger.stages[-1]["node_total_time"],
            "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
            "action": {"query_plan": active_plan},
            "observation": {"raw_results_count": 0, "error": "search_env is None or no sub_questions"}
        }
        return {"raw_results_by_round": [{}], "trajectory": [error_record]}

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
    ledger.set_input_summary({"sub_questions_count": len(sub_questions), "use_new_schema": use_new_schema})
    ledger.set_output_summary({"raw_results_count": total_count})
    ledger.end_stage()

    # Trajectory record（旧格式，保留兼容）
    trajectory_record = {
        "stage": "search",
        "round_id": state["round_id"],
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"query_plan": active_plan, "top_k_per_tool": top_k_per_tool},
        "observation": {"raw_results_count": total_count, "concurrent": search_env.concurrent}
    }

    # Node trace（新格式，按技术文档）
    node_trace = {
        "node_name": "search",
        "round_id": state.get("round_id", 1),
        "node_input": {
            "active_plan": compact_active_plan_for_assessor(active_plan) if use_new_schema else active_plan,
            "top_k_per_tool": top_k_per_tool,
        },
        "node_output": {
            "raw_results_count": total_count,
            "sub_question_ids": list(raw_results.keys()),
        },
        "state_delta": {
            "raw_results_by_round": raw_results_dump,
        },
        "quality_flags": {
            "used_active_plan": use_new_schema,
            "sub_questions_count": len(sub_questions),
            "total_results": total_count,
            "concurrent": search_env.concurrent,
        },
        "created_at": now_iso(),
    }

    # 返回结果：新增 search_history_summary（待 Evidence Assessor 补充）
    result = {
        "raw_results_by_round": [raw_results_dump],
        "node_traces": [node_trace],  # 新增：node_traces
        "trajectory": [trajectory_record],  # 兼容旧逻辑
    }

    # 如果使用新 schema，生成 search_history_summary（待 rerank_node 和 Evidence Assessor 补充）
    if use_new_schema:
        round_summary = summarize_search_round(
            round_id=active_plan.get("round_id", state.get("round_id", 1)),
            active_plan=active_plan,
            raw_results=raw_results_dump,
            reranked_results={},  # 空，待 rerank_node 补充
        )
        # 使用 override 格式返回，保持一致性
        result["search_history_summary"] = {
            "type": "override",
            "value": [round_summary]
        }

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
    top_k = agent_cfg.get("agent", {}).get("rerank_top_k_per_sub_question", 10)

    # Input preparation
    with ledger.timing_block("input_prepare_time"):
        raw_results_dump = state["raw_results_by_round"][-1] if state.get("raw_results_by_round") else {}
        sub_questions = (state.get("active_plan", {}) or {}).get("sub_questions") or state.get("sub_questions", [])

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
                top_k=top_k
            )
            api_elapsed = time.perf_counter() - api_start
            return (sub_question_id, ranked_docs, {"doc_count": len(docs), "api_time": api_elapsed})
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

    # Trajectory record（旧格式，保留兼容）
    trajectory_record = {
        "stage": "rerank",
        "round_id": state["round_id"],
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"top_k": top_k, "concurrent": True},
        "observation": {
            "reranked_results_count": total_reranked,
            "api_timings": api_timings
        }
    }

    # Node trace（新格式，按技术文档）
    node_trace = {
        "node_name": "rerank",
        "round_id": state.get("round_id", 1),
        "node_input": {
            "raw_results_count": sum(len(docs) for docs in raw_results_dump.values()),
            "sub_question_ids": list(raw_results_dump.keys()),
            "top_k": top_k,
        },
        "node_output": {
            "reranked_results_count": total_reranked,
            "sub_question_ids": list(reranked.keys()),
        },
        "state_delta": {
            "reranked_results_by_round": reranked,
        },
        "quality_flags": {
            "rerank_api_time": sum(t.get("api_time", 0) for t in api_timings),
            "failed_sub_questions": sum(1 for t in api_timings if t.get("error")),
        },
        "created_at": now_iso(),
    }

    # 返回结果
    result = {
        "reranked_results_by_round": [reranked],
        "node_traces": [node_trace],  # 新增：node_traces
        "trajectory": [trajectory_record],  # 兼容旧逻辑
    }

    # 如果使用新 schema，更新 search_history_summary（补充 result_stats）
    if state.get("search_history_summary"):
        search_history_summary = state.get("search_history_summary", [])
        if search_history_summary:
            last_summary = search_history_summary[-1]
            # 补充 result_stats（此时 reranked_results 已有）
            result_stats = compute_result_stats(raw_results_dump, reranked)
            last_summary["result_stats"] = result_stats
            # 使用 override 格式更新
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
    5. 如果不足，输出 missing_aspects、next_round_search_focus、query_requirements
    6. 如果足够，输出 answer_outline
    7. 不生成具体 next_round_query_plan（由 Follow-up Planner 负责）
    """
    ledger = get_timing_ledger()
    ledger.start_stage("evidence_assessor", state["round_id"])

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})
    max_search_rounds = state.get("max_search_rounds", agent_cfg.get("agent", {}).get("max_search_rounds", 3))
    max_doc_chars = agent_cfg.get("assessor", {}).get("max_doc_chars", 800)
    force_answer_on_max_round = agent_cfg.get("judge", {}).get("force_answer_on_max_round", True)

    # Input preparation - 支持新旧两种模式
    with ledger.timing_block("input_prepare_time"):
        reranked = state["reranked_results_by_round"][-1] if state.get("reranked_results_by_round") else {}
        evidence_pool = state.get("evidence_pool", [])

        # 检查是否使用新的标准字段
        use_new_schema = state.get("question_context") and state.get("active_plan")

        if use_new_schema:
            # 使用新的标准化输入（按技术文档）
            # 但 prompt 格式暂时保持不变，后续 Step 2 修改
            # 这里只是构建标准化输入数据结构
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

            # 构建标准化输入（用于后续训练样本切分）
            standardized_input = build_evidence_assessor_input(state, reranked, max_doc_chars)

            # 对 reranked 输入做 slim 处理（与原逻辑一致）
            slim_reranked = {
                subq_id: slim_docs_for_assessor(docs, max_doc_chars=max_doc_chars)
                for subq_id, docs in reranked.items()
            }

            # 构建 prompt 输入 JSON（暂时使用原有格式，Step 2 修改后使用新格式）
            # Step 1 只改 State 写入，不改 Prompt
            reranked_json = json.dumps(slim_reranked, ensure_ascii=False, indent=2)
            sub_questions_json = json.dumps(sub_questions, ensure_ascii=False, indent=2)
            evidence_pool_json = json.dumps(evidence_pool, ensure_ascii=False, indent=2)
            # 使用轻量搜索历史，避免把完整 raw planner 输出重复塞给 Assessor。
            search_history_json = json.dumps(search_history_summary, ensure_ascii=False, indent=2)

            normalized_question = question_context.get("normalized_question", state["question"])
        else:
            # 使用原有输入构建方式（兼容）
            sub_questions = state.get("sub_questions", [])
            search_history = state.get("search_history", [])

            # 对 reranked 输入做 slim 处理
            slim_reranked = {
                subq_id: slim_docs_for_assessor(docs, max_doc_chars=max_doc_chars)
                for subq_id, docs in reranked.items()
            }

            reranked_json = json.dumps(slim_reranked, ensure_ascii=False, indent=2)
            sub_questions_json = json.dumps(sub_questions, ensure_ascii=False, indent=2)
            evidence_pool_json = json.dumps(evidence_pool, ensure_ascii=False, indent=2)
            search_history_json = json.dumps(search_history, ensure_ascii=False, indent=2)
            coverage_state_json = json.dumps(
                compact_coverage_state_for_assessor(state.get("coverage_state", {})),
                ensure_ascii=False,
                indent=2,
            )

            normalized_question = state.get("normalized_question", state["question"])
            standardized_input = None

    # Prompt build（暂时使用原有 prompt 格式，Step 2 修改）
    with ledger.timing_block("prompt_build_time"):
        prompt = EVIDENCE_ASSESSOR_PROMPT.format(
            original_question=state["question"],
            normalized_question=normalized_question,
            sub_questions=sub_questions_json,
            reranked_results=reranked_json,
            evidence_pool=evidence_pool_json,
            coverage_state=coverage_state_json,
            search_history=search_history_json,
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
                raw_text=response.content
            )
        )

    # Evidence ID generation and pool update - 支持新旧两种方式
    with ledger.timing_block("evidence_gen_time"):
        selected_evidence = assessment.get("selected_evidence", []) or assessment.get("evidence_selection", [])
        new_evidence = []
        selected_keys_by_subq = {}  # 记录每个 sub_question 选择了哪些 dedup_key
        evidence_quality_by_subq = {}  # 记录每个 sub_question 的 evidence_quality
        evidence_roles_by_subq = {}  # 记录每个 sub_question 的 evidence_roles
        reasons_by_subq = {}  # 记录每个 sub_question 的 reasons

        # 处理 selected_evidence（支持 evidence_selection 和 selected_evidence 两种字段名）
        for selection in selected_evidence:
            sub_question_id = selection.get("sub_question_id")
            useful_indices = selection.get("useful_indices", [])
            qualities = selection.get("evidence_quality", [])
            roles = selection.get("evidence_roles", [])
            reasons = selection.get("reasons", [])
            docs = reranked.get(sub_question_id, [])

            # 记录 quality、roles、reasons
            evidence_quality_by_subq[sub_question_id] = qualities
            evidence_roles_by_subq[sub_question_id] = roles
            reasons_by_subq[sub_question_id] = reasons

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

                metadata = doc.get("metadata") or {}
                evidence = {
                    "evidence_id": evidence_id,
                    "round_id": state.get("round_id", 1),
                    "sub_question_id": sub_question_id,
                    "document_index": doc_idx,
                    "source_doc_id": doc.get("doc_id", f"doc_{doc_idx}"),
                    "source_tool": doc.get("source_tool", "unknown"),
                    "rerank_score": doc.get("rerank_score"),
                    "title": doc.get("title", ""),
                    "content": doc.get("content", "")[:500],
                    "content_preview": doc.get("content", "")[:500],
                    "reason_to_keep": reason,
                    "evidence_quality": quality,
                    "evidence_role": role,
                    "selection_reason": reason,
                    "publish_time": doc.get("publish_time") or metadata.get("publish_time") or metadata.get("pubTs"),
                    "url": doc.get("url"),
                    "metadata": metadata,
                }

                # 记录 dedup_key 用于去重后回填
                key = evidence_dedup_key(evidence)
                selected_keys_by_subq.setdefault(sub_question_id, []).append(key)
                new_evidence.append(evidence)

        # Merge and deduplicate evidence pool
        merged_evidence = list(evidence_pool) + new_evidence
        seen_keys = set()
        deduped_evidence = []
        for ev in merged_evidence:
            key = evidence_dedup_key(ev)
            if key not in seen_keys:
                seen_keys.add(key)
                deduped_evidence.append(ev)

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

        added_evidence_ids = dedup_list([
            retained_key_to_evidence_id.get(evidence_dedup_key(ev))
            for ev in new_evidence
            if retained_key_to_evidence_id.get(evidence_dedup_key(ev))
        ])

        # 累计 coverage_state 仅用于状态追踪；本轮 node_output 只保留当前 active_plan 的 coverage。
        if use_new_schema:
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
        else:
            coverage_state = None

        # 统一选中证据结构，并把 evidence_id 与索引选择对齐。
        normalized_selected_evidence = []
        for sel in selected_evidence:
            sqid = sel.get("sub_question_id")
            normalized_selected_evidence.append({
                "sub_question_id": sqid,
                "useful_indices": sel.get("useful_indices", []),
                "evidence_quality": evidence_quality_by_subq.get(sqid, []),
                "evidence_roles": evidence_roles_by_subq.get(sqid, []),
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
        )

        final_assessment = {
            **decision_part,
            "selected_evidence": normalized_selected_evidence,
            "coverage_by_sub_question": coverage_by_sub_question,
        }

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
        "use_new_schema": use_new_schema,
    })
    ledger.set_output_summary({
        "decision": final_assessment.get("action"),
        "selected_evidence_count": len(added_evidence_ids),
        "deduped_pool_count": len(deduped_evidence),
        "covered_aspects_count": len(final_assessment.get("covered_aspects", [])),
        "missing_aspects_count": len(final_assessment.get("missing_aspects", []))
    })
    ledger.end_stage()

    # Trajectory record（旧格式，保留兼容）
    trajectory_record = {
        "stage": "evidence_assessor",
        "round_id": state["round_id"],
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"assessment": final_assessment},  # 使用最终规范化输出
        "observation": {
            "decision": final_assessment.get("action"),
            "selected_evidence_count": len(added_evidence_ids),
            "deduped_pool_count": len(deduped_evidence),
            "llm_time": llm_elapsed,
            "max_doc_chars": max_doc_chars,
            # 关键：添加 evidence_pool 统计，确保 trace 与 evidence_pool 一致
            "selected_evidence": final_assessment.get("selected_evidence", []),
            "coverage_by_sub_question": final_assessment.get("coverage_by_sub_question", []),
            "covered_aspects": final_assessment.get("covered_aspects", []),
            "missing_aspects": final_assessment.get("missing_aspects", []),
            "limitations": final_assessment.get("limitations", []),
            "stop_reason": final_assessment.get("stop_reason"),
            "max_round_forced_answer": final_assessment.get("stop_reason") == "max_round_forced",
        }
    }

    # Node trace（新格式，按技术文档）
    node_trace = {
        "node_name": "evidence_assessor",
        "round_id": state.get("round_id", 1),
        "node_input": standardized_input or {
            "original_question": state["question"],
            "normalized_question": normalized_question,
            "sub_questions": sub_questions,
            "reranked_results": slim_reranked,
            "evidence_pool": evidence_pool,
            "search_history": state.get("search_history", []),
            "round_info": {
                "current_round": state.get("round_id", 1),
                "max_search_rounds": max_search_rounds,
            },
        },
        "node_output": final_assessment,  # 使用最终规范化输出
        "state_delta": {
            "added_evidence_ids": added_evidence_ids,
            "evidence_pool_count": len(deduped_evidence),  # 新增：evidence_pool 统计
            "updated_coverage_sub_questions": [cov.get("sub_question_id") for cov in coverage_by_sub_question],
            "covered_aspects": final_assessment.get("covered_aspects", []),  # 新增
            "missing_aspects": final_assessment.get("missing_aspects", []),  # 新增
            "next_action": final_assessment.get("action"),
        },
        "quality_flags": {
            "selected_evidence_count": len(added_evidence_ids),  # 新增
            "added_evidence_count": len(added_evidence_ids),  # 新增
            "rerank_failed_count": sum(len(docs) for docs in reranked.values()) - len(added_evidence_ids),
            "has_incremental_evidence": len(added_evidence_ids) > 0,
            "max_round_forced_answer": final_assessment.get("stop_reason") == "max_round_forced",
            "not_for_sft_train": final_assessment.get("stop_reason") == "max_round_forced",
            "evidence_sufficient_answer": final_assessment.get("stop_reason") == "evidence_sufficient",
        },
        "created_at": now_iso(),
    }

    # 构建 update 字典 - evidence_pool 使用 override 格式
    # 使用最终规范化输出（按技术文档要求）
    update = {
        "selected_evidence": final_assessment.get("selected_evidence", []),
        "evidence_pool": {
            "type": "override",
            "value": deduped_evidence
        },
        "coverage_by_sub_question": final_assessment.get("coverage_by_sub_question", []),
        "covered_aspects": final_assessment.get("covered_aspects", []),
        "missing_aspects": final_assessment.get("missing_aspects", []),
        "contradictions": final_assessment.get("contradictions", []),
        "decision_reason": final_assessment.get("decision_reason", ""),
        "stop_reason": final_assessment.get("stop_reason"),
        "next_round_search_focus": final_assessment.get("next_round_search_focus"),
        "query_requirements": final_assessment.get("query_requirements"),
        "answer_outline": final_assessment.get("answer_outline", []),
        "limitations": final_assessment.get("limitations", []),
        "last_assessment": final_assessment,  # 保存最终规范化输出
        "node_traces": [node_trace],
        "trajectory": [trajectory_record]
    }

    # 如果使用新 schema，更新 coverage_state 和 search_history_summary
    if use_new_schema and coverage_state:
        update["coverage_state"] = coverage_state

        # 更新 search_history_summary（补充 Evidence Assessor 输出）
        search_history_summary = state.get("search_history_summary", [])
        if search_history_summary:
            last_summary = search_history_summary[-1]
            last_summary["selected_evidence_ids"] = added_evidence_ids
            last_summary["new_covered_aspects"] = final_assessment.get("covered_aspects", [])
            last_summary["remaining_missing_aspects"] = final_assessment.get("missing_aspects", [])
            # 使用 override 格式更新
            update["search_history_summary"] = {
                "type": "override",
                "value": search_history_summary
            }

    # 路由只依赖已经规范化后的 action。
    if final_assessment.get("action") == "answer":
        update["next_action"] = "answer"
        if final_assessment.get("stop_reason") == "max_round_forced":
            logger.info(
                "Evidence Assessor: MAX_ROUND_FORCED_ANSWER at round %s, missing_aspects=%s",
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


async def followup_query_planner_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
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

    # Input preparation - 支持新旧两种模式
    with ledger.timing_block("input_prepare_time"):
        original_question = state["question"]

        # 检查是否使用新的标准字段
        use_new_schema = state.get("question_context") and state.get("coverage_state")

        if use_new_schema:
            # 使用新的标准化输入（按技术文档）
            standardized_input = build_followup_planner_input(state)

            # 提取输入字段（兼容 prompt 格式，Step 2 修改后使用新格式）
            question_context = state.get("question_context", {})
            coverage_state = state.get("coverage_state", {})
            last_assessment = state.get("last_assessment", {})

            normalized_question = question_context.get("normalized_question", original_question)
            next_round_search_focus = last_assessment.get("next_round_search_focus", "")
            query_requirements = last_assessment.get("query_requirements", {}) or {}
            # 使用 build_followup_planner_input 的最终 fallback 后 missing_aspects，避免内部有缺口但落盘为空
            missing_aspects = (standardized_input.get("last_assessment", {}) or {}).get("missing_aspects", [])
            search_history = state.get("search_history", [])

            # 提取 previous_queries 用于去重
            previous_queries = []
            for history_item in search_history:
                sub_questions = history_item.get("sub_questions", [])
                for sq in sub_questions:
                    tool_queries = sq.get("tool_queries", {})
                    for tool_name, query_value in tool_queries.items():
                        if query_value:
                            if isinstance(query_value, str):
                                previous_queries.append(query_value)
                            elif isinstance(query_value, list):
                                previous_queries.extend(query_value)

            # 从 search_history_summary 提取 query_fingerprints 用于去重
            query_overlap_hints = standardized_input.get("query_overlap_hints", {})
            avoid_fingerprints = set(query_overlap_hints.get("avoid_queries", []))
        else:
            # 使用原有输入构建方式（兼容）
            normalized_question = state.get("normalized_question", original_question)
            missing_aspects = state.get("missing_aspects", [])
            next_round_search_focus = state.get("next_round_search_focus", "")
            query_requirements = state.get("query_requirements", {})
            search_history = state.get("search_history", [])

            # 提取 previous_queries 用于去重
            previous_queries = []
            for history_item in search_history:
                sub_questions = history_item.get("sub_questions", [])
                for sq in sub_questions:
                    tool_queries = sq.get("tool_queries", {})
                    for tool_name, query_value in tool_queries.items():
                        if query_value:
                            if isinstance(query_value, str):
                                previous_queries.append(query_value)
                            elif isinstance(query_value, list):
                                previous_queries.extend(query_value)

            standardized_input = None
            avoid_fingerprints = set()

        missing_aspects_json = json.dumps(missing_aspects, ensure_ascii=False, indent=2)
        query_requirements_json = json.dumps(query_requirements, ensure_ascii=False, indent=2)
        search_history_json = json.dumps(search_history, ensure_ascii=False, indent=2)
        previous_queries_json = json.dumps(previous_queries, ensure_ascii=False, indent=2)

    # Prompt build（暂时使用原有 prompt 格式，Step 2 修改）
    with ledger.timing_block("prompt_build_time"):
        prompt = FOLLOWUP_PLANNER_PROMPT.format(
            original_question=original_question,
            normalized_question=normalized_question,
            missing_aspects=missing_aspects_json,
            next_round_search_focus=next_round_search_focus,
            query_requirements=query_requirements_json,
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

        # 使用新解析函数标准化输出（按技术文档）
        if use_new_schema:
            active_plan = parse_followup_output(raw_output, state)
        else:
            # 兼容旧逻辑
            active_plan = raw_output
            active_plan.setdefault("round_id", next_round)
            active_plan.setdefault("plan_type", "followup")
            active_plan.setdefault("action", "search")

    # Query deduplication check（增强版，使用 query_fingerprints）
    with ledger.timing_block("dedup_check_time"):
        new_sub_questions = active_plan.get("sub_questions", [])
        normalized_previous = {normalize_query(q) for q in previous_queries}

        deduped_sub_questions = []
        for sq in new_sub_questions:
            tool_queries = sq.get("tool_queries", {})
            deduped_queries = {}
            has_new_query = False

            for tool_name, query_value in tool_queries.items():
                if query_value:
                    if isinstance(query_value, str):
                        fp = make_query_fingerprint(tool_name, query_value)
                        norm = normalize_query(query_value)

                        # 双重检查：使用 fingerprint 和 normalized
                        if fp not in avoid_fingerprints and norm not in normalized_previous:
                            deduped_queries[tool_name] = query_value
                            has_new_query = True
                        else:
                            deduped_queries[tool_name] = None
                    elif isinstance(query_value, list):
                        filtered = []
                        for q in query_value:
                            fp = make_query_fingerprint(tool_name, q)
                            norm = normalize_query(q)
                            if fp not in avoid_fingerprints and norm not in normalized_previous:
                                filtered.append(q)

                        if filtered:
                            deduped_queries[tool_name] = filtered
                            has_new_query = True
                        else:
                            deduped_queries[tool_name] = None
                else:
                    deduped_queries[tool_name] = query_value

            if has_new_query:
                sq["tool_queries"] = deduped_queries
                deduped_sub_questions.append(sq)

        # 如果所有 query 都被过滤，生成一个 fallback
        if not deduped_sub_questions:
            fallback_plan = fallback_followup_plan(state, next_round)
            deduped_sub_questions = fallback_plan.get("sub_questions", [])
            active_plan = parse_followup_output(fallback_plan, state) if use_new_schema else fallback_plan

            logger.warning(
                "Followup planner: all queries deduplicated or empty, using enhanced fallback for round %s",
                next_round
            )
        else:
            active_plan["sub_questions"] = deduped_sub_questions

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
        "use_new_schema": use_new_schema,
    })
    ledger.set_output_summary({
        "round_increment": next_round,
        "sub_questions_count": len(deduped_sub_questions),
        "llm_time": llm_elapsed
    })
    ledger.end_stage()

    # Trajectory record（旧格式，保留兼容）
    trajectory_record = {
        "stage": "followup_query_planner",
        "round_id": next_round,
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"query_plan": active_plan, "query_requirements": query_requirements},
        "observation": {
            "round_increment": next_round,
            "sub_questions_count": len(deduped_sub_questions),
            "llm_time": llm_elapsed,
            "deduplicated": len(new_sub_questions) - len(deduped_sub_questions)
        }
    }

    # Node trace（新格式，按技术文档）
    node_trace = {
        "node_name": "followup_planner",
        "round_id": next_round,
        "node_input": standardized_input or {
            "original_question": original_question,
            "normalized_question": normalized_question,
            "missing_aspects": missing_aspects,
            "next_round_search_focus": next_round_search_focus,
            "query_requirements": query_requirements,
            "search_history": search_history,
            "previous_queries": previous_queries,
            "round_info": {
                "next_round": next_round,
                "max_search_rounds": state.get("max_search_rounds", 3),
            },
        },
        "node_output": {
            "search_plan": active_plan,
            "round_id": active_plan.get("round_id"),
            "plan_type": active_plan.get("plan_type"),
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
            ) if use_new_schema else None,
        },
        "created_at": now_iso(),
    }

    # 返回结果：新增标准字段，兼容旧字段
    result = {
        "round_id": next_round,
        "active_plan": active_plan,  # 新增：标准字段
        "sub_questions": deduped_sub_questions,  # 兼容：派生自 active_plan
        "current_query_plan": active_plan,  # 兼容：派生自 active_plan
        "search_history": [active_plan],  # 兼容旧逻辑
        "round_plans": [summarize_plan(active_plan)],  # 新增：只返回新元素，reducer 会累积
        "node_traces": [node_trace],  # 新增：只返回新元素，reducer 会累积
        "trajectory": [trajectory_record],  # 兼容旧逻辑
    }

    return result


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
    """Build the canonical training-friendly trajectory from graph state.

    This is the single source for persisted/output trajectory. It avoids legacy
    multi-nesting and exposes node_traces for direct SFT sample extraction.
    """
    question_context = strip_nested_current_query_plan(state.get("question_context", {}) or {})
    active_plan = strip_nested_current_query_plan(state.get("active_plan", {}) or {})
    node_traces = state.get("node_traces", []) or []

    # Keep legacy grouped views for human debugging, derived only from node_traces.
    planner_traces = [t for t in node_traces if t.get("node_name") == "planner"]
    assessor_traces = [t for t in node_traces if t.get("node_name") == "evidence_assessor"]
    followup_traces = [t for t in node_traces if t.get("node_name") == "followup_planner"]

    planner_output = planner_traces[0].get("node_output", {}) if planner_traces else build_planner_output_for_trace(question_context, active_plan)
    planner_output = strip_nested_current_query_plan(planner_output)
    # Reattach current_query_plan as flat active_plan alias only.
    if planner_output:
        planner_output["current_query_plan"] = strip_nested_current_query_plan(planner_output.get("search_plan") or planner_output.get("current_query_plan") or active_plan)

    final_answer = final_answer or state.get("final_answer") or {
        "answer_outline": state.get("answer_outline", []),
        "evidence_pool": state.get("evidence_pool", []),
        "limitations": state.get("limitations") or state.get("missing_aspects", []),
        "normalized_question": state.get("normalized_question"),
        "question_type": state.get("question_type"),
    }

    return {
        "question_id": question_id or state.get("question_id") or uuid.uuid4().hex[:8],
        "question": state.get("question"),
        "original_question": question_context.get("original_question") or state.get("question"),
        "rewritten_question": state.get("question"),
        "question_type": state.get("question_type") or question_context.get("question_type"),
        "question_context": question_context,
        "active_plan": active_plan,
        "round_plans": state.get("round_plans", []) or [],
        "search_history_summary": state.get("search_history_summary", []) or [],
        "evidence_pool": state.get("evidence_pool", []) or [],
        "coverage_state": state.get("coverage_state", {}) or {},
        "last_assessment": state.get("last_assessment", {}) or {},
        "node_traces": node_traces,
        "planner": {
            "input": planner_traces[0].get("node_input", {}) if planner_traces else {},
            "output": planner_output,
        },
        "evidence_assessor": [
            {
                "round_id": t.get("round_id"),
                "input": t.get("node_input", {}),
                "output": t.get("node_output", {}),
                "state_delta": t.get("state_delta", {}),
                "quality_flags": t.get("quality_flags", {}),
            }
            for t in assessor_traces
        ],
        "followup_planner": [
            {
                "round_id": t.get("round_id"),
                "input": t.get("node_input", {}),
                "output": t.get("node_output", {}),
                "state_delta": t.get("state_delta", {}),
                "quality_flags": t.get("quality_flags", {}),
            }
            for t in followup_traces
        ],
        "final_answer": final_answer,
        "total_rounds": state.get("round_id"),
        "status": state.get("status", "success"),
        "legacy_rounds": state.get("trajectory", []) or [],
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

    # Input preparation (真实计时)
    with ledger.timing_block("input_prepare_time"):
        final_answer = {
            "answer_outline": state.get("answer_outline", []),
            "evidence_pool": state.get("evidence_pool", []),
            "limitations": state.get("missing_aspects", []),
            "normalized_question": state.get("normalized_question"),
            "question_type": state.get("question_type")
        }

    # Trajectory save (真实计时)
    with ledger.timing_block("trajectory_save_time"):
        if save_trajectory:
            trajectory_dir = Path(agent_cfg.get("agent", {}).get("trajectory_dir", "outputs/finance_trajectories"))
            trajectory_dir.mkdir(parents=True, exist_ok=True)
            trajectory_file = trajectory_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.json"

            # 构建标准化 trajectory。旧 rounds 只作为 legacy_rounds 保留，主结构从 node_traces/state 派生。
            trajectory_data = build_standardized_trajectory(
                state={**state, "status": "success"},
                final_answer=final_answer,
            )

            trajectory_file.write_text(json.dumps(trajectory_data, ensure_ascii=False, indent=2))

    # Logging (真实计时)
    with ledger.timing_block("logging_time"):
        logger.info(f"Answer generated: outline_length={len(state.get('answer_outline', []))}")

    ledger.set_output_summary({"answer_outline_length": len(state.get("answer_outline", []))})
    ledger.end_stage()

    # Trajectory record（旧格式，保留兼容）
    trajectory_record = {
        "stage": "answer",
        "round_id": state.get("round_id"),
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"final_answer_generated": True},
        "observation": {"answer_outline_length": len(state.get("answer_outline", []))}
    }

    # Node trace（新格式，按技术文档）
    node_trace = {
        "node_name": "answer",
        "round_id": state.get("round_id", 1),
        "node_input": {
            "answer_outline": state.get("answer_outline", []),
            "evidence_pool_count": len(state.get("evidence_pool", [])),
            "missing_aspects_count": len(state.get("missing_aspects", [])),
        },
        "node_output": {
            "final_answer": final_answer,
        },
        "state_delta": {
            "final_answer": final_answer,
        },
        "quality_flags": {
            "evidence_pool_count": len(state.get("evidence_pool", [])),
            "limitations_count": len(state.get("missing_aspects", [])),
        },
        "created_at": now_iso(),
    }

    # 重新保存一次包含 answer node_trace 的标准 trajectory（如果启用保存）。
    standardized_trajectory = build_standardized_trajectory(
        state={
            **state,
            "status": "success",
            "final_answer": final_answer,
            "node_traces": (state.get("node_traces", []) or []) + [node_trace],
            "trajectory": (state.get("trajectory", []) or []) + [trajectory_record],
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
        "standardized_trajectory": standardized_trajectory,
        "node_traces": [node_trace],  # 新增：node_traces
        "trajectory": [trajectory_record]  # 兼容旧逻辑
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
    builder.add_edge("followup_query_planner_node", "search_node")  # followup -> search (下一轮)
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

        initial_state = {"question": question}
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