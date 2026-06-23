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
    ANSWER_GENERATOR_PROMPT,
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
            "sub_questions": []
        }


def parse_answer_response(raw_response: str, evidence_pool: List[Dict[str, Any]]) -> tuple:
    """Multi-level answer parser: direct JSON → code block → embedded JSON → plain text.

    Returns (answer_dict, parse_mode).

    硬性规则：只要模型返回非空内容，就不能使用固定 fallback 覆盖原始回答。
    """
    text = raw_response.strip() if raw_response else ""

    # Level 1: direct JSON
    try:
        result = json.loads(text)
        if isinstance(result, dict) and result.get("answer"):
            return result, "direct_json"
    except json.JSONDecodeError:
        pass

    # Level 2: JSON code block
    if "```json" in text:
        start = text.find("```json") + 7
        end = text.find("```", start)
        if end > start:
            try:
                result = json.loads(text[start:end].strip())
                if isinstance(result, dict) and result.get("answer"):
                    return result, "json_code_block"
            except json.JSONDecodeError:
                pass
    if "```" in text:
        start = text.find("```") + 3
        end = text.find("```", start)
        if end > start:
            try:
                result = json.loads(text[start:end].strip())
                if isinstance(result, dict) and result.get("answer"):
                    return result, "json_code_block"
            except json.JSONDecodeError:
                pass

    # Level 3: embedded JSON object
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        try:
            result = json.loads(text[brace_start:brace_end + 1])
            if isinstance(result, dict) and result.get("answer"):
                return result, "embedded_json"
        except json.JSONDecodeError:
            pass

    # Level 4: plain text fallback — non-empty response becomes the answer
    if text:
        return {
            "answer": text,
            "used_evidence_ids": [],
            "limitations": ["结构化解析失败，当前展示模型原始回答"],
        }, "plain_text"

    # Level 5: truly empty
    return {
        "answer": "当前未能生成有效答案。",
        "used_evidence_ids": [],
        "limitations": ["答案模型返回为空"],
    }, "failed"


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
            "stop_reason": "max_round_forced",
            "selected": [],
            "retained_evidence_ids": [],
            "coverage": [],
            "missing": ["证据评估结果解析失败"],
        }

    return {
        "action": "search",
        "selected": [],
        "retained_evidence_ids": [],
        "coverage": [],
        "missing": ["当前证据评估失败，尚未形成可验证的核心证据闭环"],
    }


def fallback_followup_plan(state: FinanceAgentState, next_round: int) -> Dict[str, Any]:
    """Fallback for Follow-up Query Planner when JSON parsing fails or all queries are deduplicated.

    重构：直接使用 missing_aspects（结构化 dict）构造 keyword_query + semantic_query。
    """
    original_question = state.get("question", "")
    last_assessment = state.get("last_assessment", {})
    missing_aspects = last_assessment.get("missing_aspects", []) or state.get("coverage_state", {}).get("missing_aspects", []) or []

    # Extract descriptions from structured missing_aspects
    descriptions = []
    for m in missing_aspects:
        if isinstance(m, dict):
            desc = m.get("description", "")
            if desc:
                descriptions.append(desc)
        elif isinstance(m, str):
            descriptions.append(m)

    # 构建补搜焦点
    focus = "；".join(descriptions) if descriptions else original_question

    # 关键词：从 descriptions 提取
    keyword = " ".join(descriptions[:3]).strip()[:100] if descriptions else original_question[:100]
    if not keyword:
        keyword = original_question[:100]

    # 语义 query
    semantic = focus[:200] if focus else original_question[:200]

    return {
        "sub_questions": [
            {
                "sub_question_id": f"SQ_next_{next_round}_fallback",
                "sub_question": focus,
                "reason": "Follow-up Planner 输出为空或 query 全部重复，使用 missing_aspects 构造兜底补搜问题。",
                "keyword_query": keyword,
                "semantic_query": semantic,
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
        "partial": "partially_covered",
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
        "missing_aspects": coverage_state.get("missing_aspects", []) or [],
        "active_sub_question_ids": coverage_state.get("active_sub_question_ids", []) or [],
    }


def normalize_assessor_output(assessment: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize Evidence Assessor LLM output to internal processing format.

    Handles both old format (missing: [str]) and new format (missing_aspects: [{...}]).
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
                        "evidence_quality": [],
                        "evidence_roles": [],
                        "reasons": [],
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
                    if status == "partial":
                        status = "partially_covered"
                    elif status == "not_covered":
                        status = "uncovered"
                    by_sub_question.append({
                        "sub_question_id": c.get("sub_question_id"),
                        "status": status,
                        "priority": c.get("priority", "core"),
                        "reason": c.get("status", ""),
                        "missing_entities": c.get("missing_entities", []),
                    })
            result["coverage_update"] = {"by_sub_question": by_sub_question}

    # Map missing_aspects (structured) or missing (legacy string list) → missing_aspects
    if "missing_aspects" not in result:
        raw_missing = assessment.get("missing_aspects") or assessment.get("missing") or []
        if isinstance(raw_missing, list):
            structured = []
            for m in raw_missing:
                if isinstance(m, dict):
                    structured.append({
                        "sub_question_id": m.get("sub_question_id", ""),
                        "description": m.get("description", ""),
                        "priority": m.get("priority", "core"),
                        "coverage_status": m.get("coverage_status", "partial"),
                    })
                elif isinstance(m, str):
                    structured.append({
                        "sub_question_id": "",
                        "description": m,
                        "priority": "core",
                        "coverage_status": "partial",
                    })
            result["missing_aspects"] = structured
        else:
            result["missing_aspects"] = []

    # Map retained_evidence_ids (passed through)
    return result


def finalize_evidence_assessment(
    assessment: Dict[str, Any],
    current_coverage: List[Dict[str, Any]],
    sub_questions: List[Dict[str, Any]],
    current_round: int,
    max_search_rounds: int,
    force_answer_on_max_round: bool,
    last_round_new_evidence_count: int = 0,
    last_round_coverage_changed: bool = False,
) -> Dict[str, Any]:
    """Normalize the assessor decision and enforce consistent routing semantics.

    Returns action, stop_reason, missing_aspects (structured), coverage, etc.
    Stop reasons: core_covered / non_core_missing / data_unavailable / no_increment / max_round_forced.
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
    missing_aspects = assessment.get("missing_aspects") or []
    # Normalize to structured list
    if isinstance(missing_aspects, list) and missing_aspects and isinstance(missing_aspects[0], str):
        missing_aspects = [
            {"sub_question_id": "", "description": str(m), "priority": "core", "coverage_status": "partial"}
            for m in missing_aspects
        ]
    contradictions = (
        assessment.get("contradictions")
        or coverage_update.get("contradictions")
        or []
    )
    limitations = assessment.get("limitations") or []

    covered_aspects = dedup_list([str(x) for x in ensure_list(covered_aspects) if x])
    contradictions = dedup_list([str(x) for x in ensure_list(contradictions) if x])
    limitations = dedup_list([str(x) for x in ensure_list(limitations) if x])

    # Check priority of missing aspects
    core_missing = [m for m in missing_aspects if isinstance(m, dict) and m.get("priority") == "core"]
    optional_missing = [m for m in missing_aspects if isinstance(m, dict) and m.get("priority") == "optional"]

    # Maximum round is a hard routing constraint
    if force_answer_on_max_round and current_round >= max_search_rounds:
        action = "answer"
        if core_missing or contradictions:
            stop_reason = "max_round_forced"
        else:
            stop_reason = "core_covered"
    elif action == "answer":
        if core_missing:
            # Answer with core missing → should search (unless data unavailable)
            action = "search"
            stop_reason = None
        elif optional_missing:
            stop_reason = "non_core_missing"
        else:
            stop_reason = "core_covered"
    elif action == "search":
        if not core_missing:
            # No core missing but want to search → check for no_increment
            if last_round_new_evidence_count == 0 and not last_round_coverage_changed:
                action = "answer"
                stop_reason = "no_increment"
            elif optional_missing:
                action = "answer"
                stop_reason = "non_core_missing"
            else:
                action = "answer"
                stop_reason = "core_covered"
        else:
            stop_reason = None

    # Only core missing_aspects are passed to Follow-up Planner
    if action == "search" and not core_missing:
        action = "answer"
        stop_reason = stop_reason or "core_covered"

    if action == "answer":
        missing_aspects = optional_missing  # Keep only optional for limitations

    return {
        "action": action,
        "stop_reason": stop_reason,
        "missing_aspects": core_missing if action == "search" else missing_aspects,
        "limitations": limitations,
    }


def determine_period_status(current_date_str: str, period_start: str, period_end: str) -> str:
    """Determine if a time period is completed, ongoing, or future.

    Returns: completed / ongoing / future / not_applicable
    """
    if not period_start or not period_end:
        return "not_applicable"
    try:
        from datetime import datetime as dt
        current = dt.strptime(current_date_str.replace("年", "-").replace("月", "-").replace("日", ""), "%Y-%m-%d")
        start = dt.strptime(period_start, "%Y-%m-%d")
        end = dt.strptime(period_end, "%Y-%m-%d")
        if current < start:
            return "future"
        if current < end:
            return "ongoing"
        return "completed"
    except Exception:
        return "not_applicable"


def decide_next_action(
    state: Dict[str, Any],
    assessment: Dict[str, Any],
) -> tuple:
    """Deterministic stop gate between Evidence Assessor and Follow-up Planner.

    Returns (action, stop_reason).
    """
    round_id = state.get("round_id", 1)
    max_rounds = state.get("max_search_rounds", 3)

    if round_id >= max_rounds:
        return "answer", "max_round_forced"

    # Check if all core sub_questions are covered
    coverage_state = state.get("coverage_state", {})
    initial_sub_questions = state.get("initial_sub_questions", [])
    core_sq_ids = {sq["sub_question_id"] for sq in initial_sub_questions if sq.get("priority") == "core"}
    by_subq = coverage_state.get("by_sub_question", {}) or {}

    all_core_covered = all(
        by_subq.get(sqid, {}).get("status") in ("covered", "resolved")
        for sqid in core_sq_ids
    ) if core_sq_ids else False

    if all_core_covered:
        return "answer", "core_covered"

    # Check missing_aspects priority
    missing = assessment.get("missing_aspects", [])
    core_missing = [m for m in missing if isinstance(m, dict) and m.get("priority") == "core"]
    if not core_missing:
        return "answer", "non_core_missing"

    # Check no_increment
    last_new_evidence = state.get("last_round_new_evidence_count", 0)
    last_coverage_changed = state.get("last_round_coverage_changed", False)
    if last_new_evidence == 0 and not last_coverage_changed:
        return "answer", "no_increment"

    return "search", None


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


def expand_queries_to_tool_queries(keyword_query: Optional[str], semantic_query: Optional[str]) -> Dict[str, Any]:
    """Expand keyword_query and semantic_query to all 7 tool_queries.

    关键词 query 分发到 3 个关键词工具：report_keyword, news_keyword, indicator_keyword
    语义 query 分发到 4 个语义工具：report_semantic, news_semantic, meeting_semantic, announcement_semantic

    Args:
        keyword_query: 关键词检索 query（简短、专业、关键词密集）
        semantic_query: 语义检索 query（自然语言短句）

    Returns:
        tool_queries dict with all 7 tools populated
    """
    keyword_query = (keyword_query or "").strip()
    semantic_query = (semantic_query or "").strip()

    # 关键词工具：使用 keyword_query，如果为空则 fallback 到 semantic_query
    kw = keyword_query if keyword_query else semantic_query

    # 语义工具：使用 semantic_query，如果为空则 fallback 到 keyword_query
    sem = semantic_query if semantic_query else keyword_query

    tool_queries = {
        "report_keyword": kw if kw else None,
        "news_keyword": kw if kw else None,
        "indicator_keyword": kw if kw else None,
        "report_semantic": [sem] if sem else None,
        "news_semantic": [sem] if sem else None,
        "meeting_semantic": [sem] if sem else None,
        "announcement_semantic": [sem] if sem else None,
    }

    return normalize_tool_queries(tool_queries)


def convert_queries_to_tool_queries(sub_questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert sub_question queries to legacy tool_queries dict format.

    Supports three formats (in priority order):
    1. Already has tool_queries with actual values → keep as-is
    2. New format: keyword_query + semantic_query → expand to all 7 tools
    3. Old format: queries: [{tool, entity, query}, ...] → convert to tool_queries dict
    """
    converted = []
    for sq in sub_questions or []:
        if not isinstance(sq, dict):
            continue
        sq_copy = dict(sq)
        # If already has tool_queries with actual values, keep as-is
        if "tool_queries" in sq_copy and any(v for v in sq_copy["tool_queries"].values() if v):
            converted.append(sq_copy)
            continue

        # New format: keyword_query + semantic_query → expand to all 7 tools
        keyword_query = sq_copy.pop("keyword_query", None)
        semantic_query = sq_copy.pop("semantic_query", None)
        if keyword_query or semantic_query:
            sq_copy["tool_queries"] = expand_queries_to_tool_queries(keyword_query, semantic_query)
            converted.append(sq_copy)
            continue

        # Old format: queries list → tool_queries dict
        queries = sq_copy.pop("queries", []) or []
        if not queries:
            converted.append(sq_copy)
            continue
        tool_queries = {
            "report_keyword": None, "news_keyword": None, "indicator_keyword": None,
            "report_semantic": None, "news_semantic": None, "meeting_semantic": None,
            "announcement_semantic": None,
        }
        for q in queries:
            if not isinstance(q, dict):
                continue
            tool = q.get("tool", "")
            query = q.get("query", "")
            if not tool or not query:
                continue
            if tool in tool_queries:
                if tool_queries[tool] is None:
                    tool_queries[tool] = query
                elif isinstance(tool_queries[tool], list):
                    tool_queries[tool].append(query)
                else:
                    tool_queries[tool] = [tool_queries[tool], query]
        sq_copy["tool_queries"] = normalize_tool_queries(tool_queries)
        converted.append(sq_copy)
    return converted


def normalize_sub_questions(sub_questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize sub_question structure.

    确保 sub_question_id 和 question 字段统一。
    LLM 输出可能是 id/question 或 sub_question_id/sub_question。
    """
    normalized = []
    for idx, sq in enumerate(sub_questions or []):
        if not isinstance(sq, dict):
            continue
        sq_copy = sq.copy()
        # Canonical ID: sub_question_id > id > default
        sq_copy["sub_question_id"] = sq_copy.get("sub_question_id") or sq_copy.get("id") or f"SQ{idx + 1}"
        # Canonical question: question > sub_question > ""
        sq_copy["sub_question"] = sq_copy.get("question") or sq_copy.get("sub_question") or ""
        sq_copy["priority"] = sq_copy.get("priority", "core")
        if sq_copy["priority"] not in {"core", "optional"}:
            sq_copy["priority"] = "core"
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
            "question_type": payload.get("question_type") or raw.get("question_type"),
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

    question_type = qc.get("question_type") or "unknown"
    question_context = strip_nested_current_query_plan({
        "original_question": question,
        "question_type": question_type,
        "entities": qc.get("entities") or [],
        "time_scope": qc.get("time_scope") or "",
        "current_date": current_date,
    })

    sub_questions = normalize_sub_questions(sp.get("sub_questions", []))
    # 保存初始子问题（含 priority），整个任务中 ID 不变
    initial_sub_questions = [
        {
            "sub_question_id": sq.get("sub_question_id"),
            "question": sq.get("sub_question") or sq.get("question", ""),
            "priority": sq.get("priority", "core"),
            "keyword_query": sq.get("keyword_query", ""),
            "semantic_query": sq.get("semantic_query", ""),
            "target_entities": sq.get("target_entities") or [],
        }
        for sq in sub_questions
    ]
    # Engineering fallback: extract entities from question if missing
    for sq in initial_sub_questions:
        if not sq["target_entities"]:
            entities = extract_entities_from_question(question)
            if entities:
                sq["target_entities"] = entities
    # Sync target_entities to question_context.entities (deduplicated)
    all_target_entities = []
    for sq in initial_sub_questions:
        for e in (sq.get("target_entities") or []):
            if e not in all_target_entities:
                all_target_entities.append(e)
    if all_target_entities:
        question_context["entities"] = all_target_entities
    # 将新 queries 格式转换为 tool_queries 格式（SearchEnv 需要）
    sub_questions = convert_queries_to_tool_queries(sub_questions)
    # 简化 active_plan.sub_questions：删除 priority（已在 initial_sub_questions 中）
    for sq in sub_questions:
        sq.pop("priority", None)
        sq.pop("keyword_query", None)
        sq.pop("semantic_query", None)
    active_plan = strip_nested_current_query_plan({
        "round_id": sp.get("round_id", 1),
        "plan_type": sp.get("plan_type", "initial"),
        "action": sp.get("action", action),
        "decomposition_needed": sp.get("decomposition_needed", bool(sub_questions)),
        "sub_questions": sub_questions,
        "global_constraints": sp.get("global_constraints", {}),
    })

    return {
        "question_context": question_context,
        "active_plan": active_plan,
        "initial_sub_questions": initial_sub_questions,
    }


def summarize_plan(active_plan: Dict[str, Any], logical_queries: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Generate round_plans summary entry from active_plan."""
    fingerprints = []
    if logical_queries:
        fingerprints = [
            q.get("semantic_fingerprint", "")
            for q in logical_queries
            if q.get("semantic_fingerprint")
        ]
    return {
        "round_id": active_plan.get("round_id"),
        "plan_type": active_plan.get("plan_type"),
        "sub_question_ids": [sq.get("sub_question_id") for sq in active_plan.get("sub_questions", [])],
        "query_fingerprints": fingerprints,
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


def build_initial_planner_input(state: Dict[str, Any]) -> Dict[str, Any]:
    """Build minimal input for Initial Planner.

    按技术文档：Initial Planner 只需要 question + current_date。
    """
    current_date = datetime.now().strftime("%Y年%m月%d日")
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

    missing = state.get("last_assessment", {}).get("missing_aspects")
    if missing:
        result["missing"] = missing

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
            source_tool = source_item.get("source_tool", "unknown")
            _title = extract_title(source_item)
            source_type = get_source_type(source_tool, metadata, title=_title)
            evidence = {
                "evidence_id": evidence_id,
                "round_id": state.get("round_id", 1),
                "sub_question_id": sub_question_id,
                "source_tool": source_tool,
                "source_type": source_type,
                "authority_level": get_authority_level(source_type),
                "chunk_quality": judge_chunk_quality(source_item),
                "doc_id": source_item.get("doc_id"),
                "title": _title,
                "source": source_item.get("source"),
                "publish_time": source_item.get("publish_time"),
                "content": extract_clean_content(content)[:max_content_chars],
                "rerank_score": source_item.get("rerank_score"),
                "parent_document_id": build_parent_dedup_key(source_item),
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
            "missing_aspects": [],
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
    # missing_aspects 是当前仍未解决的核心缺口，因此按本轮结果替换。
    coverage_state["missing_aspects"] = coverage_update.get("missing_aspects", []) or []


def make_query_fingerprint(source_tool: str, query: str) -> str:
    """Generate query fingerprint for deduplication."""
    normalized = normalize_query(query)
    return f"{source_tool}:{normalized}"


def compute_result_stats(raw_results: Dict[str, List], reranked_results: Dict[str, List]) -> Dict[str, Any]:
    """Compute search result statistics with correct rerank counting.

    Raw results contain ALL documents submitted to rerank (input).
    Reranked results contain only top-k output.

    rerank_input_count: total documents submitted to rerank
    rerank_scored_count: documents that received a score (= input - errors, since all get scored)
    rerank_error_count: documents with rerank errors
    rerank_output_count: documents in top-k after rerank
    dropped_after_topk_count: scored documents that didn't make top-k
    """
    total_input = sum(len(docs) for docs in raw_results.values())
    total_output = sum(len(docs) for docs in reranked_results.values())

    # Count errors from reranked output (errors propagate to output)
    errors = 0
    top_score = None
    for docs in reranked_results.values():
        for doc in docs:
            if doc.get("rerank_error"):
                errors += 1
            elif doc.get("rerank_score") is not None:
                if top_score is None or doc["rerank_score"] > top_score:
                    top_score = doc["rerank_score"]

    # All non-error docs are scored (rerank scores all input, we only keep top_k)
    scored = total_input - errors

    return {
        "rerank_input_count": total_input,
        "rerank_scored_count": scored,
        "rerank_error_count": errors,
        "rerank_output_count": total_output,
        "dropped_after_topk_count": max(0, scored - total_output),
        "failed_batch_count": 0,
        "top_score": top_score,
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

    重构说明：Follow-up Planner 直接使用 missing_aspects 生成补搜 query，
    不再需要 query_requirements 和 next_round_search_focus 中间字段。
    """
    last_assessment = state.get("last_assessment", {})
    coverage_state = state.get("coverage_state", {})

    # 优先从 last_assessment 获取 missing_aspects
    missing_aspects = last_assessment.get("missing_aspects", [])

    # 如果为空，从 coverage_state 获取
    if not missing_aspects:
        missing_aspects = coverage_state.get("missing_aspects", [])

    if not missing_aspects:
        logger.warning(
            "Follow-up Planner input: missing_aspects is empty despite action=search."
        )

    return {
        "question_context": state.get("question_context", {}),
        "last_assessment": {
            "missing_aspects": missing_aspects,
        },
        "search_history_summary": state.get("search_history_summary", []),
        "query_overlap_hints": build_query_overlap_hints(state),
        "round_info": {
            "next_round": state.get("round_id", 1) + 1,
            "max_search_rounds": state.get("max_search_rounds", 3),
        },
    }


def parse_search_tasks(search_tasks: List[Dict[str, Any]], state: Dict[str, Any]) -> Dict[str, Any]:
    """Convert search_tasks to active_plan format for SearchEnv.

    search_tasks: [{sub_question_id, target_missing, strategy, keyword_query, semantic_query}]
    → active_plan with sub_questions containing keyword/semantic queries
    """
    next_round = state.get("round_id", 1) + 1
    initial_sub_questions = state.get("initial_sub_questions", [])
    valid_sq_ids = {sq.get("sub_question_id") for sq in initial_sub_questions}

    sub_questions = []
    for task in search_tasks or []:
        if not isinstance(task, dict):
            continue
        sqid = task.get("sub_question_id", "")
        if sqid not in valid_sq_ids:
            logger.warning(f"Follow-up search_task has invalid sub_question_id={sqid}, skipping")
            continue

        sub_questions.append({
            "sub_question_id": sqid,
            "sub_question": task.get("target_missing", ""),
            "keyword_query": task.get("keyword_query", ""),
            "semantic_query": task.get("semantic_query", ""),
            "target_missing": task.get("target_missing", ""),
            "strategy": task.get("strategy", ""),
        })

    return {
        "round_id": next_round,
        "plan_type": "followup",
        "action": "search",
        "sub_questions": sub_questions,
        "global_constraints": {},
    }


def parse_followup_output(raw: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    """Parse Follow-up Planner output into active_plan.

    Supports both new format (search_tasks) and legacy format (sub_questions).
    """
    raw = raw if isinstance(raw, dict) else {}

    # New format: search_tasks
    if "search_tasks" in raw:
        return parse_search_tasks(raw.get("search_tasks", []), state)

    # Legacy format: sub_questions or search_plan wrapper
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
            "chunk_quality": judge_chunk_quality(d),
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
        parsed = parse_planner_output(raw_output, state["question"], current_date)
        question_context = parsed["question_context"]
        active_plan = parsed["active_plan"]
        initial_sub_questions = parsed.get("initial_sub_questions", [])

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Planner completed: llm_time={llm_elapsed:.2f}s")

    ledger.set_api_time(llm_elapsed)
    ledger.set_input_summary({"question_length": len(state["question"])})
    ledger.set_output_summary({
        "question_type": question_context.get("question_type"),
        "sub_questions_count": len(active_plan.get("sub_questions", []))
    })
    ledger.end_stage()

    # Node trace（新格式，按技术文档）
    node_trace = {
        "node_name": "planner",
        "round_id": 0,
        "node_input": planner_input,
        "node_output": {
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
    max_search_rounds = agent_cfg.get("agent", {}).get("max_search_rounds", 3)

    # 返回结果：只保留标准字段
    # Backfill logical_queries from initial sub_questions
    logical_queries = []
    for sq in initial_sub_questions:
        if sq.get("keyword_query"):
            logical_queries.append({
                "round_id": 1,  # 业务 query 属于第一轮搜索
                "sub_question_id": sq["sub_question_id"],
                "query_type": "keyword",
                "query": sq["keyword_query"],
                "semantic_fingerprint": build_semantic_fingerprint(sq["keyword_query"]),
                "created_by": "planner",
            })
        if sq.get("semantic_query"):
            logical_queries.append({
                "round_id": 1,
                "sub_question_id": sq["sub_question_id"],
                "query_type": "semantic",
                "query": sq["semantic_query"],
                "semantic_fingerprint": build_semantic_fingerprint(sq["semantic_query"]),
                "created_by": "planner",
            })

    return {
        # 标准字段
        "question_context": question_context,
        "active_plan": active_plan,
        "initial_sub_questions": initial_sub_questions,
        "logical_queries": logical_queries,
        "logical_queries": logical_queries,
        "round_plans": [summarize_plan(active_plan, logical_queries)],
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
        sub_questions = convert_queries_to_tool_queries(sub_questions)
        active_plan = {**active_plan, "sub_questions": sub_questions}

        top_k_per_tool = agent_cfg.get("agent", {}).get("search_top_k_per_tool", 5)

    if search_env is None or not sub_questions:
        ledger.end_stage(status="error")
        error_trace = {
            "node_name": "search",
            "round_id": state["round_id"],
            "node_input": {"active_plan": active_plan},
            "node_output": {"error": "search_env is None or no sub_questions"},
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

    # Result normalization and tool_executions backfill
    with ledger.timing_block("result_normalize_time"):
        raw_results_dump = {
            k: [doc.model_dump() if hasattr(doc, "model_dump") else doc for doc in v]
            for k, v in raw_results.items()
        }
        total_count = sum(len(v) for v in raw_results.values())

        # Backfill tool_executions
        tool_executions = []
        round_id = state.get("round_id", 1)
        for sq in sub_questions:
            sqid = sq.get("sub_question_id")
            tq = sq.get("tool_queries", {})
            query_type_map = {
                "report_keyword": "keyword", "news_keyword": "keyword", "indicator_keyword": "keyword",
                "report_semantic": "semantic", "news_semantic": "semantic",
                "meeting_semantic": "semantic", "announcement_semantic": "semantic",
            }
            for tool_name, query_value in tq.items():
                if not query_value:
                    continue
                queries = query_value if isinstance(query_value, list) else [query_value]
                for q in queries:
                    if not q:
                        continue
                    results_for_tool = raw_results_dump.get(sqid, [])
                    tool_results = [r for r in results_for_tool if r.get("source_tool") == tool_name]
                    tool_executions.append({
                        "round_id": round_id,
                        "sub_question_id": sqid,
                        "query_type": query_type_map.get(tool_name, "unknown"),
                        "source_tool": tool_name,
                        "query": q,
                        "semantic_fingerprint": build_semantic_fingerprint(q),
                        "execution_fingerprint": build_execution_fingerprint(tool_name, q),
                        "status": "success" if tool_results else "no_results",
                        "result_count": len(tool_results),
                    })

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Search completed: {total_count} results, elapsed={search_elapsed:.2f}s")

    ledger.set_api_time(search_elapsed)
    ledger.set_input_summary({"sub_questions_count": len(sub_questions)})
    ledger.set_output_summary({"raw_results_count": total_count})
    ledger.end_stage()

    # Node trace（新格式，按技术文档）
    node_trace = {
        "node_name": "search",
        "round_id": state.get("round_id", 1),
        "node_input": {
            "active_plan": compact_active_plan_for_assessor(active_plan),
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
            "sub_questions_count": len(sub_questions),
            "total_results": total_count,
            "concurrent": search_env.concurrent,
        },
        "created_at": now_iso(),
    }

    # 返回结果
    result = {
        "raw_results_by_round": [raw_results_dump],
        "tool_executions": tool_executions,
        "node_traces": [node_trace],
    }

    # 生成 search_history_summary（待 rerank_node 和 Evidence Assessor 补充）
    round_summary = summarize_search_round(
        round_id=active_plan.get("round_id", state.get("round_id", 1)),
        active_plan=active_plan,
        raw_results=raw_results_dump,
        reranked_results={},  # 空，待 rerank_node 补充
    )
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
    # Request more docs for dedup fill (dedup may remove duplicates)
    rerank_input_top_k = top_k * 3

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
                top_k=rerank_input_top_k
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

    # Result collection + dedup (before top-k, fill from candidates)
    with ledger.timing_block("result_collect_time"):
        question_type = (state.get("question_context", {}) or {}).get("question_type", "unknown")
        reranked = {}
        api_timings = []
        total_reranked = 0
        dedup_stats = {"duplicate_doc_id_removed": 0, "duplicate_content_removed": 0, "parent_limit_removed": 0, "input_count": 0, "output_count": 0}

        for sub_question_id, ranked_docs, timing_info in results:
            input_count = len(ranked_docs)
            dedup_stats["input_count"] += input_count

            # Step 1: doc_id dedup
            seen_doc_ids = {}
            deduped = []
            for doc in ranked_docs:
                doc_id = str(doc.get("doc_id", ""))
                if not doc_id:
                    deduped.append(doc)
                    continue
                if doc_id in seen_doc_ids:
                    existing = seen_doc_ids[doc_id]
                    if (doc.get("rerank_score") or 0) > (existing.get("rerank_score") or 0):
                        deduped[deduped.index(existing)] = doc
                        seen_doc_ids[doc_id] = doc
                    dedup_stats["duplicate_doc_id_removed"] += 1
                else:
                    seen_doc_ids[doc_id] = doc
                    deduped.append(doc)

            # Step 2: content hash dedup
            seen_hashes = {}
            content_deduped = []
            for doc in deduped:
                content = str(doc.get("content", ""))[:500]
                ch = hash(content) if content else id(doc)
                if ch in seen_hashes:
                    dedup_stats["duplicate_content_removed"] += 1
                    continue
                seen_hashes[ch] = True
                content_deduped.append(doc)

            # Step 3: parent document quota
            parent_counts = {}
            quotaed = []
            for doc in content_deduped:
                parent_key = build_parent_dedup_key(doc) or str(doc.get("doc_id", ""))
                limit = 3 if question_type == "report_analysis" else (1 if question_type == "concept_analysis" else 2)
                count = parent_counts.get(parent_key, 0)
                if count >= limit:
                    dedup_stats["parent_limit_removed"] += 1
                    continue
                parent_counts[parent_key] = count + 1
                quotaed.append(doc)

            # Step 3: sort by rerank_score after dedup, then take top_k
            quotaed.sort(key=lambda x: x.get("rerank_score", float("-inf")), reverse=True)
            reranked[sub_question_id] = quotaed[:top_k]
            total_reranked += len(reranked[sub_question_id])

        dedup_stats["output_count"] = total_reranked

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Rerank completed: {len(reranked)} sub_questions, elapsed={rerank_elapsed:.2f}s")

    ledger.set_api_time(sum(t.get("api_time", 0) for t in api_timings))
    ledger.set_input_summary({"sub_questions_count": len(sub_questions)})
    ledger.set_output_summary({"reranked_results_count": total_reranked})
    ledger.end_stage()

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
            "dedup_stats": dedup_stats,
        },
        "created_at": now_iso(),
    }

    # 返回结果
    result = {
        "reranked_results_by_round": [reranked],
        "node_traces": [node_trace],
    }

    # 更新 search_history_summary（补充 result_stats + dedup_stats）
    if state.get("search_history_summary"):
        search_history_summary = state.get("search_history_summary", [])
        if search_history_summary:
            last_summary = search_history_summary[-1]
            result_stats = compute_result_stats(raw_results_dump, reranked)
            last_summary["result_stats"] = result_stats
            last_summary["dedup_stats"] = dedup_stats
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
    5. 如果不足，输出 missing_aspects（由 Follow-up Planner 直接使用）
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

    # Prompt build
    with ledger.timing_block("prompt_build_time"):
        prompt = EVIDENCE_ASSESSOR_PROMPT.format(
            original_question=state["question"],
            normalized_question=normalized_question,
            sub_questions=sub_questions_json,
            reranked_results=reranked_json,
            evidence_pool=evidence_pool_json,
            coverage_state=coverage_state_json,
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
        # 将新 Prompt 输出格式映射到内部处理格式
        assessment = normalize_assessor_output(assessment)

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
                source_tool = doc.get("source_tool", "unknown")
                _title = extract_title(doc)
                source_type = get_source_type(source_tool, metadata, title=_title)
                evidence = {
                    "evidence_id": evidence_id,
                    "round_id": state.get("round_id", 1),
                    "sub_question_id": sub_question_id,
                    "document_index": doc_idx,
                    "source_doc_id": doc.get("doc_id", f"doc_{doc_idx}"),
                    "source_tool": source_tool,
                    "source_type": source_type,
                    "authority_level": get_authority_level(source_type),
                    "chunk_quality": judge_chunk_quality(doc),
                    "rerank_score": doc.get("rerank_score"),
                    "title": _title,
                    "content": extract_clean_content(doc.get("content", ""))[:500],
                    "content_preview": extract_clean_content(doc.get("content", ""))[:500],
                    "reason_to_keep": reason,
                    "publish_time": doc.get("publish_time") or metadata.get("publish_time") or metadata.get("pubTs"),
                    "url": doc.get("url"),
                    "parent_document_id": build_parent_dedup_key(doc),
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
        # 只保留非空字段，删除长期为空的 evidence_quality / evidence_roles / reasons
        normalized_selected_evidence = []
        for sel in selected_evidence:
            sqid = sel.get("sub_question_id")
            entry = {
                "sub_question_id": sqid,
                "useful_indices": sel.get("useful_indices", []),
                "supporting_evidence_ids": dedup_list([
                    retained_key_to_evidence_id.get(key)
                    for key in selected_keys_by_subq.get(sqid, [])
                    if retained_key_to_evidence_id.get(key)
                ]),
            }
            # Only include quality/roles/reasons if non-empty
            qs = evidence_quality_by_subq.get(sqid, [])
            if qs:
                entry["evidence_quality"] = qs
            rs = evidence_roles_by_subq.get(sqid, [])
            if rs:
                entry["evidence_roles"] = rs
            reasons = reasons_by_subq.get(sqid, [])
            if reasons:
                entry["reasons"] = reasons
            normalized_selected_evidence.append(entry)

        # 先统一 decision 语义，再构造 trajectory，避免 trace 中 action/stop_reason 不一致。
        decision_part = finalize_evidence_assessment(
            assessment=assessment,
            current_coverage=coverage_by_sub_question,
            sub_questions=sub_questions,
            current_round=current_round,
            max_search_rounds=max_search_rounds,
            force_answer_on_max_round=force_answer_on_max_round,
            last_round_new_evidence_count=state.get("last_round_new_evidence_count", 0),
            last_round_coverage_changed=state.get("last_round_coverage_changed", False),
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
            "max_round_forced_answer": final_assessment.get("stop_reason") == "max_round_forced",
            "evidence_sufficient_answer": final_assessment.get("stop_reason") == "evidence_sufficient",
        },
        "created_at": now_iso(),
    }

    # 构建 update 字典 - evidence_pool 使用 override 格式
    # Track increment state for no_increment detection
    previous_coverage_statuses = {
        sqid: data.get("status")
        for sqid, data in (state.get("coverage_state", {}).get("by_sub_question", {}) or {}).items()
    }
    new_coverage_statuses = {
        cov.get("sub_question_id"): cov.get("status")
        for cov in coverage_by_sub_question
    }
    coverage_changed = previous_coverage_statuses != new_coverage_statuses

    update = {
        "selected_evidence": final_assessment.get("selected_evidence", []),
        "evidence_pool": {
            "type": "override",
            "value": deduped_evidence
        },
        "last_assessment": final_assessment,
        "coverage_state": coverage_state,
        "node_traces": [node_trace],
        "last_round_new_evidence_count": len(added_evidence_ids),
        "last_round_coverage_changed": coverage_changed,
        "stop_reason": final_assessment.get("stop_reason"),
    }

    # 更新 search_history_summary（补充 Evidence Assessor 输出）
    search_history_summary = state.get("search_history_summary", [])
    if search_history_summary:
        last_summary = search_history_summary[-1]
        last_summary["selected_evidence_ids"] = added_evidence_ids
        last_summary["remaining_missing_aspects"] = final_assessment.get("missing_aspects", [])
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

    # Input preparation - 统一从标准字段读取
    with ledger.timing_block("input_prepare_time"):
        original_question = state["question"]

        standardized_input = build_followup_planner_input(state)

        missing_aspects = (standardized_input.get("last_assessment", {}) or {}).get("missing_aspects", [])

        # 提取 previous_queries 用于去重
        previous_queries = []
        search_history_summary = state.get("search_history_summary", [])
        for summary in search_history_summary:
            for sq in (summary.get("active_plan", {}) or {}).get("sub_questions", []):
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

        missing_aspects_json = json.dumps(missing_aspects, ensure_ascii=False, indent=2)
        search_history_json = json.dumps(search_history_summary, ensure_ascii=False, indent=2)
        previous_queries_json = json.dumps(previous_queries, ensure_ascii=False, indent=2)

    # Prompt build
    with ledger.timing_block("prompt_build_time"):
        prompt = FOLLOWUP_PLANNER_PROMPT.format(
            original_question=original_question,
            missing_aspects=missing_aspects_json,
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

    # Query deduplication check（增强版，使用 query_fingerprints）
    with ledger.timing_block("dedup_check_time"):
        new_sub_questions = convert_queries_to_tool_queries(active_plan.get("sub_questions", []))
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
            active_plan = parse_followup_output(fallback_plan, state)

            logger.warning(
                "Followup planner: all queries deduplicated or empty, using enhanced fallback for round %s",
                next_round
            )
        else:
            active_plan["sub_questions"] = deduped_sub_questions

        # 简化 active_plan.sub_questions：删除不需要的字段（keyword_query 等已展开为 tool_queries）
        for sq in active_plan.get("sub_questions", []):
            sq.pop("priority", None)
            sq.pop("keyword_query", None)
            sq.pop("semantic_query", None)
            sq.pop("target_missing", None)
            sq.pop("strategy", None)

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
        "node_name": "followup_planner",
        "round_id": next_round,
        "node_input": standardized_input,
        "node_output": {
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
        },
        "created_at": now_iso(),
    }

    # 返回结果：只保留标准字段
    result = {
        "round_id": next_round,
        "active_plan": active_plan,
        "round_plans": [summarize_plan(active_plan)],
        "node_traces": [node_trace],
        "next_action": "search",
    }

    return result


def normalize_query(query: str) -> str:
    """Normalize query for deduplication check.

    NFKC 标准化 + 去标点 + 小写 + 去空格。
    """
    if not query:
        return ""
    import unicodedata
    text = unicodedata.normalize("NFKC", query or "")
    text = text.lower().strip()
    text = re.sub(r"[，。！？、；：,.!?;:\s]+", "", text)
    return text[:100]


def build_semantic_fingerprint(query: str) -> str:
    """Build semantic fingerprint for dedup (without tool name)."""
    return normalize_query(query)


def build_execution_fingerprint(source_tool: str, query: str) -> str:
    """Build execution fingerprint (with tool name)."""
    return f"{source_tool}:{normalize_query(query)}"


# ============================================================================
# Evidence standardization helpers
# ============================================================================

SOURCE_TYPE_MAP = {
    "report_keyword": "research_report",
    "report_semantic": "research_report",
    "news_keyword": "news",
    "news_semantic": "news",
    "meeting_semantic": "meeting_minutes",
    "announcement_semantic": "company_announcement",
    "indicator_keyword": "indicator_data",
}

AUTHORITY_LEVEL_MAP = {
    "research_report": "secondary",
    "news": "tertiary",
    "meeting_minutes": "secondary",
    "company_announcement": "primary",
    "indicator_data": "primary",
}


def first_non_empty(*values) -> str:
    """Return the first non-empty string value."""
    for value in values:
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return ""


def extract_title(result: dict) -> str:
    """Extract title from a search result dict.

    Checks actual API response fields (camelCase) in metadata, plus direct
    SearchResult fields.  The fallback chain matches the real call path:
    SearchResult.title → raw API item fields → content first-line → source.
    """
    metadata = result.get("metadata") or {}
    title = first_non_empty(
        # Direct SearchResult fields (already extracted by HttpSearchTool)
        result.get("title"),
        # Raw API item fields (camelCase — the real call path)
        metadata.get("title"),
        metadata.get("reportTitle"),
        metadata.get("newsTitle"),
        metadata.get("documentTitle"),
        metadata.get("researchTitle"),
        metadata.get("name"),
        metadata.get("secName"),
        metadata.get("highlightTitle"),
        # Also try snake_case variants (some APIs may use them)
        metadata.get("report_title"),
        metadata.get("document_title"),
        metadata.get("research_title"),
    )
    if title:
        return title

    # Infer from content first line if it looks like a title
    content = result.get("content", "")
    if isinstance(content, str) and content.strip():
        first_line = content.strip().split("\n")[0].strip()
        # Check if first line looks like a report title (contains finance keywords)
        if any(kw in first_line for kw in [
            "公司", "报告", "季报", "年报", "公告", "证券", "银行", "基金", "保险",
            "半年报", "三季报", "中报", "财报", "研报", "点评", "周报", "月报",
            "集团", "控股", "股份", "科技",
        ]):
            if 8 <= len(first_line) <= 120:
                return first_line

    return first_non_empty(
        result.get("source"),
        metadata.get("sourceName"),
        metadata.get("orgName"),
        metadata.get("source_name"),
        "未命名来源",
    )


def extract_clean_content(raw_content: Any) -> str:
    """Extract clean text content from raw search result."""
    if isinstance(raw_content, dict):
        return first_non_empty(
            raw_content.get("child_para"),
            raw_content.get("parent_para"),
            raw_content.get("paragraph"),
            raw_content.get("content"),
            raw_content.get("summary"),
        ) or str(raw_content)
    if isinstance(raw_content, str):
        text = raw_content.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                import ast
                parsed = ast.literal_eval(text)
                if isinstance(parsed, dict):
                    return first_non_empty(
                        parsed.get("child_para"),
                        parsed.get("parent_para"),
                        parsed.get("paragraph"),
                        parsed.get("content"),
                        parsed.get("summary"),
                    ) or text
            except (ValueError, SyntaxError):
                pass
        return text
    return str(raw_content or "").strip()


def get_source_type(source_tool: str, metadata: Optional[Dict[str, Any]] = None, title: str = "") -> str:
    """Map tool name + metadata + title to source_type.

    Priority: metadata.reportType > title keywords > metadata.type > source_tool fallback.
    Explicit title keywords take precedence over research_id inference.
    """
    if metadata:
        # 1) Check metadata for explicit type hints (highest priority)
        report_type = str(metadata.get("reportType") or metadata.get("type") or metadata.get("doc_type") or "").lower()
        if "announcement" in report_type or "公告" in report_type:
            return "company_announcement"
        if "report" in report_type or "研报" in report_type or "research" in report_type:
            return "research_report"
        if "news" in report_type or "新闻" in report_type:
            return "news"
        if "meeting" in report_type or "纪要" in report_type:
            return "meeting_minutes"
        if "indicator" in report_type or "指标" in report_type:
            return "indicator_data"
        if "policy" in report_type or "regulatory" in report_type or "政策" in report_type:
            return "regulatory_policy"
        if "financial" in report_type or "财报" in report_type:
            return "financial_report"

    # 2) Check title keywords (takes precedence over research_id fallback)
    if title:
        title_lower = title.lower()
        if any(kw in title_lower for kw in ["年报", "年度报告", "季报", "半年报", "三季报", "中报", "财报", "财务报告",
                                               "资产负债表", "利润表", "现金流量表", "所有者权益"]):
            return "financial_report"
        if any(kw in title_lower for kw in ["公告", "临时公告", "董事会", "股东大会", "监事会"]):
            return "company_announcement"
        if any(kw in title_lower for kw in ["纪要", "调研", "会议", "座谈", "交流"]):
            return "meeting_minutes"
        if any(kw in title_lower for kw in ["政策", "通知", "办法", "规定", "条例", "意见", "方案",
                                               "监管", "部门规章", "法律法规"]):
            return "regulatory_policy"
        if any(kw in title_lower for kw in ["研报", "研究", "深度", "策略", "行业", "专题", "点评",
                                               "周报", "月报", "晨报"]):
            return "research_report"

    # 3) Check research_id: non-empty means it's a research report (only if no title hint)
    if metadata and metadata.get("research_id"):
        return "research_report"

    return SOURCE_TYPE_MAP.get(source_tool, "other")


def get_authority_level(source_type: str) -> str:
    """Map source_type to authority_level."""
    return AUTHORITY_LEVEL_MAP.get(source_type, "unknown")


def judge_chunk_quality(doc: dict) -> str:
    """Judge whether a search result chunk is a complete document or a fragment.

    Financial report chunks are often incomplete — they may contain partial tables,
    cut-off sentences, or isolated numeric snippets without context.  This function
    returns a quality label that the Evidence Assessor can use to prefer complete
    core indicator tables over narrow fragments.

    Returns one of: complete / partial / fragment
    """
    content = str(doc.get("content", "") or "")
    source_tool = doc.get("source_tool", "")

    # Indicator data is always complete (structured)
    if "indicator" in source_tool:
        return "complete"

    # Very short content — check sentence completeness first
    if len(content) < 80:
        if content.rstrip()[-1] in "。！？）】》.\n":
            return "complete"  # Short but complete sentence
        if len(content) < 30:
            return "fragment"  # Too short and incomplete
        if len(content) < 50:
            return "fragment"

    # Check for cut-off signals: starts or ends mid-sentence
    sentence_starters = (
        "一二三四五六七八九十"
        "公司集团本报告根根据截至在当由随关对于"
        "１２３４５６７８９０"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "（【《" + "“" + "‘"  # left quotes
    )
    sentence_enders = (
        "。！？）】》\"”’" + ".\n"
    )

    starts_mid = (
        len(content) > 0
        and content[0] not in sentence_starters
        and not content[0].isupper()
        and not content[0].isdigit()
    )

    ends_mid = (
        len(content) > 50
        and content.rstrip()[-1] not in sentence_enders
    )

    # Count table-like patterns (rows with | and multiple columns)
    table_lines = sum(
        1 for line in content.split("\n")
        if "|" in line and len(line.strip()) > 20
    )

    # Count numeric-heavy rows (potential table rows without |)
    numeric_rows = sum(
        1 for line in content.split("\n")
        if sum(1 for c in line if c.isdigit()) > 10 and len(line.strip()) > 20
    )

    # Isolated table fragment: has table rows but content is short
    if table_lines >= 2 and len(content) < 300:
        return "fragment"

    # Numeric snippet without context
    if numeric_rows >= 2 and len(content) < 200:
        return "fragment"

    # Cut-off at both ends = fragment
    if starts_mid and ends_mid:
        return "fragment"

    # Cut-off at one end + short = partial
    if (starts_mid or ends_mid) and len(content) < 400:
        return "partial"

    # Looks like a complete paragraph or section
    if len(content) >= 80 and not starts_mid and not ends_mid:
        return "complete"

    return "partial"


def extract_entities_from_question(question: str) -> List[str]:
    """Extract company/entity names from question using simple heuristics.

    Looks for patterns like: XX公司, XX科技, XX银行, XX集团, XX证券, etc.
    Cleans question words like 分析一下, 的, etc.
    """
    if not question:
        return []
    # Common company suffixes in Chinese finance context
    suffixes = ["公司", "科技", "银行", "集团", "证券", "保险", "基金", "信托", "租赁", "控股", "股份", "实业"]
    entities = []
    for suffix in suffixes:
        for m in re.finditer(rf"([一-鿿]{{2,6}}{suffix})", question):
            entity = m.group(1)
            # Clean question words from entity
            entity = re.sub(r"^(分析一下|分析|介绍一下|介绍|查看|了解|研究|解读|评估|总结|概括)", "", entity)
            entity = entity.strip()
            if entity and entity not in entities:
                entities.append(entity)
    return entities


def build_parent_dedup_key(result: dict) -> str:
    """Build parent document dedup key."""
    metadata = result.get("metadata") or {}
    return first_non_empty(
        result.get("parent_document_id"),
        result.get("research_id"),
        metadata.get("parent_document_id"),
        metadata.get("research_id"),
        result.get("doc_id", ""),
    )


def extract_used_evidence_ids(answer: str, cite_to_evidence_id: Dict[int, str]) -> tuple:
    """Extract used evidence IDs from [1][2] citation markers in answer text.

    Returns (used_evidence_ids, unknown_citations).
    """
    numbers = {int(v) for v in re.findall(r"\[(\d+)\]", answer or "")}
    used = []
    unknown = []
    for num in sorted(numbers):
        if num in cite_to_evidence_id:
            used.append(cite_to_evidence_id[num])
        else:
            unknown.append(num)
    return used, unknown


def build_limitations_from_state(missing_aspects: List[Dict[str, Any]], stop_reason: str) -> List[str]:
    """Build limitations from structured missing_aspects and stop_reason."""
    limitations = []
    for item in missing_aspects or []:
        if isinstance(item, dict):
            desc = str(item.get("description", "")).strip()
            if desc:
                limitations.append(desc)
        elif isinstance(item, str):
            limitations.append(item)

    if stop_reason == "data_unavailable" and not limitations:
        limitations.append("相关数据尚未披露或不存在统一统计口径")

    if stop_reason == "max_round_forced" and not limitations:
        limitations.append("已达到最大搜索轮次，部分信息可能未完整覆盖")

    return limitations



def build_standardized_trajectory(state: Dict[str, Any], final_answer: Optional[Dict[str, Any]] = None, question_id: Optional[str] = None) -> Dict[str, Any]:
    """Build the canonical training-friendly trajectory from graph state.

    只从 node_traces 和标准字段构建，不再读取 legacy 字段。
    """
    question_context = state.get("question_context", {}) or {}
    active_plan = state.get("active_plan", {}) or {}
    node_traces = state.get("node_traces", []) or []

    # 从 node_traces 提取各节点 trace
    planner_traces = [t for t in node_traces if t.get("node_name") == "planner"]
    assessor_traces = [t for t in node_traces if t.get("node_name") == "evidence_assessor"]
    followup_traces = [t for t in node_traces if t.get("node_name") == "followup_planner"]

    planner_output = planner_traces[0].get("node_output", {}) if planner_traces else {}

    final_answer = final_answer or state.get("final_answer") or {
        "evidence_pool": state.get("evidence_pool", []),
    }

    # 从 last_assessment 获取 missing（作为 limitations）
    last_assessment = state.get("last_assessment", {})
    missing = last_assessment.get("missing_aspects", [])
    if missing:
        final_answer.setdefault("limitations", missing)

    return {
        "question_id": question_id or state.get("question_id") or uuid.uuid4().hex[:8],
        "question": state.get("question"),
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
    }


async def answer_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Generate the final answer from evidence pool using LLM.

    Uses ANSWER_GENERATOR_PROMPT to generate a natural language answer with evidence citations.
    """
    ledger = get_timing_ledger()
    ledger.start_stage("answer", state.get("round_id"))

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})
    save_trajectory = agent_cfg.get("agent", {}).get("save_trajectory", True)

    # Input preparation
    with ledger.timing_block("input_prepare_time"):
        question_context = state.get("question_context", {})
        question_type = question_context.get("question_type", "unknown")
        evidence_pool = state.get("evidence_pool", [])
        last_assessment = state.get("last_assessment", {})
        missing_aspects = last_assessment.get("missing_aspects", [])
        coverage_state = state.get("coverage_state", {})

        # Build coverage summary
        by_subq = coverage_state.get("by_sub_question", {}) or {}
        coverage_summary = [
            {"sub_question_id": sqid, "status": data.get("status", "unknown")}
            for sqid, data in by_subq.items()
        ]

        # Build citation map for evidence
        citation_map = {}
        cite_to_evidence_id = {}
        evidence_for_prompt = []
        for idx, ev in enumerate(evidence_pool):
            cite_num = idx + 1
            ev["citation_index"] = cite_num  # Add citation_index to evidence
            cite_to_evidence_id[cite_num] = ev.get("evidence_id", "")
            citation_map[ev.get("evidence_id", "")] = {
                "citation_index": cite_num,
                "title": ev.get("title", ""),
                "source": ev.get("source", ""),
                "source_type": ev.get("source_type", "other"),
                "authority_level": ev.get("authority_level", "unknown"),
                "publish_time": ev.get("publish_time", ""),
                "url": ev.get("url", ""),
            }
            evidence_for_prompt.append(
                f"[{cite_num}] {ev.get('source_type', 'other')} | {ev.get('authority_level', 'unknown')}\n"
                f"标题：{ev.get('title', '')}\n"
                f"正文：{ev.get('content_preview', ev.get('content', ''))[:500]}\n"
                f"来源：{ev.get('source', '')}\n"
                f"时间：{ev.get('publish_time', '')}\n"
            )

        evidence_pool_json = json.dumps(evidence_for_prompt, ensure_ascii=False, indent=2)
        coverage_json = json.dumps(coverage_summary, ensure_ascii=False, indent=2)

        missing_section = ""
        if missing_aspects:
            missing_descriptions = [
                m.get("description", str(m)) if isinstance(m, dict) else str(m)
                for m in missing_aspects
            ]
            missing_section = f"<missing>\n{json.dumps(missing_descriptions, ensure_ascii=False, indent=2)}\n</missing>"

    # LLM call
    with ledger.timing_block("prompt_build_time"):
        prompt = ANSWER_GENERATOR_PROMPT.format(
            question=state["question"],
            question_type=question_type,
            evidence_pool=evidence_pool_json,
            coverage_summary=coverage_json,
            missing_section=missing_section,
        )
        model_base_config = get_model_config(model_cfg)
        answer_model = configurable_model.with_config({
            "model": model_cfg.get("answer_model", model_cfg.get("planner_model", "openai:deepseek-v4-pro")),
            "max_tokens": model_cfg.get("answer_model_max_tokens", 3000),
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"]
        })

    llm_start = time.perf_counter()
    response = await answer_model.ainvoke([HumanMessage(content=prompt)])
    llm_elapsed = time.perf_counter() - llm_start
    ledger.add_time("llm_call_time", llm_elapsed)

    # Parse answer — plain text mode (Answer Prompt 输出纯 Markdown)
    with ledger.timing_block("parse_time"):
        raw_response = response.content or ""
        answer_text = raw_response.strip()

        # Build citation map: citation_index → evidence_id
        cite_to_evidence_id = {}
        for idx, ev in enumerate(evidence_pool):
            cite_to_evidence_id[idx + 1] = ev.get("evidence_id", "")

        # Extract [1][2] references from answer
        used_evidence_ids, unknown_citations = extract_used_evidence_ids(answer_text, cite_to_evidence_id)

        # Build limitations from state
        stop_reason = last_assessment.get("stop_reason") or state.get("stop_reason", "")
        limitations = build_limitations_from_state(missing_aspects, stop_reason)

        final_answer = {
            "answer": answer_text if answer_text else "当前未能生成有效答案。",
            "used_evidence_ids": used_evidence_ids,
            "limitations": limitations[:5],  # Limit to top 5
            "answer_debug": {
                "raw_response_preview": raw_response[:200],
                "raw_response_length": len(raw_response),
                "parse_status": "failed" if not answer_text else "success",
                "parse_mode": "plain_text",
                "parse_error": None,
                "fallback_used": not bool(answer_text),
                "unknown_citations": unknown_citations,
            },
        }

    # Trajectory save
    with ledger.timing_block("trajectory_save_time"):
        if save_trajectory:
            trajectory_dir = Path(agent_cfg.get("agent", {}).get("trajectory_dir", "outputs/finance_trajectories"))
            trajectory_dir.mkdir(parents=True, exist_ok=True)
            trajectory_file = trajectory_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.json"

            trajectory_data = build_standardized_trajectory(
                state={**state, "status": "success"},
                final_answer=final_answer,
            )

            trajectory_file.write_text(json.dumps(trajectory_data, ensure_ascii=False, indent=2))

    ledger.set_api_time(llm_elapsed)
    ledger.set_output_summary({"answer_length": len(final_answer.get("answer", ""))})
    ledger.end_stage()

    # Node trace
    node_trace = {
        "node_name": "answer",
        "round_id": state.get("round_id", 1),
        "node_input": {
            "question": state["question"],
            "question_type": question_type,
            "evidence_pool_count": len(evidence_pool),
        },
        "node_output": {
            "answer_length": len(final_answer.get("answer", "")),
            "used_evidence_ids": final_answer.get("used_evidence_ids", []),
        },
        "state_delta": {"final_answer": final_answer},
        "quality_flags": {"evidence_pool_count": len(evidence_pool)},
        "created_at": now_iso(),
    }

    # Save final trajectory
    standardized_trajectory = build_standardized_trajectory(
        state={**state, "status": "success", "final_answer": final_answer,
               "node_traces": (state.get("node_traces", []) or []) + [node_trace]},
        final_answer=final_answer,
    )

    if save_trajectory and "trajectory_file" in locals():
        try:
            trajectory_file.write_text(json.dumps(standardized_trajectory, ensure_ascii=False, indent=2))
        except Exception:
            logger.exception("Failed to rewrite standardized trajectory with answer trace")

    return {
        "final_answer": final_answer,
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