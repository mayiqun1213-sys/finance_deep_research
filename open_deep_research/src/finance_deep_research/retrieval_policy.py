"""Deterministic retrieval and evidence policies.

The LLM decides *what* to search (a semantic query and a keyword query).
This module decides *where* to search, how to diversify results, and whether a
follow-up round is worth its cost.  Keeping those decisions deterministic makes
the online graph easier to control and the generated trajectories reproducible.

Tool selection is content-aware: core tools (report, announcement) are always
used; auxiliary tools (news, meeting, indicator) are activated only when the
query content matches their domain.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence


TOOL_CAPABILITIES: Dict[str, Dict[str, str]] = {
    "report_keyword": {"query_mode": "keyword", "source_family": "research", "access": "internal"},
    "report_semantic": {"query_mode": "semantic", "source_family": "research", "access": "internal"},
    "news_keyword": {"query_mode": "keyword", "source_family": "news", "access": "external"},
    "news_semantic": {"query_mode": "semantic", "source_family": "news", "access": "external"},
    "indicator_keyword": {"query_mode": "keyword", "source_family": "structured_data", "access": "external"},
    "meeting_semantic": {"query_mode": "semantic", "source_family": "meeting", "access": "internal"},
    "announcement_semantic": {"query_mode": "semantic", "source_family": "filing", "access": "external"},
}

# ── Tool routing policy ────────────────────────────────────────────────
# Core tools are always activated — they cover the essential finance corpus.
CORE_TOOLS: List[str] = [
    "report_keyword",
    "report_semantic",
    "announcement_semantic",
]

# Auxiliary tools are activated only when the query content signals relevance.
# Patterns are matched against the combined semantic + keyword query text.
_AUXILIARY_ROUTING: Dict[str, Dict[str, Any]] = {
    "meeting_semantic": {
        "trigger_patterns": [
            "调研", "交流", "会议", "访谈", "路演", "电话会",
            "业绩会", "说明会", "发布会", "沟通会", "策略会",
            "管理层", "高管", "CEO", "总裁", "董事长", "董秘", "IR",
            "纪要", "问答", "Q&A", "投资者关系",
        ],
        "description": "会议/调研/管理层交流",
    },
    "news_keyword": {
        "trigger_patterns": [
            "新闻", "最新", "近期", "今日", "昨日", "上周", "本月",
            "行情", "涨跌", "股价", "走势", "事件", "突发", "热点",
            "动态", "快讯", "盘中", "收盘", "开盘",
        ],
        "description": "新闻/行情/事件驱动",
    },
    "news_semantic": {
        "trigger_patterns": [
            "新闻", "最新", "近期", "今日", "昨日", "上周", "本月",
            "行情", "涨跌", "股价", "走势", "事件", "突发", "热点",
            "动态", "快讯", "盘中", "收盘", "开盘",
        ],
        "description": "新闻/行情/事件驱动",
    },
    "indicator_keyword": {
        "trigger_patterns": [
            "营收", "利润", "净利润", "毛利率", "净利率", "ROE", "ROA",
            "PE", "PB", "PS", "EV/EBITDA", "EPS", "股息率",
            "指标", "数据", "财务", "财报", "年报", "季报", "半年报",
            "同比", "环比", "增速", "增长率", "产量", "销量", "交付",
            "产能", "市占率", "份额", "排名", "估值",
        ],
        "description": "指标/财务/结构化数据",
    },
}


def _query_needs_auxiliary_tool(
    query_pair: Mapping[str, str],
    tool_name: str,
) -> bool:
    """Check whether query content triggers an auxiliary tool."""
    routing = _AUXILIARY_ROUTING.get(tool_name)
    if routing is None:
        return True  # unknown tool → include by default

    combined = (
        query_pair.get("semantic_query", "")
        + " "
        + query_pair.get("keyword_query", "")
    )
    patterns = routing.get("trigger_patterns", [])
    return any(p in combined for p in patterns)


def _select_tools(
    query_pair: Mapping[str, str],
    available: set,
) -> List[str]:
    """Select which tools to activate for a given query_pair.

    Core tools are always included.  Auxiliary tools are included only when
    the query content signals relevance to their domain.
    """
    selected: List[str] = []
    for tool in CORE_TOOLS:
        if tool in available:
            selected.append(tool)
    for tool in _AUXILIARY_ROUTING:
        if tool in available and _query_needs_auxiliary_tool(query_pair, tool):
            selected.append(tool)
    return selected


def normalize_query_pair(value: Mapping[str, Any] | None, fallback: str = "") -> Dict[str, str]:
    """Return exactly one non-empty semantic and keyword query."""
    value = value or {}
    semantic = str(value.get("semantic_query") or value.get("semantic") or fallback).strip()
    keyword = str(value.get("keyword_query") or value.get("keyword") or fallback).replace("|", " ").strip()
    keyword = re.sub(r"\s+", " ", keyword)
    return {"semantic_query": semantic, "keyword_query": keyword}


def route_query_pair(
    query_pair: Mapping[str, Any],
    available_tools: Iterable[str] | None = None,
) -> Dict[str, Any]:
    """Map a query pair to a ``tool_queries`` dictionary with content-aware routing.

    Core tools (report_keyword, report_semantic, announcement_semantic) are
    always activated.  Auxiliary tools (news, meeting, indicator) are activated
    only when the query content signals relevance — see ``_AUXILIARY_ROUTING``
    for the trigger patterns.

    Returns a dict with ALL known tool keys (None for inactive tools) so
    downstream code can safely iterate without key errors.
    """
    pair = normalize_query_pair(query_pair)
    available = set(available_tools or TOOL_CAPABILITIES)
    selected = _select_tools(pair, available)

    routed: Dict[str, Any] = {tool: None for tool in TOOL_CAPABILITIES}
    for tool in selected:
        mode = TOOL_CAPABILITIES[tool]["query_mode"]
        query = pair[f"{mode}_query"]
        if query:
            routed[tool] = [query] if mode == "semantic" else query
    return routed


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def canonical_document_key(doc: Mapping[str, Any]) -> str:
    """Build a stable document identity independent of query and sub-question."""
    metadata = doc.get("metadata") if isinstance(doc.get("metadata"), Mapping) else {}
    shared_id = (
        metadata.get("fileId")
        or metadata.get("file_id")
        or metadata.get("documentId")
        or metadata.get("reportId")
    )
    doc_id = doc.get("source_doc_id") or doc.get("doc_id") or metadata.get("docId") or metadata.get("id")
    url = doc.get("url") or metadata.get("url") or metadata.get("docUrl")
    title = _clean_text(doc.get("title"))
    source = _clean_text(doc.get("source") or metadata.get("source") or metadata.get("orgName"))
    publish_time = _clean_text(doc.get("publish_time") or metadata.get("publishTime") or metadata.get("pubTs"))
    if shared_id:
        raw = f"shared:{shared_id}"
    elif url:
        raw = f"url:{_clean_text(url).split('#', 1)[0]}"
    elif title:
        # Title/source/date is deliberately preferred to endpoint-local IDs so
        # the same file retrieved by keyword and semantic services collapses.
        raw = f"title:{title}|source:{source}|date:{publish_time[:10]}"
    elif doc_id:
        raw = f"id:{doc_id}"
    else:
        raw = f"content:{_clean_text(doc.get('content'))[:200]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def source_access(doc: Mapping[str, Any]) -> str:
    """Classify a result as external or internal from its search tool."""
    return TOOL_CAPABILITIES.get(str(doc.get("source_tool") or ""), {}).get("access", "unknown")


def diversify_documents(
    documents: Sequence[Mapping[str, Any]],
    limit: int = 6,
    max_per_document: int = 1,
    min_external: int = 1,
) -> List[Dict[str, Any]]:
    """Select ranked candidates with document and source-family diversity.

    The input order is assumed to be relevance order.  External candidates are
    reserved first when available; remaining slots use a family round-robin so a
    single retrieval endpoint cannot monopolize the assessor context.
    """
    if limit <= 0:
        return []
    unique: List[Dict[str, Any]] = []
    counts: Dict[str, int] = defaultdict(int)
    for raw in documents:
        doc = dict(raw)
        key = canonical_document_key(doc)
        if counts[key] >= max_per_document:
            continue
        counts[key] += 1
        doc["canonical_doc_key"] = key
        doc["source_access"] = source_access(doc)
        unique.append(doc)

    selected: List[Dict[str, Any]] = []
    selected_keys = set()
    for doc in unique:
        if len(selected) >= min(min_external, limit):
            break
        if doc["source_access"] == "external":
            selected.append(doc)
            selected_keys.add(doc["canonical_doc_key"])

    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for doc in unique:
        if doc["canonical_doc_key"] in selected_keys:
            continue
        family = TOOL_CAPABILITIES.get(str(doc.get("source_tool") or ""), {}).get("source_family", "unknown")
        by_family[family].append(doc)

    families = list(by_family)
    while len(selected) < limit and families:
        next_families = []
        for family in families:
            if by_family[family] and len(selected) < limit:
                selected.append(by_family[family].pop(0))
            if by_family[family]:
                next_families.append(family)
        families = next_families
    return selected


def enforce_selected_evidence_policy(
    requested_indices: Sequence[Any],
    candidates: Sequence[Mapping[str, Any]],
    max_evidence: int = 5,
    require_external: bool = True,
) -> List[int]:
    """Validate model selections, deduplicate documents, and reserve external evidence."""
    valid: List[int] = []
    seen = set()
    for value in requested_indices:
        if not isinstance(value, int) or value < 0 or value >= len(candidates):
            continue
        key = canonical_document_key(candidates[value])
        if key not in seen:
            seen.add(key)
            valid.append(value)

    if require_external and not any(source_access(candidates[i]) == "external" for i in valid):
        external_idx = next(
            (i for i, doc in enumerate(candidates) if source_access(doc) == "external" and canonical_document_key(doc) not in seen),
            None,
        )
        if external_idx is not None:
            valid.append(external_idx)
    return valid[:max_evidence]


def evidence_diversity_stats(documents: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Produce observable quality metrics for traces and training filters."""
    keys = {canonical_document_key(doc) for doc in documents}
    external = sum(1 for doc in documents if source_access(doc) == "external")
    families = {
        TOOL_CAPABILITIES.get(str(doc.get("source_tool") or ""), {}).get("source_family", "unknown")
        for doc in documents
    }
    return {
        "evidence_count": len(documents),
        "unique_document_count": len(keys),
        "source_family_count": len(families),
        "external_evidence_count": external,
        "has_external_evidence": external > 0,
    }
