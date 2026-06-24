"""Pure helpers for schema-v3 trajectory and answer quality guarantees."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


SCHEMA_VERSION = "3.0"
QUERY_REPEAT_THRESHOLD = 0.85


def _normalize_for_similarity(text: str) -> str:
    """Normalize query text for similarity comparison — keep full text, strip noise."""
    return "".join(char.lower() for char in text if char.isalnum())


def calculate_query_similarity(
    new_queries: Iterable[str],
    history_queries: Iterable[str],
) -> float:
    """Calculate max SequenceMatcher ratio between new queries and history queries.

    Keyword and semantic queries are compared separately against all historical
    queries.  Returns the highest similarity found (0.0–1.0).
    """
    history_norm = [_normalize_for_similarity(str(q)) for q in history_queries if q]
    new_norm = [_normalize_for_similarity(str(q)) for q in new_queries if q]

    if not new_norm or not history_norm:
        return 0.0

    return max(
        SequenceMatcher(None, nq, hq).ratio()
        for nq in new_norm
        for hq in history_norm
    )


def count_new_evidence(
    previous_pool: Sequence[Mapping[str, Any]],
    current_pool: Sequence[Mapping[str, Any]],
) -> int:
    """Count truly new evidence added to the pool after dedup.

    Uses canonical_key (or source_doc_id) for dedup identity.
    """
    previous_keys = {
        item.get("canonical_key") or item.get("source_doc_id")
        for item in previous_pool
        if isinstance(item, dict) and (item.get("canonical_key") or item.get("source_doc_id"))
    }

    current_keys = {
        item.get("canonical_key") or item.get("source_doc_id")
        for item in current_pool
        if isinstance(item, dict) and (item.get("canonical_key") or item.get("source_doc_id"))
    }

    return len(current_keys - previous_keys)


def get_core_missing_subq_ids(
    coverage: Sequence[Mapping[str, Any]],
    original_sub_question_ids: Iterable[str],
) -> set:
    """Extract core sub-question IDs that are still missing."""
    original_ids = {str(x) for x in original_sub_question_ids or []}
    result: set = set()
    for item in coverage:
        if isinstance(item, str):
            # String items are treated as sub_question_id directly
            if str(item) in original_ids:
                result.add(str(item))
            continue
        if not isinstance(item, dict):
            continue
        subq_id = str(item.get("sub_question_id") or "")
        if subq_id in original_ids and normalize_coverage_label(item.get("status")) == "missing":
            result.add(subq_id)
    return result


def normalize_query_text(query: Any) -> str:
    text = str(query or "").lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)[:200]


def query_fingerprint(query: Any) -> str:
    """Fingerprint query text only; retrieval endpoint is deliberately excluded."""
    return normalize_query_text(query)


def normalize_full_query(query: Any) -> str:
    """Normalize a complete query without truncation for fuzzy comparison."""
    return "".join(char.lower() for char in str(query or "") if char.isalnum())


def calculate_query_similarity(new_query: Any, history_queries: Iterable[Any]) -> float:
    normalized_new = normalize_full_query(new_query)
    if not normalized_new:
        return 1.0
    normalized_history = [
        normalize_full_query(item) for item in history_queries if normalize_full_query(item)
    ]
    if not normalized_history:
        return 0.0
    return max(
        SequenceMatcher(None, normalized_new, old_query).ratio()
        for old_query in normalized_history
    )


def query_pairs_similarity_to_history(
    new_pairs: Sequence[Mapping[str, Any]],
    history_pairs: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compare keyword and semantic queries separately against all prior rounds."""
    history_keyword = [item.get("keyword_query") for item in history_pairs if item.get("keyword_query")]
    history_semantic = [item.get("semantic_query") for item in history_pairs if item.get("semantic_query")]
    similarities: List[Dict[str, float]] = []
    flat_scores: List[float] = []
    for pair in new_pairs:
        keyword_score = calculate_query_similarity(pair.get("keyword_query"), history_keyword)
        semantic_score = calculate_query_similarity(pair.get("semantic_query"), history_semantic)
        similarities.append({
            "keyword_similarity": keyword_score,
            "semantic_similarity": semantic_score,
        })
        flat_scores.extend([keyword_score, semantic_score])
    return {
        "query_similarity_to_history": min(flat_scores) if flat_scores else 0.0,
        "all_queries_repeated": bool(flat_scores) and all(
            score >= QUERY_REPEAT_THRESHOLD for score in flat_scores
        ),
        "per_query_pair": similarities,
    }


def evidence_identity(item: Mapping[str, Any]) -> str:
    return str(
        item.get("canonical_key")
        or item.get("canonical_doc_key")
        or item.get("source_doc_id")
        or item.get("evidence_id")
        or ""
    )


def count_new_evidence(
    previous_pool: Sequence[Mapping[str, Any]],
    current_pool: Sequence[Mapping[str, Any]],
) -> int:
    previous_keys = {evidence_identity(item) for item in previous_pool if evidence_identity(item)}
    current_keys = {evidence_identity(item) for item in current_pool if evidence_identity(item)}
    return len(current_keys - previous_keys)


def get_core_missing_subq_ids(
    coverage: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    original_sub_question_ids: Iterable[str],
) -> set[str]:
    original_ids = {str(item) for item in original_sub_question_ids or []}
    if isinstance(coverage, Mapping):
        entries = [
            {**dict(value), "sub_question_id": value.get("sub_question_id") or key}
            for key, value in coverage.items()
            if isinstance(value, Mapping)
        ]
    else:
        entries = coverage
    return {
        str(item.get("sub_question_id"))
        for item in entries or []
        if str(item.get("sub_question_id")) in original_ids
        and normalize_coverage_label(item.get("status")) == "missing"
    }


def normalize_search_value_decision(
    assessment: Mapping[str, Any],
    search_progress: Mapping[str, Any],
) -> Dict[str, Any]:
    """Stop only clearly repeated, consecutive no-gain searches."""
    result = dict(assessment or {})
    if result.get("action") != "search":
        return result
    if (
        int(search_progress.get("consecutive_no_gain_rounds") or 0) >= 2
        and int(search_progress.get("new_evidence_count") or 0) == 0
        and int(search_progress.get("missing_aspects_reduced") or 0) == 0
    ):
        result["action"] = "answer"
        result["stop_reason"] = "search_exhausted"
        result["decision_reason"] = (
            "连续多轮未获得新增有效Evidence，核心缺口未减少，继续搜索预期收益较低。"
        )
        missing = list(result.get("critical_missing_aspects") or result.get("missing_aspects") or [])
        result["critical_missing_aspects"] = missing
        result["missing_aspects"] = missing
        limitations = list(result.get("answer_limitations") or result.get("limitations") or [])
        for item in missing:
            if item not in limitations:
                limitations.append(item)
        result["answer_limitations"] = limitations
        result["limitations"] = limitations
        result["next_search_strategy"] = ""
    return result


def assign_sub_question_ids(
    sub_questions: Sequence[Mapping[str, Any]],
    start_index: int = 1,
    parent_ids: Sequence[str] | None = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Assign globally unique IDs and remove model-generated aliases."""
    result: List[Dict[str, Any]] = []
    next_index = max(int(start_index or 1), 1)
    for offset, raw in enumerate(sub_questions):
        item = dict(raw)
        sub_question = str(item.get("sub_question") or item.get("question") or "").strip()
        query_pair = item.get("query_pair") or {}
        normalized = {
            "sub_question_id": f"SQ{next_index}",
            "sub_question": sub_question,
            "query_pair": {
                "keyword_query": str(query_pair.get("keyword_query") or query_pair.get("keyword") or sub_question).strip(),
                "semantic_query": str(query_pair.get("semantic_query") or query_pair.get("semantic") or sub_question).strip(),
            },
        }
        for key in (
            "parent_sub_question_id",
            "target_missing",
            "why_critical",
            "why_previous_search_failed",
            "strategy_change",
        ):
            if item.get(key):
                normalized[key] = item[key]
        if parent_ids and offset < len(parent_ids) and parent_ids[offset]:
            normalized["parent_sub_question_id"] = parent_ids[offset]
        result.append(normalized)
        next_index += 1
    return result, next_index


def extract_previous_queries(search_history: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Return one keyword/semantic pair per historical sub-question."""
    output: List[Dict[str, Any]] = []
    for summary in search_history:
        round_id = summary.get("round_id")
        for item in summary.get("planned_queries", []) or []:
            pair = item.get("query_pair") or {}
            output.append({
                "round_id": round_id,
                "sub_question_id": item.get("sub_question_id"),
                "keyword_query": pair.get("keyword_query", ""),
                "semantic_query": pair.get("semantic_query", ""),
            })
    return output


def query_overlap_ratio(new_queries: Iterable[str], previous_queries: Iterable[str]) -> float:
    """Return max similarity between new and historical queries (0.0–1.0).

    Uses SequenceMatcher for real semantic overlap detection instead of
    exact fingerprint matching.
    """
    return calculate_query_similarity(new_queries, previous_queries)


def uncovered_requirements(must_cover: Sequence[Any], covered_aspects: Sequence[Any]) -> List[str]:
    """Conservatively match planner requirements against assessor coverage text."""
    covered = [normalize_query_text(x) for x in covered_aspects if normalize_query_text(x)]
    missing: List[str] = []
    for requirement in must_cover or []:
        raw = str(requirement)
        normalized = normalize_query_text(raw)
        if normalized and not any(normalized in item or item in normalized for item in covered):
            missing.append(raw)
    return missing


def normalize_coverage_label(status: Any) -> str:
    value = str(status or "").strip().lower()
    if value in {"covered", "resolved"}:
        return "covered"
    if value in {"partial", "partially_covered"}:
        return "partial"
    if value in {"missing", "uncovered", "not_covered", "not covered"}:
        return "missing"
    # Unknown or omitted labels must not silently manufacture a search trigger.
    return "partial"


def build_answer_limitations(
    coverage: Sequence[Mapping[str, Any]],
    stop_reason: str | None = None,
    critical_missing_aspects: Sequence[Any] | None = None,
) -> List[str]:
    limitations: List[str] = []
    for item in coverage or []:
        if normalize_coverage_label(item.get("status")) != "partial":
            continue
        reason = item.get("limitation") or item.get("reason")
        if reason and str(reason) not in limitations:
            limitations.append(str(reason))
    if stop_reason in {"search_exhausted", "max_round_reached", "max_round_forced"}:
        for item in critical_missing_aspects or []:
            if item and str(item) not in limitations:
                limitations.append(str(item))
    if stop_reason in {"max_round_reached", "max_round_forced"}:
        limitations.append("已达到最大搜索轮次，部分核心信息仍未获取。")
    return limitations


def actionable_search_strategy(assessment: Mapping[str, Any]) -> str:
    """Return a concrete strategy only when the assessor says another search is worthwhile."""
    raw_feasibility = assessment.get("search_feasibility")
    feasibility = raw_feasibility if isinstance(raw_feasibility, Mapping) else {}
    raw_followup = assessment.get("followup")
    followup = raw_followup if isinstance(raw_followup, Mapping) else {}
    strategy = (
        feasibility.get("strategy_change")
        or feasibility.get("next_search_strategy")
        or followup.get("strategy_change")
        or assessment.get("next_search_strategy")
        or ""
    )
    strategy = str(strategy).strip()
    if not strategy or normalize_query_text(strategy) in {
        "继续搜索",
        "补充搜索",
        "换关键词",
        "调整关键词",
        "重试",
        "无",
        "none",
    }:
        return ""

    worthwhile = feasibility.get("worthwhile")
    if worthwhile is False or str(worthwhile).strip().lower() in {"false", "no", "0"}:
        return ""
    if (
        worthwhile is True
        or str(worthwhile).strip().lower() in {"true", "yes", "1"}
        or assessment.get("action") == "search"
    ):
        return strategy
    return ""


def normalize_autonomous_assessment(
    assessment: Mapping[str, Any],
    coverage: Sequence[Mapping[str, Any]],
    original_sub_question_ids: Iterable[str],
    current_round: int,
    max_rounds: int,
    search_progress: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Keep Assessor autonomy while making search require an original core missing item.

    When search_progress indicates consecutive no-gain rounds, force
    search_exhausted to prevent wasted cycles.
    """
    result = dict(assessment or {})
    original_ids = {str(x) for x in original_sub_question_ids or []}
    core_missing: List[Mapping[str, Any]] = [
        item for item in coverage or []
        if str(item.get("sub_question_id")) in original_ids
        and normalize_coverage_label(item.get("status")) == "missing"
    ]

    critical_missing: List[str] = []
    model_missing = [str(x) for x in (result.get("missing_aspects") or result.get("missing") or []) if x]
    for index, item in enumerate(core_missing):
        reason = item.get("missing_reason") or item.get("reason")
        if not reason and index < len(model_missing):
            reason = model_missing[index]
        reason = reason or f"{item.get('sub_question_id')}：原始核心问题缺少必要证据"
        if str(reason) not in critical_missing:
            critical_missing.append(str(reason))

    sp = search_progress or {}
    no_gain_rounds = int(sp.get("consecutive_no_gain_rounds", 0))
    new_evidence = int(sp.get("new_evidence_count", 0))
    missing_reduced = int(sp.get("missing_aspects_reduced", 0))

    strategy = actionable_search_strategy(result)
    if not critical_missing:
        action = "answer"
        stop_reason = "evidence_sufficient"
        critical_missing = []
        if result.get("action") == "search":
            result["decision_reason"] = (
                "No original core sub-question is missing; partial gaps are answer limitations."
            )
    elif current_round >= max_rounds:
        action = "answer"
        stop_reason = "max_round_reached"
    elif no_gain_rounds >= 2 and new_evidence == 0 and missing_reduced == 0:
        action = "answer"
        stop_reason = "search_exhausted"
        result["decision_reason"] = (
            result.get("decision_reason")
            or f"连续{no_gain_rounds}轮未获得新增有效Evidence，"
            "核心缺口未减少，继续搜索预期收益较低。"
        )
    elif strategy:
        action = "search"
        stop_reason = None
    else:
        action = "answer"
        stop_reason = "search_exhausted"
        raw_feasibility = result.get("search_feasibility")
        feasibility = raw_feasibility if isinstance(raw_feasibility, Mapping) else {}
        result["decision_reason"] = (
            result.get("decision_reason")
            or feasibility.get("reason")
            or "Original core evidence is missing, but no effective new search strategy remains."
        )

    result["action"] = action
    result["stop_reason"] = stop_reason
    result["critical_missing_aspects"] = critical_missing
    result["missing_aspects"] = result["critical_missing_aspects"]
    result["next_search_strategy"] = strategy if action == "search" else ""
    result["answer_limitations"] = build_answer_limitations(
        coverage,
        stop_reason,
        critical_missing_aspects=critical_missing,
    )
    return result


def source_metadata(source_tool: str) -> Dict[str, str]:
    source_tool = str(source_tool or "unknown")
    if source_tool.endswith("_semantic"):
        mode = "semantic"
        source_type = source_tool[:-9]
    elif source_tool.endswith("_keyword"):
        mode = "keyword"
        source_type = source_tool[:-8]
    else:
        mode = "unknown"
        source_type = source_tool
    return {"source_type": source_type, "retrieval_mode": mode}


def evidence_title(doc: Mapping[str, Any]) -> str:
    metadata = doc.get("metadata") if isinstance(doc.get("metadata"), Mapping) else {}
    for key in ("title", "reportTitle", "announcementTitle", "newsTitle", "name", "highlightTitle"):
        value = doc.get(key) or metadata.get(key)
        if value:
            return str(value).strip()
    source = source_metadata(str(doc.get("source_tool") or "unknown"))["source_type"]
    date = str(doc.get("publish_time") or metadata.get("publishTime") or "unknown-date")[:10]
    doc_id = str(doc.get("doc_id") or doc.get("source_doc_id") or "unknown")
    return f"{source} · {date} · {doc_id}"


def clean_evidence_content(value: Any, max_chars: int = 1200) -> str:
    if isinstance(value, Mapping):
        for key in ("content", "text", "paragraph", "summary", "abstract"):
            if value.get(key):
                value = value[key]
                break
    text = str(value or "")
    text = re.sub(r"(?i)(copyright|免责声明|版权声明).{0,300}$", "", text)
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def build_numbered_evidence(evidence_pool: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    visible: List[Dict[str, Any]] = []
    number_map: Dict[int, str] = {}
    for number, raw in enumerate(evidence_pool, start=1):
        ev = dict(raw)
        evidence_id = str(ev.get("evidence_id") or "")
        number_map[number] = evidence_id
        visible.append({
            "number": number,
            "title": evidence_title(ev),
            "source_type": ev.get("source_type") or source_metadata(str(ev.get("source_tool")))["source_type"],
            "source": ev.get("source") or (ev.get("metadata") or {}).get("institution") or (ev.get("metadata") or {}).get("orgName"),
            "author": (ev.get("metadata") or {}).get("author"),
            "publish_date": ev.get("publish_date") or ev.get("publish_time"),
            "url": ev.get("url"),
            "url_status": "available" if ev.get("url") else "not_available",
            "quality": ev.get("quality") or ev.get("evidence_quality") or "medium",
            "directness": ev.get("directness") or "indirect",
            "content": clean_evidence_content(ev.get("content") or ev.get("content_preview"), max_chars=700),
        })
    return visible, number_map


def parse_answer_text(raw_text: Any) -> Tuple[str, str, str]:
    """Accept plain Markdown and old JSON, returning answer/mode/status."""
    text = str(raw_text or "").strip()
    if not text:
        return "", "plain_text", "empty"
    candidate = text
    if candidate.startswith("```json") and candidate.endswith("```"):
        candidate = candidate[7:-3].strip()
    if candidate.startswith("{"):
        try:
            parsed = json.loads(candidate)
            answer = parsed.get("answer") or "\n".join(parsed.get("answer_outline") or [])
            return str(answer).strip(), "json_fallback", "success" if answer else "empty"
        except (json.JSONDecodeError, TypeError, AttributeError):
            return text, "plain_text", "fallback"
    return text, "plain_text", "success"


def extract_used_evidence(answer: str, number_map: Mapping[int, str]) -> Tuple[List[int], List[str]]:
    numbers: List[int] = []
    for raw in re.findall(r"\[(\d+)\]", answer or ""):
        number = int(raw)
        if number in number_map and number not in numbers:
            numbers.append(number)
    return numbers, [number_map[n] for n in numbers if number_map.get(n)]


def derive_answer_status(stop_reason: str, missing_aspects: Sequence[Any], answer: str) -> str:
    if not answer:
        return "failed"
    if stop_reason in {"max_round_reached", "max_round_forced"}:
        return "forced"
    if missing_aspects or stop_reason in {"search_exhausted", "no_incremental_evidence", "partial_answer"}:
        return "partial"
    return "complete"


def choose_rerank_top_k(question_context: Mapping[str, Any], active_plan: Mapping[str, Any]) -> int:
    question_type = str(question_context.get("question_type") or "")
    entities = question_context.get("entities") or []
    must_cover = (active_plan.get("global_constraints") or {}).get("must_cover", []) or []
    sub_question_count = len(active_plan.get("sub_questions") or [])
    if question_type == "document_retrieval":
        return 20
    if sub_question_count >= 4 or len(entities) >= 4 or len(must_cover) >= 6:
        return 20
    if question_type in {"comparison", "investment_analysis", "company_analysis", "trend_analysis"}:
        return 10
    return 5
