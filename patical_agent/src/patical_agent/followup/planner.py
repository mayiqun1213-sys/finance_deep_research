"""Follow-up Planner implementation."""

from __future__ import annotations

import inspect
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Optional

from .models import FollowupPlannerInput, FollowupPlannerOutput, FollowupSubQuestion
from .prompts import FOLLOWUP_PLANNER_SYSTEM_PROMPT, FOLLOWUP_PLANNER_USER_PROMPT

logger = logging.getLogger(__name__)


def parse_json_with_fallback(text: str, fallback: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Parse JSON from LLM output with code-fence fallback."""
    if not text:
        return fallback or {
            "should_search": False,
            "stop_reason": "empty_llm_output",
            "followup_sub_questions": [],
        }
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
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
    return fallback or {
        "should_search": False,
        "stop_reason": "json_parse_failed",
        "followup_sub_questions": [],
    }


def _json_dumps(obj: Any, max_chars: int = 8000) -> str:
    """Safe JSON dump with length cap."""
    try:
        text = json.dumps(obj, ensure_ascii=False, indent=2)
    except TypeError:
        text = json.dumps(str(obj), ensure_ascii=False)
    if len(text) > max_chars:
        return text[:max_chars] + "\n...TRUNCATED..."
    return text


@dataclass
class FollowupPlannerConfig:
    """Configuration for Follow-up Planner."""

    model: str = field(default_factory=lambda: os.environ.get("PLANNER_MODEL", "deepseek-v4-flash"))
    base_url: str = field(default_factory=lambda: os.environ.get("PLANNER_BASE_URL", ""))
    api_key: str = field(default_factory=lambda: os.environ.get("PLANNER_API_KEY", ""))
    max_tokens: int = 3000
    temperature: float = 0.0
    max_retries: int = 1
    response_format: Optional[Dict[str, Any]] = field(default_factory=lambda: {"type": "json_object"})
    max_followups: int = 3


class FollowupPlanner:
    """Generate targeted follow-up retrieval tasks from Evidence Assessor gaps.

    The class is OpenAI-compatible and can reuse the same client/API as InitialPlanner.
    """

    def __init__(self, client: Any, config: Optional[FollowupPlannerConfig] = None):
        self.client = client
        self.config = config or FollowupPlannerConfig()

    def plan(self, request: FollowupPlannerInput | Dict[str, Any]) -> FollowupPlannerOutput:
        """Generate a follow-up plan."""
        req = request if isinstance(request, FollowupPlannerInput) else FollowupPlannerInput(**request)
        req = self._precheck(req)
        if req.assessor_decision != "search_more":
            return FollowupPlannerOutput(
                should_search=False,
                stop_reason="assessor_decision_is_answer",
                expected_gain="low",
                rationale="Evidence Assessor did not request additional search.",
            )
        if req.current_round >= req.max_rounds:
            return FollowupPlannerOutput(
                should_search=False,
                stop_reason="max_round_reached",
                expected_gain="low",
                rationale="Current round has reached max_rounds.",
            )
        if not req.missing_aspects:
            return FollowupPlannerOutput(
                should_search=False,
                stop_reason="no_core_missing",
                expected_gain="low",
                rationale="No core missing aspects were provided.",
            )
        for attempt in range(self.config.max_retries + 1):
            try:
                raw = self._call_llm(req)
                output = self._parse_output(raw)
                return self._postprocess(output, req)
            except Exception as e:
                logger.warning("FollowupPlanner attempt %d failed: %s", attempt + 1, e)
                if attempt >= self.config.max_retries:
                    break
        return self._fallback(req)

    async def aplan(self, request: FollowupPlannerInput | Dict[str, Any]) -> FollowupPlannerOutput:
        """Async version."""
        req = request if isinstance(request, FollowupPlannerInput) else FollowupPlannerInput(**request)
        req = self._precheck(req)
        if req.assessor_decision != "search_more":
            return FollowupPlannerOutput(
                should_search=False,
                stop_reason="assessor_decision_is_answer",
                expected_gain="low",
                rationale="Evidence Assessor did not request additional search.",
            )
        if req.current_round >= req.max_rounds:
            return FollowupPlannerOutput(
                should_search=False,
                stop_reason="max_round_reached",
                expected_gain="low",
                rationale="Current round has reached max_rounds.",
            )
        if not req.missing_aspects:
            return FollowupPlannerOutput(
                should_search=False,
                stop_reason="no_core_missing",
                expected_gain="low",
                rationale="No core missing aspects were provided.",
            )
        for attempt in range(self.config.max_retries + 1):
            try:
                raw = await self._acall_llm(req)
                output = self._parse_output(raw)
                return self._postprocess(output, req)
            except Exception as e:
                logger.warning("FollowupPlanner async attempt %d failed: %s", attempt + 1, e)
                if attempt >= self.config.max_retries:
                    break
        return self._fallback(req)

    def _precheck(self, req: FollowupPlannerInput) -> FollowupPlannerInput:
        if not req.normalized_question:
            req.normalized_question = req.original_question
        if not req.current_date:
            req.current_date = date.today().isoformat()
        high_med = [m for m in req.missing_aspects if m.priority in {"high", "medium"}]
        if high_med:
            req.missing_aspects = high_med
        return req

    def _build_messages(self, req: FollowupPlannerInput) -> list[dict]:
        system = FOLLOWUP_PLANNER_SYSTEM_PROMPT.replace("{current_date}", req.current_date)
        user = FOLLOWUP_PLANNER_USER_PROMPT.format(
            original_question=req.original_question,
            normalized_question=req.normalized_question,
            current_round=req.current_round,
            max_rounds=req.max_rounds,
            question_type=req.question_type,
            answerability=req.answerability,
            assessor_decision=req.assessor_decision,
            initial_sub_questions_json=_json_dumps(req.initial_sub_questions),
            coverage_json=_json_dumps([c.model_dump() for c in req.coverage_by_sub_question]),
            missing_aspects_json=_json_dumps([m.model_dump() for m in req.missing_aspects]),
            selected_evidence_json=_json_dumps([e.model_dump() for e in req.selected_evidence]),
            limitations_json=_json_dumps(req.limitations),
            search_history_json=_json_dumps([h.model_dump() for h in req.search_history]),
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _call_llm(self, req: FollowupPlannerInput) -> str:
        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": self._build_messages(req),
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if self.config.response_format is not None:
            kwargs["response_format"] = self.config.response_format
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    async def _acall_llm(self, req: FollowupPlannerInput) -> str:
        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": self._build_messages(req),
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if self.config.response_format is not None:
            kwargs["response_format"] = self.config.response_format
        create_method = self.client.chat.completions.create
        if inspect.iscoroutinefunction(create_method):
            response = await create_method(**kwargs)
        else:
            import asyncio
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(None, lambda: create_method(**kwargs))
        return response.choices[0].message.content or ""

    def _parse_output(self, raw_text: str) -> FollowupPlannerOutput:
        if not raw_text or not raw_text.strip():
            raise ValueError("FollowupPlanner received empty LLM response")
        parsed = parse_json_with_fallback(raw_text)
        if "followup_sub_questions" not in parsed:
            parsed["followup_sub_questions"] = []
        # parse_json_with_fallback 返回的 fallback 带有 stop_reason 标记，
        # 说明 LLM 输出无法解析，应抛出异常让 retry loop 重试并最终进入 _fallback()
        if parsed.get("stop_reason") in ("empty_llm_output", "json_parse_failed"):
            raise ValueError(
                f"FollowupPlanner LLM output unparseable: {parsed.get('stop_reason')}"
            )
        return FollowupPlannerOutput(**parsed)

    def _postprocess(self, output: FollowupPlannerOutput, req: FollowupPlannerInput) -> FollowupPlannerOutput:
        # prompt 不再要求 LLM 输出 should_search，但如果 LLM 仍然输出 should_search=False，
        # 不直接返回空查询，而是 fallback 到基于 missing_aspects 的确定性补搜。
        if not output.should_search:
            logger.warning(
                "FollowupPlanner LLM output should_search=False (stop_reason=%s), falling back to deterministic",
                output.stop_reason,
            )
            return self._fallback(req)
        output.followup_sub_questions = output.followup_sub_questions[: self.config.max_followups]
        for i, sq in enumerate(output.followup_sub_questions):
            sq.sub_question_id = f"FU{i + 1}"
        seen_queries = set()
        history_queries = set()
        for h in req.search_history:
            if h.query:
                history_queries.add(h.query.strip())
        filtered = []
        for sq in output.followup_sub_questions:
            key = sq.query.strip()
            if key in seen_queries:
                continue
            seen_queries.add(key)
            if sq.query.strip() in history_queries:
                sq.avoid_queries = sorted(set(sq.avoid_queries + [sq.query]))
                if not sq.expected_evidence.strip():
                    continue
            filtered.append(sq)
        output.followup_sub_questions = filtered
        if not output.followup_sub_questions:
            # LLM 生成的 query 全部被去重过滤，使用确定性 fallback 确保始终有补搜 query
            logger.warning(
                "FollowupPlanner all %d queries filtered (history_duplicates), falling back to deterministic",
                len(output.followup_sub_questions) if hasattr(output, '_raw_count') else 0,
            )
            return self._fallback(req)
        return output

    def _fallback(self, req: FollowupPlannerInput) -> FollowupPlannerOutput:
        """Deterministic fallback: convert top missing aspects to search queries."""
        followups = []
        for idx, m in enumerate(req.missing_aspects[: self.config.max_followups]):
            entity_context = req.normalized_question or req.original_question
            aspect = m.aspect.strip()
            expected = m.expected_evidence or m.reason or "补齐核心缺失证据"
            question = f"{entity_context} 中关于 {aspect} 的具体证据是什么？"
            query = question
            followups.append(FollowupSubQuestion(
                sub_question_id=f"FU{idx + 1}",
                parent_sub_question_id=m.sub_question_id,
                target_missing_ids=[m.missing_id],
                question=question,
                query=query,
                expected_evidence=expected,
                priority=m.priority,
                rationale="Fallback generated from Evidence Assessor missing_aspects.",
            ))
        return FollowupPlannerOutput(
            should_search=bool(followups),
            stop_reason="" if followups else "no_actionable_gap",
            followup_sub_questions=followups,
            global_focus="；".join(m.aspect for m in req.missing_aspects[: self.config.max_followups]),
            expected_gain="medium" if followups else "low",
            rationale="Fallback follow-up plan generated without LLM or after LLM failure.",
        )


def build_followup_planner_node(planner: FollowupPlanner) -> callable:
    """Build a LangGraph-compatible follow-up planner node."""

    async def followup_planner_node(state: Dict[str, Any]) -> Dict[str, Any]:
        assessment = state.get("evidence_assessment") or {}
        request = build_followup_input_from_state(state, assessment)
        output = await planner.aplan(request)
        return {
            "followup_plan": output.model_dump(),
            "followup_sub_questions": [sq.model_dump() for sq in output.followup_sub_questions],
            "should_search": output.should_search,
            "stop_reason": output.stop_reason,
        }

    return followup_planner_node


def build_followup_input_from_state(
    state: Dict[str, Any],
    assessment: Dict[str, Any] | None = None,
) -> FollowupPlannerInput:
    """Adapter from agent/eval state to FollowupPlannerInput."""
    assessment = assessment or state.get("evidence_assessment") or {}

    def _as_missing(item: Any, idx: int) -> dict:
        if isinstance(item, dict):
            return {
                "missing_id": item.get("missing_id") or item.get("id") or f"M{idx + 1}",
                "sub_question_id": item.get("sub_question_id"),
                "aspect": item.get("aspect") or item.get("missing_aspect") or item.get("description") or str(item),
                "reason": item.get("reason") or "",
                "priority": item.get("priority") or "medium",
                "expected_evidence": item.get("expected_evidence") or "",
            }
        return {"missing_id": f"M{idx + 1}", "aspect": str(item), "priority": "medium"}

    missing_raw = assessment.get("missing_aspects") or []
    missing = [_as_missing(x, i) for i, x in enumerate(missing_raw)]
    return FollowupPlannerInput(
        original_question=state.get("original_question") or state.get("user_question") or "",
        normalized_question=state.get("normalized_question") or state.get("planner_output", {}).get("normalized_question", ""),
        current_date=state.get("current_date") or "",
        current_round=state.get("current_round", 1),
        max_rounds=state.get("max_rounds", 2),
        question_type=assessment.get("question_type", "general"),
        answerability=assessment.get("answerability", "unknown"),
        assessor_decision=assessment.get("decision", "search_more"),
        initial_sub_questions=state.get("sub_questions") or state.get("planner_output", {}).get("sub_questions", []),
        coverage_by_sub_question=assessment.get("coverage_by_sub_question") or [],
        missing_aspects=missing,
        selected_evidence=assessment.get("selected_evidence") or [],
        limitations=assessment.get("limitations") or [],
        search_history=state.get("search_history") or [],
        raw_assessment=assessment,
    )
