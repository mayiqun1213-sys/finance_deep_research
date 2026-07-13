"""Evidence Assessor implementation.

This module is intentionally independent from SearchEnv/Reranker internals.
It accepts dictionaries or SearchResult-like objects, normalizes them, and returns
structured Pydantic output.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Iterable, List, Optional

from .models import (
    AssessorSubQuestion,
    CandidateDocument,
    EvidenceAssessorInput,
    EvidenceAssessorOutput,
    EvidenceAssessorStateUpdate,
    FollowupQuery,
    SelectedEvidence,
    SubQuestionCoverage,
)
from .prompts import EVIDENCE_ASSESSOR_SYSTEM_PROMPT, EVIDENCE_ASSESSOR_USER_PROMPT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def parse_json_with_fallback(text: str, fallback: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Parse JSON from LLM output with markdown code fence extraction."""
    text = text or ""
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

    return fallback or {}


def _to_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return getattr(obj, "__dict__", {}) or {}


def _as_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class EvidenceAssessorConfig:
    model: str = field(default_factory=lambda: os.environ.get("EVIDENCE_ASSESSOR_MODEL", "deepseek-v4-flash"))
    base_url: str = field(default_factory=lambda: os.environ.get("EVIDENCE_ASSESSOR_BASE_URL", os.environ.get("PLANNER_BASE_URL", "")))
    api_key: str = field(default_factory=lambda: os.environ.get("EVIDENCE_ASSESSOR_API_KEY", os.environ.get("PLANNER_API_KEY", "")))
    max_tokens: int = 3000
    temperature: float = 0.0
    max_retries: int = 1
    response_format: Optional[Dict[str, Any]] = field(default_factory=lambda: {"type": "json_object"})

    # Prompt compaction
    max_documents: int = 20
    max_content_chars: int = 700
    max_title_chars: int = 120

    # Conservative heuristic fallback thresholds
    min_docs_for_answer: int = 5
    min_selected_evidence_for_answer: int = 3


# ---------------------------------------------------------------------------
# Assessor
# ---------------------------------------------------------------------------


class EvidenceAssessor:
    """LLM-based evidence selector and sufficiency judge."""

    def __init__(self, client: Any, config: Optional[EvidenceAssessorConfig] = None):
        self.client = client
        self.config = config or EvidenceAssessorConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assess(
        self,
        *,
        original_question: str,
        documents: Iterable[Any],
        sub_questions: Iterable[Any] | None = None,
        normalized_question: str = "",
        current_date: str | None = None,
        current_round: int = 1,
        max_rounds: int = 2,
    ) -> EvidenceAssessorOutput:
        """Assess whether candidate documents are sufficient to answer."""
        request = self._build_input(
            original_question=original_question,
            normalized_question=normalized_question,
            sub_questions=sub_questions or [],
            documents=documents,
            current_date=current_date or date.today().isoformat(),
            current_round=current_round,
            max_rounds=max_rounds,
        )

        if not request.documents:
            return self._fallback_assessment(request, reason="no candidate documents")

        # Phase 1: try with response_format (json_object)
        for attempt in range(self.config.max_retries + 1):
            try:
                raw_output = self._call_llm(request, use_response_format=True)
                return self._parse_output(raw_output, request)
            except Exception as e:
                logger.warning(
                    "EvidenceAssessor attempt %d/%d failed: %s",
                    attempt + 1,
                    self.config.max_retries + 1,
                    e,
                )
                if attempt >= self.config.max_retries:
                    break

        # Phase 2: retry without response_format (some models don't support json_object)
        for attempt in range(self.config.max_retries + 1):
            try:
                raw_output = self._call_llm(request, use_response_format=False)
                return self._parse_output(raw_output, request)
            except Exception as e:
                logger.warning(
                    "EvidenceAssessor retry without json_object %d/%d failed: %s",
                    attempt + 1,
                    self.config.max_retries + 1,
                    e,
                )
                if attempt >= self.config.max_retries:
                    break

        return self._fallback_assessment(request, reason="llm parse/call failure")

    async def aassess(
        self,
        *,
        original_question: str,
        documents: Iterable[Any],
        sub_questions: Iterable[Any] | None = None,
        normalized_question: str = "",
        current_date: str | None = None,
        current_round: int = 1,
        max_rounds: int = 2,
    ) -> EvidenceAssessorOutput:
        """Async version of assess()."""
        request = self._build_input(
            original_question=original_question,
            normalized_question=normalized_question,
            sub_questions=sub_questions or [],
            documents=documents,
            current_date=current_date or date.today().isoformat(),
            current_round=current_round,
            max_rounds=max_rounds,
        )

        if not request.documents:
            return self._fallback_assessment(request, reason="no candidate documents")

        # Phase 1: try with response_format (json_object)
        for attempt in range(self.config.max_retries + 1):
            try:
                raw_output = await self._acall_llm(request, use_response_format=True)
                return self._parse_output(raw_output, request)
            except Exception as e:
                logger.warning(
                    "EvidenceAssessor async attempt %d/%d failed: %s",
                    attempt + 1,
                    self.config.max_retries + 1,
                    e,
                )
                if attempt >= self.config.max_retries:
                    break

        # Phase 2: retry without response_format
        for attempt in range(self.config.max_retries + 1):
            try:
                raw_output = await self._acall_llm(request, use_response_format=False)
                return self._parse_output(raw_output, request)
            except Exception as e:
                logger.warning(
                    "EvidenceAssessor async retry without json_object %d/%d failed: %s",
                    attempt + 1,
                    self.config.max_retries + 1,
                    e,
                )
                if attempt >= self.config.max_retries:
                    break

        return self._fallback_assessment(request, reason="llm parse/call failure")

    def to_state_update(self, output: EvidenceAssessorOutput) -> EvidenceAssessorStateUpdate:
        return EvidenceAssessorStateUpdate(
            evidence_assessment=output,
            selected_evidence_ids=[e.evidence_id for e in output.selected_evidence],
            missing_aspects=output.missing_aspects,
            followup_queries=output.followup_queries,
            next_action=output.decision,
        )

    # ------------------------------------------------------------------
    # Input normalization
    # ------------------------------------------------------------------

    def _build_input(
        self,
        *,
        original_question: str,
        normalized_question: str,
        sub_questions: Iterable[Any],
        documents: Iterable[Any],
        current_date: str,
        current_round: int,
        max_rounds: int,
    ) -> EvidenceAssessorInput:
        sqs = [self._normalize_sub_question(sq, i) for i, sq in enumerate(sub_questions or [])]
        docs = [self._normalize_document(doc, i) for i, doc in enumerate(documents or [])]
        docs = docs[: self.config.max_documents]
        return EvidenceAssessorInput(
            original_question=(original_question or "").strip(),
            normalized_question=(normalized_question or original_question or "").strip(),
            current_date=current_date,
            current_round=current_round,
            max_rounds=max_rounds,
            sub_questions=sqs,
            documents=docs,
        )

    def _normalize_sub_question(self, sq: Any, index: int) -> AssessorSubQuestion:
        d = _to_dict(sq)
        return AssessorSubQuestion(
            sub_question_id=str(d.get("sub_question_id") or f"SQ{index + 1}"),
            question=str(d.get("question") or ""),
            keyword_query=str(d.get("keyword_query") or ""),
            semantic_query=str(d.get("semantic_query") or ""),
        )

    def _normalize_document(self, doc: Any, index: int) -> CandidateDocument:
        d = _to_dict(doc)
        content = str(d.get("content") or "")[: self.config.max_content_chars]
        title = str(d.get("title") or "")[: self.config.max_title_chars]
        doc_id = str(d.get("doc_id") or d.get("id") or d.get("url") or f"DOC{index + 1}")
        subq = d.get("sub_question_ids") or d.get("sub_questions") or []
        if isinstance(subq, str):
            subq = [subq]
        return CandidateDocument(
            evidence_id=f"E{index + 1}",
            doc_id=doc_id,
            title=title,
            content=content,
            source_tool=str(d.get("source_tool") or ""),
            source_type=str(d.get("source_type") or d.get("data_type") or ""),
            sub_question_ids=[str(x) for x in subq],
            rerank_score=_as_float(d.get("rerank_score")),
            raw_score=_as_float(d.get("raw_score")),
            publish_time=d.get("publish_time") or d.get("date"),
            url=d.get("url"),
        )

    # ------------------------------------------------------------------
    # Prompt + LLM
    # ------------------------------------------------------------------

    def _build_messages(self, request: EvidenceAssessorInput) -> list[dict[str, str]]:
        sub_questions_json = json.dumps(
            [sq.model_dump() for sq in request.sub_questions],
            ensure_ascii=False,
            indent=2,
        )
        docs_json = json.dumps(
            [doc.model_dump() for doc in request.documents],
            ensure_ascii=False,
            indent=2,
        )
        user = EVIDENCE_ASSESSOR_USER_PROMPT.format(
            current_date=request.current_date or "",
            current_round=request.current_round,
            max_rounds=request.max_rounds,
            original_question=request.original_question,
            normalized_question=request.normalized_question,
            sub_questions_json=sub_questions_json,
            documents_json=docs_json,
            num_documents=len(request.documents),
        )
        return [
            {"role": "system", "content": EVIDENCE_ASSESSOR_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    def _call_llm(self, request: EvidenceAssessorInput, use_response_format: bool = True) -> str:
        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": self._build_messages(request),
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if use_response_format and self.config.response_format is not None:
            kwargs["response_format"] = self.config.response_format
        response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        if not content.strip():
            logger.warning(
                "EvidenceAssessor _call_llm: empty response (finish_reason=%s)",
                getattr(response.choices[0], "finish_reason", "unknown"),
            )
        else:
            logger.debug(
                "EvidenceAssessor _call_llm: response length=%d, preview=%s...",
                len(content), content[:200],
            )
        return content

    async def _acall_llm(self, request: EvidenceAssessorInput, use_response_format: bool = True) -> str:
        import asyncio

        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": self._build_messages(request),
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if use_response_format and self.config.response_format is not None:
            kwargs["response_format"] = self.config.response_format

        create_method = self.client.chat.completions.create
        if inspect.iscoroutinefunction(create_method):
            response = await create_method(**kwargs)
        else:
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(None, lambda: create_method(**kwargs))
        return response.choices[0].message.content or ""

    # ------------------------------------------------------------------
    # Output parsing + fallback
    # ------------------------------------------------------------------

    def _parse_output(self, raw_text: str, request: EvidenceAssessorInput) -> EvidenceAssessorOutput:
        parsed = parse_json_with_fallback(raw_text)
        if not parsed:
            raise ValueError("empty or invalid JSON output")

        # Ensure required list fields exist
        parsed.setdefault("selected_evidence", [])
        parsed.setdefault("coverage_by_sub_question", [])
        parsed.setdefault("missing_aspects", [])
        parsed.setdefault("followup_queries", [])
        parsed.setdefault("limitations", [])

        # Patch selected_evidence items with defaults
        doc_by_eid = {doc.evidence_id: doc for doc in request.documents}
        for item in parsed["selected_evidence"]:
            if not isinstance(item, dict):
                continue
            eid = item.get("evidence_id")
            if not eid:
                continue
            item.setdefault("support_level", "medium")
            item.setdefault("useful_aspects", [])
            item.setdefault("limitations", [])
            item.setdefault("sub_question_ids", [])
            doc = doc_by_eid.get(eid)
            if doc:
                item.setdefault("doc_id", doc.doc_id)
                item.setdefault("title", doc.title)
                if not item.get("sub_question_ids"):
                    item["sub_question_ids"] = doc.sub_question_ids

        # Patch coverage_by_sub_question items with defaults
        for item in parsed["coverage_by_sub_question"]:
            if not isinstance(item, dict):
                continue
            item.setdefault("sub_question_id", "")
            item.setdefault("status", "unknown")
            item.setdefault("supporting_evidence_ids", [])
            item.setdefault("covered_aspects", [])
            item.setdefault("missing_aspects", [])

        # Patch followup_queries items with defaults
        for item in parsed["followup_queries"]:
            if not isinstance(item, dict):
                continue
            item.setdefault("query", "")
            item.setdefault("reason", "")
            item.setdefault("priority", "medium")

        # Remove followup_queries with empty query
        parsed["followup_queries"] = [
            q for q in parsed["followup_queries"]
            if isinstance(q, dict) and q.get("query", "").strip()
        ]

        try:
            output = EvidenceAssessorOutput.model_validate(parsed)
        except Exception as e:
            logger.warning(
                "EvidenceAssessor model_validate failed: %s. parsed keys: %s",
                e, list(parsed.keys()),
            )
            raise

        # Safety: do not answer with zero evidence unless final round.
        if output.decision == "answer" and not output.selected_evidence and request.current_round < request.max_rounds:
            output.decision = "search_more"
            output.answerability = "low"
            output.confidence = min(output.confidence, 0.4)
            output.missing_aspects.append("未选择任何可支撑回答的证据")
            output.rationale = "未选择证据，保守进入下一轮搜索。"

        return output

    def _fallback_assessment(self, request: EvidenceAssessorInput, reason: str) -> EvidenceAssessorOutput:
        """Conservative fallback when LLM fails.

        It should avoid over-answering. It only returns answer on final round or
        when there are enough documents covering most sub-questions.
        """
        docs = request.documents
        sqs = request.sub_questions
        selected_docs = docs[: min(len(docs), self.config.min_selected_evidence_for_answer)]
        selected = [
            SelectedEvidence(
                evidence_id=d.evidence_id,
                doc_id=d.doc_id,
                title=d.title,
                sub_question_ids=d.sub_question_ids,
                support_level="weak",
                useful_aspects=["候选证据与问题主题相关，但未经 LLM 细粒度验证"],
                limitations=["fallback 判断，未完成字段级充分性校验"],
            )
            for d in selected_docs
        ]

        coverage: list[SubQuestionCoverage] = []
        for sq in sqs:
            support_ids = [d.evidence_id for d in docs if sq.sub_question_id in d.sub_question_ids]
            status = "partial" if support_ids else "missing"
            coverage.append(
                SubQuestionCoverage(
                    sub_question_id=sq.sub_question_id,
                    status=status,
                    supporting_evidence_ids=support_ids[:5],
                    covered_aspects=["存在相关候选文档"] if support_ids else [],
                    missing_aspects=[] if support_ids else ["该子问题缺少候选证据"],
                )
            )

        enough_docs = len(docs) >= self.config.min_docs_for_answer
        most_sq_have_docs = bool(sqs) and sum(1 for c in coverage if c.supporting_evidence_ids) >= max(1, int(len(sqs) * 0.8))
        can_answer = request.current_round >= request.max_rounds or (enough_docs and most_sq_have_docs and not sqs)

        missing = [m for c in coverage for m in c.missing_aspects]
        if not missing:
            missing = ["证据充分性未通过 LLM 校验，建议补充字段级判断"]

        return EvidenceAssessorOutput(
            decision="answer" if can_answer else "search_more",
            answerability="medium" if can_answer else "low",
            confidence=0.45 if can_answer else 0.25,
            question_type="other",
            selected_evidence=selected,
            coverage_by_sub_question=coverage,
            missing_aspects=missing,
            followup_queries=[
                FollowupQuery(
                    sub_question_id=None,
                    query=request.normalized_question or request.original_question,
                    reason="fallback：重新检索以确认关键字段和证据充分性",
                    priority="medium",
                )
            ] if not can_answer else [],
            limitations=[f"EvidenceAssessor fallback: {reason}"],
            rationale=f"Fallback assessment used because {reason}.",
        )


# ---------------------------------------------------------------------------
# LangGraph-style node factory
# ---------------------------------------------------------------------------


def build_evidence_assessor_node(assessor: EvidenceAssessor):
    """Build a LangGraph-compatible async node.

    Expected state keys:
      - original_question
      - current_date
      - current_round / max_rounds
      - planner_output or normalized_question + sub_questions
      - rerank_results.documents or documents
    """

    async def evidence_assessor_node(state: Dict[str, Any]) -> Dict[str, Any]:
        planner_output = state.get("planner_output") or {}
        rerank_results = state.get("rerank_results") or {}
        documents = state.get("documents") or rerank_results.get("documents") or []
        sub_questions = state.get("sub_questions") or planner_output.get("sub_questions") or []
        normalized_question = (
            state.get("normalized_question")
            or planner_output.get("normalized_question")
            or planner_output.get("rerank_query")
            or state.get("original_question", "")
        )

        output = await assessor.aassess(
            original_question=state.get("original_question", ""),
            normalized_question=normalized_question,
            sub_questions=sub_questions,
            documents=documents,
            current_date=state.get("current_date"),
            current_round=int(state.get("current_round", 1)),
            max_rounds=int(state.get("max_rounds", 2)),
        )
        update = assessor.to_state_update(output)
        return update.model_dump()

    return evidence_assessor_node
