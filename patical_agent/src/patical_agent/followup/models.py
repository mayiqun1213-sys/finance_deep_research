"""Pydantic models for Follow-up Planner.

The Follow-up Planner is called only when Evidence Assessor decides that
current evidence is insufficient and additional search is useful.

It consumes Evidence Assessor outputs, search history and existing evidence,
and emits a small number of targeted follow-up sub-questions. Each sub-question
keeps the same retrieval contract as Initial Planner:
  - question
  - query

This makes it compatible with the existing SearchEnv query_plan builder.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class MissingAspectForFollowup(BaseModel):
    """A core missing aspect produced by Evidence Assessor."""

    model_config = ConfigDict(extra="ignore")

    missing_id: str = Field(description="缺口编号，例如 M1、M2")
    sub_question_id: str | None = Field(
        default=None,
        description="对应的原始子问题编号；若是全局缺口可以为空",
    )
    aspect: str = Field(min_length=1, description="缺失信息的具体描述")
    reason: str = Field(default="", description="为什么该缺口会影响回答")
    priority: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="缺口优先级；high 表示必须优先补搜",
    )
    expected_evidence: str = Field(
        default="",
        description="期望补到的证据形态，例如具体数值、对比维度、公告事实、近期新闻等",
    )


class CoverageForFollowup(BaseModel):
    """Sub-question coverage summary from Evidence Assessor."""

    model_config = ConfigDict(extra="ignore")

    sub_question_id: str
    question: str = ""
    status: Literal["covered", "partial", "missing", "unknown"] = "unknown"
    covered_aspects: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)


class EvidenceBrief(BaseModel):
    """Compact evidence item used by Follow-up Planner to avoid redundant search."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str = ""
    doc_id: str = ""
    title: str = ""
    source_tool: str = ""
    publish_time: str | None = None
    sub_question_ids: list[str] = Field(default_factory=list)
    useful_aspects: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    content_snippet: str = Field(default="", description="Short content snippet, already truncated")


class SearchHistoryItem(BaseModel):
    """Previous search query and result summary."""

    model_config = ConfigDict(extra="ignore")

    round_id: int
    sub_question_id: str = ""
    query: str = ""
    returned_docs: int = 0
    top_titles: list[str] = Field(default_factory=list)
    notes: str = ""


class FollowupPlannerInput(BaseModel):
    """Input contract from Evidence Assessor to Follow-up Planner."""

    model_config = ConfigDict(extra="ignore")

    original_question: str = Field(min_length=1)
    normalized_question: str = Field(default="")
    current_date: str = Field(default="")
    current_round: int = Field(default=1, ge=1)
    max_rounds: int = Field(default=2, ge=1)

    question_type: str = Field(
        default="general",
        description="question_type inferred by Evidence Assessor, e.g. numeric_estimation/comparison/company_analysis",
    )
    answerability: str = Field(default="unknown")
    assessor_decision: Literal["answer", "search_more"] = "search_more"

    initial_sub_questions: list[dict] = Field(default_factory=list)
    coverage_by_sub_question: list[CoverageForFollowup] = Field(default_factory=list)
    missing_aspects: list[MissingAspectForFollowup] = Field(default_factory=list)
    selected_evidence: list[EvidenceBrief] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    search_history: list[SearchHistoryItem] = Field(default_factory=list)

    raw_assessment: dict = Field(default_factory=dict)


class FollowupSubQuestion(BaseModel):
    """A targeted follow-up retrieval task."""

    model_config = ConfigDict(extra="ignore")

    sub_question_id: str = Field(description="补搜子问题编号，例如 FU1、FU2")
    parent_sub_question_id: str | None = Field(
        default=None,
        description="来自哪个原始 SQ；全局缺口可为空",
    )
    target_missing_ids: list[str] = Field(
        default_factory=list,
        description="该补搜任务要解决的 missing_id 列表",
    )
    question: str = Field(min_length=1, description="补搜用的标准化子问题")
    query: str = Field(min_length=1, description="可直接用于检索的查询")
    expected_evidence: str = Field(default="", description="希望搜到什么证据")
    priority: Literal["high", "medium", "low"] = Field(default="medium")
    avoid_queries: list[str] = Field(
        default_factory=list,
        description="已有搜索中效果不好或重复的 query，供日志和训练使用",
    )
    rationale: str = Field(default="", description="为什么生成该补搜 query")


class FollowupPlannerOutput(BaseModel):
    """Output contract of Follow-up Planner."""

    model_config = ConfigDict(extra="ignore")

    should_search: bool = Field(
        default=True,
        description="是否还应该继续搜索；若没有高价值补搜方向则 false",
    )
    stop_reason: str = Field(
        default="",
        description="should_search=false 时说明原因，例如 max_round_reached/no_actionable_gap",
    )
    followup_sub_questions: list[FollowupSubQuestion] = Field(default_factory=list)
    global_focus: str = Field(default="", description="下一轮搜索的总体焦点")
    expected_gain: Literal["high", "medium", "low"] = "medium"
    rationale: str = Field(default="")

    def validate_non_empty_queries(self) -> bool:
        if not self.should_search:
            return True
        if not self.followup_sub_questions:
            return False
        for sq in self.followup_sub_questions:
            if not sq.question.strip():
                return False
            if not sq.query.strip():
                return False
        return True
