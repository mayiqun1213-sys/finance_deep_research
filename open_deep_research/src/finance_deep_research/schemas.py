"""Schema definitions for Finance Deep Research Agent.

修改说明（按技术文档重构）：
- 删除 SufficiencyJudgement（deprecated）
- 删除 EvidenceSelectionResult 和 Evidence（被 SelectedEvidence + LightEvidence 替代）
- 新增 MissingAspect：结构化缺失信息
- 新增 SearchTask：Follow-up Planner 输出
- 新增 PlannedSubQuestion.priority：core / optional
- EvidenceAssessorJudgement.missing 改为结构化 MissingAspect 列表
- FinalAnswer 新增 answer 字段
"""

from typing import Any, Dict, List, Optional, Union, Literal
from pydantic import BaseModel, Field


# Tool query value type - can be string, list of strings, or null
ToolQueryValue = Optional[Union[str, List[str]]]


class MissingAspect(BaseModel):
    """结构化缺失信息，由 Evidence Assessor 输出。

    Follow-up Planner 直接消费此结构，不再需要 query_requirements 中间字段。
    """

    sub_question_id: str
    description: str
    priority: Literal["core", "optional"]
    coverage_status: Literal["partial", "not_covered"]


class SearchTask(BaseModel):
    """Follow-up Planner 输出的搜索任务。

    替代之前的 sub_questions 输出，每个任务绑定到一个已有的逻辑子问题。
    """

    sub_question_id: str
    target_missing: str
    strategy: str  # official_report / financial_metric / business_update / management_statement 等
    keyword_query: str
    semantic_query: str


class SearchResult(BaseModel):
    """Search result from a finance search tool."""

    doc_id: str
    source_tool: str
    sub_question_id: str
    query: str

    title: Optional[str] = None
    content: str
    source: Optional[str] = None
    publish_time: Optional[str] = None
    url: Optional[str] = None

    raw_score: Optional[float] = None
    rerank_score: Optional[float] = None

    metadata: Dict[str, Any] = Field(default_factory=dict)


class SubQuestionPlan(BaseModel):
    """Sub-question plan with tool queries."""

    sub_question_id: str
    sub_question: str
    priority: Literal["core", "optional"] = "core"
    tool_queries: Dict[str, ToolQueryValue]


class LightEvidence(BaseModel):
    """Lightweight evidence stored in evidence_pool after Evidence Assessor.

    用于 finance_deep_research 实际 evidence_pool 存储结构。
    """

    evidence_id: str
    source_doc_id: str
    source_tool: str
    source_sub_question_id: str

    document_index: Optional[int] = None
    rerank_score: Optional[float] = None
    title: Optional[str] = None
    content_preview: Optional[str] = None
    reason_to_keep: Optional[str] = None
    publish_time: Optional[str] = None
    url: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CoverageStatus(BaseModel):
    """Coverage status for a sub-question.

    status 统一使用：covered / partial / not_covered
    """

    sub_question_id: str
    status: str  # covered / partial / not_covered
    priority: Literal["core", "optional"] = "core"
    missing_entities: List[str] = Field(default_factory=list)


class SelectedEvidence(BaseModel):
    """Selected evidence for a sub-question from Evidence Assessor.

    按技术文档：只保留 sub_question_id 和 indices。
    """

    sub_question_id: str
    indices: List[int] = Field(default_factory=list)


class EvidenceAssessorJudgement(BaseModel):
    """Normalized judgement from Evidence Assessor.

    按技术文档：action + selected + coverage + structured missing_aspects + stop_reason。
    """

    action: str  # search / answer
    selected: List[SelectedEvidence] = Field(default_factory=list)
    retained_evidence_ids: List[str] = Field(default_factory=list)
    coverage: List[CoverageStatus] = Field(default_factory=list)
    missing_aspects: List[MissingAspect] = Field(default_factory=list)
    stop_reason: Optional[str] = None  # core_covered / non_core_missing / data_unavailable / no_increment / query_exhausted / max_round_forced


class DiscardedDoc(BaseModel):
    """Discarded document from evidence selector."""

    doc_id: str
    source_tool: str
    discard_reason: str


class FinalAnswer(BaseModel):
    """Final answer output with natural language answer."""

    answer: str = ""
    evidence_pool: List[LightEvidence] = Field(default_factory=list)
    used_evidence_ids: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class TrajectoryRecord(BaseModel):
    """Record for trajectory tracking."""

    stage: str
    round_id: int
    timestamp: Optional[str] = None
    state_snapshot: Optional[Dict[str, Any]] = None
    action: Optional[Dict[str, Any]] = None
    observation: Optional[Dict[str, Any]] = None
