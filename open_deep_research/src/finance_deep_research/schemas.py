"""Schema definitions for Finance Deep Research Agent.

修改说明（按技术文档重构）：
- 删除 SufficiencyJudgement（deprecated）
- 删除 EvidenceSelectionResult 和 Evidence（被 SelectedEvidence + LightEvidence 替代）
- 精简 ToolQueryPlan：删除 question 重复字段
- 精简 CoverageStatus：删除 reason、round_id、is_active、supporting_evidence_ids
- 精简 SelectedEvidence：删除 evidence_quality、evidence_roles、reasons、supporting_evidence_ids
- 精简 EvidenceAssessorJudgement：只保留 action、selected、coverage、missing
- 精简 FinalAnswer：删除 answer_outline
"""

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


# Tool query value type - can be string, list of strings, or null
ToolQueryValue = Optional[Union[str, List[str]]]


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
    missing_entities: List[str] = Field(default_factory=list)


class SelectedEvidence(BaseModel):
    """Selected evidence for a sub-question from Evidence Assessor.

    按技术文档：只保留 sub_question_id 和 indices。
    """

    sub_question_id: str
    indices: List[int] = Field(default_factory=list)


class EvidenceAssessorJudgement(BaseModel):
    """Normalized judgement from Evidence Assessor.

    按技术文档：只保留 action、selected、retained_evidence_ids、coverage、missing。
    """

    action: str  # search / answer
    selected: List[SelectedEvidence] = Field(default_factory=list)
    retained_evidence_ids: List[str] = Field(default_factory=list)
    coverage: List[CoverageStatus] = Field(default_factory=list)
    missing: List[str] = Field(default_factory=list)  # 仅核心缺口
    stop_reason: Optional[str] = None  # evidence_sufficient / max_round_forced / null


class DiscardedDoc(BaseModel):
    """Discarded document from evidence selector."""

    doc_id: str
    source_tool: str
    discard_reason: str


class FinalAnswer(BaseModel):
    """Final answer output."""

    evidence_pool: List[LightEvidence] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class TrajectoryRecord(BaseModel):
    """Record for trajectory tracking."""

    stage: str
    round_id: int
    timestamp: Optional[str] = None
    state_snapshot: Optional[Dict[str, Any]] = None
    action: Optional[Dict[str, Any]] = None
    observation: Optional[Dict[str, Any]] = None
