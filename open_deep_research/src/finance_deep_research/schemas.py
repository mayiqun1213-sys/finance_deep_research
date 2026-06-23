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

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


# Tool query value type - can be string, list of strings, or null
ToolQueryValue = Optional[Union[str, List[str]]]


SCHEMA_VERSION = "3.0"


class StrictContract(BaseModel):
    """Base class for persisted node contracts."""

    model_config = ConfigDict(extra="forbid")


class QueryPair(StrictContract):
    """The only two queries an LLM planner is allowed to generate."""

    semantic_query: str
    keyword_query: str


class PlannedSearchTarget(StrictContract):
    """One retrieval objective independent of concrete search endpoints."""

    sub_question_id: str
    sub_question: str
    query_pair: QueryPair
    target_missing: List[str] = Field(default_factory=list)


class InitialPlannerOutput(StrictContract):
    """Persisted output contract of the initial planner."""

    schema_version: str = SCHEMA_VERSION
    question_type: Literal[
        "document_retrieval", "fact_lookup", "trend_analysis", "company_analysis",
        "comparison", "investment_analysis", "policy_analysis"
    ] = "fact_lookup"
    entities: List[str] = Field(default_factory=list)
    time_scope: str = ""
    sub_questions: List[PlannedSearchTarget] = Field(min_length=1, max_length=6)
    constraints: Dict[str, Any] = Field(default_factory=dict)
    hypotheses_to_verify: List[str] = Field(default_factory=list)
    output_requirements: Dict[str, bool] = Field(default_factory=dict)


class SearchNodeInput(StrictContract):
    schema_version: str = SCHEMA_VERSION
    round_id: int
    active_plan: Dict[str, Any]
    top_k_per_tool: int


class SearchNodeOutput(StrictContract):
    schema_version: str = SCHEMA_VERSION
    round_id: int
    results_by_sub_question: Dict[str, List[Dict[str, Any]]]


class RerankNodeOutput(StrictContract):
    schema_version: str = SCHEMA_VERSION
    round_id: int
    diverse_candidates_by_sub_question: Dict[str, List[Dict[str, Any]]]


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
    """Canonical planner contract shared by initial and follow-up planners."""

    sub_question_id: str
    sub_question: str
    query_pair: QueryPair
    parent_sub_question_id: Optional[str] = None
    target_missing: List[str] = Field(default_factory=list)
    why_previous_search_failed: Optional[str] = None
    strategy_change: Optional[str] = None


class LightEvidence(BaseModel):
    """Lightweight evidence stored in evidence_pool after Evidence Assessor.

    用于 finance_deep_research 实际 evidence_pool 存储结构。
    """

    evidence_id: str
    source_doc_id: str
    source_tool: str
    source: Optional[str] = None
    source_type: Optional[str] = None
    retrieval_mode: Optional[str] = None
    source_sub_question_id: str
    supporting_sub_question_ids: List[str] = Field(default_factory=list)

    document_index: Optional[int] = None
    rerank_score: Optional[float] = None
    title: Optional[str] = None
    content: str = ""
    reason_to_keep: Optional[str] = None
    publish_time: Optional[str] = None
    publish_date: Optional[str] = None
    url: Optional[str] = None
    url_status: str = "not_available"
    canonical_doc_key: Optional[str] = None
    source_access: Optional[Literal["internal", "external", "unknown"]] = None
    quality: Literal["high", "medium", "low"] = "medium"
    role: Literal["primary", "supporting", "background", "contradictory"] = "supporting"
    directness: Literal["direct", "indirect", "inferred"] = "indirect"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CoverageStatus(BaseModel):
    """Coverage status for a sub-question.

    对外 status 统一使用：covered / partial / missing。
    """

    sub_question_id: str
    status: str  # covered / partial / missing
    reason: Optional[str] = None
    missing_reason: Optional[str] = None
    limitation: Optional[str] = None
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
    stop_reason: Optional[str] = None  # evidence_sufficient / search_exhausted / max_round_reached / null
    search_feasibility: Optional[Dict[str, Any]] = None
    followup: Optional[Dict[str, Any]] = None


class DiscardedDoc(BaseModel):
    """Discarded document from evidence selector."""

    doc_id: str
    source_tool: str
    discard_reason: str


class FinalAnswer(BaseModel):
    """Final answer output."""

    schema_version: str = SCHEMA_VERSION
    answer: str = ""
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    used_evidence_ids: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    parse_mode: Literal["plain_text", "json_fallback"] = "plain_text"
    parse_status: str = "success"


class TrajectoryRecord(BaseModel):
    """Record for trajectory tracking."""

    stage: str
    round_id: int
    timestamp: Optional[str] = None
    state_snapshot: Optional[Dict[str, Any]] = None
    action: Optional[Dict[str, Any]] = None
    observation: Optional[Dict[str, Any]] = None
