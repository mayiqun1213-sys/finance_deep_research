"""Schema definitions for Finance Deep Research Agent."""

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
    reason: str
    tool_queries: Dict[str, ToolQueryValue]


class ToolQueryPlan(BaseModel):
    """Query plan from the planner."""

    action: str = "search"
    normalized_question: str
    question_type: str
    intent: Optional[str] = None
    entities: List[Dict[str, Any]] = Field(default_factory=list)
    time_scope: Optional[str] = None
    decomposition_needed: bool = True
    sub_questions: List[SubQuestionPlan]
    global_constraints: Dict[str, Any] = Field(default_factory=dict)


class LightEvidence(BaseModel):
    """Lightweight evidence stored in evidence_pool after Evidence Assessor.

    用于 finance_deep_research 实际 evidence_pool 存储结构。
    与 Evidence Assessor 输出字段一致，避免 schema 校验失败。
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


class Evidence(BaseModel):
    """Evidence extracted from search results."""

    evidence_id: str
    source_doc_id: str
    source_tool: str
    sub_question_id: str

    support_level: int  # 1-5, higher means more supportive
    evidence_type: str  # fact/data/opinion/event/announcement/risk/background

    key_facts: List[str]
    compressed_evidence: str
    supported_claim: str

    time_info: Optional[str] = None
    reason_to_keep: Optional[str] = None


class CoverageStatus(BaseModel):
    """Coverage status for a sub-question.

    status 统一使用：
    - covered
    - partially_covered
    - uncovered
    - resolved（仅用于累计 coverage_state，不要求 LLM 直接输出）
    """

    sub_question_id: str
    status: str
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    reason: str
    round_id: Optional[int] = None
    is_active: bool = True


class QueryRequirements(BaseModel):
    """Query generation requirements for next round search.

    当 Evidence Assessor 判断 action=search 时，输出此约束条件。
    Follow-up Query Planner 根据此约束生成具体 query。
    """

    entities: List[str] = Field(default_factory=list)  # 下一轮需要重点检索的实体
    time_scope: Optional[str] = None  # 下一轮检索需要关注的时间范围
    missing_info_types: List[str] = Field(default_factory=list)  # 缺失的信息类型
    preferred_sources: List[str] = Field(default_factory=list)  # 建议优先使用的数据源
    must_cover: List[str] = Field(default_factory=list)  # 下一轮必须覆盖的方面
    avoid: List[str] = Field(default_factory=list)  # 下一轮应避免的内容
    avoid_repeated_queries: bool = True  # 是否要求避免重复历史 query


class SelectedEvidence(BaseModel):
    """Selected evidence for a sub-question from Evidence Assessor."""

    sub_question_id: str
    useful_indices: List[int] = Field(default_factory=list)
    evidence_quality: List[str] = Field(default_factory=list)
    evidence_roles: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)
    supporting_evidence_ids: List[str] = Field(default_factory=list)


class EvidenceAssessorJudgement(BaseModel):
    """Normalized judgement from Evidence Assessor."""

    action: str  # search/answer
    decision_reason: str
    stop_reason: Optional[str] = None  # evidence_sufficient/max_round_forced/null
    selected_evidence: List[SelectedEvidence] = Field(default_factory=list)
    coverage_by_sub_question: List[CoverageStatus] = Field(default_factory=list)
    covered_aspects: List[str] = Field(default_factory=list)
    missing_aspects: List[str] = Field(default_factory=list)  # 仅核心缺口
    contradictions: List[str] = Field(default_factory=list)
    next_round_search_focus: Optional[str] = None
    query_requirements: Optional[QueryRequirements] = None
    answer_outline: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)  # 非核心限制


# Legacy schema - kept for backward compatibility but deprecated
class SufficiencyJudgement(BaseModel):
    """[DEPRECATED] Judgement from sufficiency judge node.

    此 schema 已废弃，请使用 EvidenceAssessorJudgement 代替。
    """

    action: str  # search/answer
    decision_reason: str
    coverage_by_sub_question: List[CoverageStatus]
    covered_aspects: List[str] = Field(default_factory=list)
    missing_aspects: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    next_round_search_focus: Optional[str] = None
    next_round_query_plan: Optional[Dict[str, Any]] = None  # DEPRECATED
    answer_outline: List[str] = Field(default_factory=list)


class DiscardedDoc(BaseModel):
    """Discarded document from evidence selector."""

    doc_id: str
    source_tool: str
    discard_reason: str  # irrelevant/duplicate/outdated/too_general/low_quality


class EvidenceSelectionResult(BaseModel):
    """Result from evidence selector."""

    sub_question_id: str
    useful_evidence: List[Evidence] = Field(default_factory=list)
    discarded_docs: List[DiscardedDoc] = Field(default_factory=list)
    sub_question_coverage: str  # covered/partially_covered/missing
    missing_info_for_sub_question: List[str] = Field(default_factory=list)


class FinalAnswer(BaseModel):
    """Final answer output."""

    answer_outline: List[str] = Field(default_factory=list)
    evidence_pool: List[LightEvidence] = Field(default_factory=list)  # 使用 LightEvidence
    limitations: List[str] = Field(default_factory=list)


class TrajectoryRecord(BaseModel):
    """Record for trajectory tracking."""

    stage: str
    round_id: int
    timestamp: Optional[str] = None
    state_snapshot: Optional[Dict[str, Any]] = None
    action: Optional[Dict[str, Any]] = None
    observation: Optional[Dict[str, Any]] = None