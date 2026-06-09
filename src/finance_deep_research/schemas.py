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
    """Coverage status for a sub-question."""

    sub_question_id: str
    status: str  # covered/partially_covered/missing
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    reason: str


class SufficiencyJudgement(BaseModel):
    """Judgement from sufficiency judge node."""

    action: str  # search/answer
    decision_reason: str
    coverage_by_sub_question: List[CoverageStatus]
    covered_aspects: List[str] = Field(default_factory=list)
    missing_aspects: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    next_round_search_focus: Optional[str] = None
    next_round_query_plan: Optional[Dict[str, Any]] = None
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
    evidence_pool: List[Evidence] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class TrajectoryRecord(BaseModel):
    """Record for trajectory tracking."""

    stage: str
    round_id: int
    timestamp: Optional[str] = None
    state_snapshot: Optional[Dict[str, Any]] = None
    action: Optional[Dict[str, Any]] = None
    observation: Optional[Dict[str, Any]] = None