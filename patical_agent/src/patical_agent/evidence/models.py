"""Pydantic models for Evidence Assessor.

The Evidence Assessor sits after Search/Rerank and before Answer/Follow-up.
It selects useful evidence, checks answerability, and identifies missing aspects.
"""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


Decision = Literal["answer", "search_more"]
CoverageStatus = Literal["covered", "partial", "missing"]
QuestionType = Literal[
    "fact_lookup",
    "current_update",
    "comparison",
    "company_analysis",
    "investment_framework",
    "numeric_estimation",
    "context_dependent",
    "other",
]


class AssessorSubQuestion(BaseModel):
    """Sub-question passed from Initial Planner."""

    model_config = ConfigDict(extra="ignore")

    sub_question_id: str = Field(description="SQ id, e.g. SQ1")
    question: str = Field(default="", description="Atomic retrieval question")
    keyword_query: str = Field(default="", description="Keyword query")
    semantic_query: str = Field(default="", description="Semantic query")


class CandidateDocument(BaseModel):
    """Reranked candidate document consumed by Evidence Assessor."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str = Field(description="Local evidence id, e.g. E1")
    doc_id: str = Field(default="", description="Original document/chunk id")
    title: str = Field(default="")
    content: str = Field(default="")
    source_tool: str = Field(default="")
    source_type: str = Field(default="")
    sub_question_ids: list[str] = Field(default_factory=list)
    rerank_score: float | None = None
    raw_score: float | None = None
    publish_time: str | None = None
    url: str | None = None


class SelectedEvidence(BaseModel):
    """Evidence selected as useful for answering."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str
    doc_id: str = ""
    title: str = ""
    sub_question_ids: list[str] = Field(default_factory=list)
    support_level: Literal["strong", "medium", "weak"] = "medium"
    useful_aspects: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class SubQuestionCoverage(BaseModel):
    """Coverage judgment for one sub-question."""

    model_config = ConfigDict(extra="ignore")

    sub_question_id: str
    status: CoverageStatus
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    covered_aspects: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)


class FollowupQuery(BaseModel):
    """Search suggestion for the next round."""

    model_config = ConfigDict(extra="ignore")

    sub_question_id: str | None = None
    query: str
    reason: str = ""
    priority: Literal["high", "medium", "low"] = "medium"


class EvidenceAssessorInput(BaseModel):
    """Full input to Evidence Assessor."""

    model_config = ConfigDict(extra="ignore")

    original_question: str
    normalized_question: str = ""
    current_date: str | None = None
    sub_questions: list[AssessorSubQuestion] = Field(default_factory=list)
    documents: list[CandidateDocument] = Field(default_factory=list)
    max_rounds: int = 2
    current_round: int = 1


class EvidenceAssessorOutput(BaseModel):
    """Stable output contract for Evidence Assessor."""

    model_config = ConfigDict(extra="ignore")

    decision: Decision = Field(description="answer means evidence is sufficient; search_more means another search round is useful")
    answerability: Literal["high", "medium", "low"] = "low"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    question_type: QuestionType = "other"
    selected_evidence: list[SelectedEvidence] = Field(default_factory=list)
    coverage_by_sub_question: list[SubQuestionCoverage] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    followup_queries: list[FollowupQuery] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", description="Short diagnostic explanation, not chain-of-thought")

    @field_validator("selected_evidence")
    @classmethod
    def limit_selected_evidence(cls, v: list[SelectedEvidence]) -> list[SelectedEvidence]:
        # Keep downstream answer prompt compact.
        return v[:12]

    def is_sufficient(self) -> bool:
        return self.decision == "answer"


class EvidenceAssessorStateUpdate(BaseModel):
    """Optional state update used by LangGraph-style pipeline."""

    model_config = ConfigDict(extra="ignore")

    evidence_assessment: EvidenceAssessorOutput
    selected_evidence_ids: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    followup_queries: list[FollowupQuery] = Field(default_factory=list)
    next_action: Decision = "search_more"
