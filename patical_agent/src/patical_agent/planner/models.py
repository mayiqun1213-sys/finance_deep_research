"""Pydantic models for the Initial Planner node.

Defines the stable output contract for the Initial Planner.
The planner only outputs sub_questions — no reasoning, no tool selection, no evidence.
"""

from pydantic import BaseModel, ConfigDict, Field


class SubQuestion(BaseModel):
    """A single atomic sub-question ready for independent retrieval."""

    model_config = ConfigDict(extra="ignore")

    sub_question_id: str = Field(
        description="子问题编号，例如 SQ1、SQ2、SQ3"
    )
    question: str = Field(
        min_length=1,
        description="标准化后、可以独立检索的子问题"
    )
    keyword_query: str = Field(
        min_length=1,
        description="用于关键词搜索的简洁查询，格式：核心实体 + 核心属性 + 必要时间条件"
    )
    semantic_query: str = Field(
        min_length=1,
        description="用于语义搜索的完整自然语言问题"
    )


class InitialPlannerOutput(BaseModel):
    """The only output the Initial Planner is allowed to produce."""

    model_config = ConfigDict(extra="ignore")

    sub_questions: list[SubQuestion] = Field(
        min_length=1,
        description="拆解后的子问题列表，至少包含一个子问题"
    )

    def validate_continuity(self) -> bool:
        """Check that sub_question_ids are contiguous starting from SQ1."""
        expected = [f"SQ{i}" for i in range(1, len(self.sub_questions) + 1)]
        actual = [sq.sub_question_id for sq in self.sub_questions]
        return actual == expected

    def validate_non_empty_queries(self) -> bool:
        """Check that all required fields are non-empty."""
        for sq in self.sub_questions:
            if not sq.question.strip():
                return False
            if not sq.keyword_query.strip():
                return False
            if not sq.semantic_query.strip():
                return False
        return True