"""Pydantic models for the Initial Planner node.

Defines the stable output contract for the Initial Planner.
The planner only outputs search_queries — no reasoning, no tool selection, no evidence.
"""

from pydantic import BaseModel, ConfigDict, Field


class SearchQuery(BaseModel):
    """A single atomic search query ready for independent retrieval."""

    model_config = ConfigDict(extra="ignore")

    query_id: str = Field(
        description="查询编号，例如 SQ1、SQ2、SQ3"
    )
    query: str = Field(
        min_length=1,
        description="可以直接用于检索的细粒度子问题"
    )


class InitialPlannerOutput(BaseModel):
    """The only output the Initial Planner is allowed to produce."""

    model_config = ConfigDict(extra="ignore")

    normalized_question: str = Field(
        min_length=1,
        description="标准化后的完整检索问题，用于全局 rerank、日志分析和下游回答"
    )
    search_queries: list[SearchQuery] = Field(
        min_length=1,
        description="拆解后的检索查询列表，至少包含一个查询"
    )

    def validate_continuity(self) -> bool:
        """Check that query_ids are contiguous starting from SQ1."""
        expected = [f"SQ{i}" for i in range(1, len(self.search_queries) + 1)]
        actual = [sq.query_id for sq in self.search_queries]
        return actual == expected

    def validate_non_empty_queries(self) -> bool:
        """Check that all required fields are non-empty."""
        if not self.normalized_question.strip():
            return False
        for sq in self.search_queries:
            if not sq.query.strip():
                return False
        return True


# Backward-compatible alias
SubQuestion = SearchQuery