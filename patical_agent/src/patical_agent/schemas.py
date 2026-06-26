"""Schema definitions for PatiCal Agent standalone tools.

Only includes the core data models needed by search and rerank tools.
The full LangGraph workflow schemas remain in finance_deep_research.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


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

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain dictionary for JSON serialization."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchResult":
        """Create a SearchResult from a dictionary."""
        return cls(**data)