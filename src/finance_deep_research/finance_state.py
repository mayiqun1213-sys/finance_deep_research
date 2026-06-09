"""State definitions for Finance Deep Research Agent."""

import operator
from typing import Any, Dict, List, Optional, TypedDict
from typing_extensions import Annotated


def override_reducer(current_value, new_value):
    """Reducer function that allows overriding values in state."""
    if isinstance(new_value, dict) and new_value.get("type") == "override":
        return new_value.get("value", new_value)
    return new_value


def extend_list_reducer(current_value: List, new_value: List) -> List:
    """Reducer function that extends lists."""
    if current_value is None:
        current_value = []
    if new_value is None:
        new_value = []
    return current_value + new_value


class FinanceAgentState(TypedDict, total=False):
    """Main state for Finance Deep Research Agent."""

    # User input
    question: str

    # Planner output
    normalized_question: Optional[str]
    question_type: Optional[str]
    intent: Optional[str]
    entities: List[Dict[str, Any]]
    time_scope: Optional[str]

    # Round management
    round_id: int
    max_search_rounds: int
    next_action: str  # search/answer

    # Query plans
    sub_questions: List[Dict[str, Any]]
    current_query_plan: Dict[str, Any]
    search_history: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Search results
    raw_results_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]
    reranked_results_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Evidence
    evidence_pool: Annotated[List[Dict[str, Any]], extend_list_reducer]
    selected_evidence_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Coverage tracking
    coverage_matrix: Dict[str, Any]
    covered_aspects: List[str]
    missing_aspects: List[str]
    contradictions: List[str]

    # Answer
    answer_outline: List[str]
    final_answer: Optional[Dict[str, Any]]

    # Trajectory for RL
    trajectory: Annotated[List[Dict[str, Any]], extend_list_reducer]


class FinanceInputState(TypedDict, total=False):
    """Input state for Finance Deep Research Agent."""

    question: str
    max_search_rounds: Optional[int]


class FinanceOutputState(TypedDict, total=False):
    """Output state for Finance Deep Research Agent."""

    final_answer: Dict[str, Any]
    trajectory: List[Dict[str, Any]]