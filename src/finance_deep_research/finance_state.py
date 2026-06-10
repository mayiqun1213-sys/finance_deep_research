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
    """Main state for Finance Deep Research Agent.

    修改说明（按技术文档）：
    - 新增 selected_evidence: Evidence Assessor 选择的证据
    - 新增 coverage_by_sub_question: 每个 sub_question 的覆盖状态
    - 新增 query_requirements: 下一轮 query 生成的约束条件
    - 新增 decision_reason: Evidence Assessor 的判断原因
    - 新增 next_round_search_focus: 下一轮搜索重点方向
    """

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

    # Evidence - Evidence Assessor 输出
    # 注意：使用 override_reducer，因为 evidence_assessor_node 已经手动去重合并
    # 如果使用 extend_list_reducer，会导致多轮重复膨胀
    evidence_pool: Annotated[List[Dict[str, Any]], override_reducer]
    selected_evidence: List[Dict[str, Any]]  # 新增：Evidence Assessor 选择的证据（按 sub_question）
    selected_evidence_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]  # 保留：兼容旧逻辑

    # Coverage tracking - Evidence Assessor 输出
    coverage_by_sub_question: List[Dict[str, Any]]  # 新增：每个 sub_question 的覆盖状态
    coverage_matrix: Dict[str, Any]
    covered_aspects: List[str]
    missing_aspects: List[str]
    contradictions: List[str]
    decision_reason: Optional[str]  # 新增：Evidence Assessor 的判断原因

    # Query generation constraints - Evidence Assessor 输出（当 action=search 时）
    next_round_search_focus: Optional[str]  # 新增：下一轮搜索重点方向
    query_requirements: Optional[Dict[str, Any]]  # 新增：下一轮 query 生成的约束条件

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