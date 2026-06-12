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

    修改说明（按技术文档重构）：
    - 新增 question_context: 保存问题级信息（normalized_question、question_type、intent、entities、time_scope）
    - 新增 active_plan: 当前轮实际要执行的搜索计划
    - 新增 round_plans: 每一轮历史计划摘要
    - 新增 search_history_summary: 搜索历史摘要（不含完整 raw results）
    - 新增 coverage_state: 统一覆盖情况（by_sub_question、covered_aspects、missing_aspects）
    - 新增 node_traces: 每个节点运行时生成可训练的 trace
    - 新增 last_assessment: 保存最近一次 Evidence Assessor 输出
    - 保留旧字段用于兼容（normalized_question、sub_questions、current_query_plan 由新字段派生）
    """

    # User input
    question: str

    # ========== 新增标准字段（按技术文档） ==========

    # Question context - 保存问题级信息，避免重复
    question_context: Dict[str, Any]  # 包含：original_question, normalized_question, question_type, intent, entities, time_scope, current_date

    # Active plan - 当前轮实际要执行的搜索计划
    active_plan: Dict[str, Any]  # 包含：round_id, plan_type, action, decomposition_needed, sub_questions, global_constraints

    # Round plans - 每一轮历史计划摘要（累积）
    round_plans: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Search history summary - 搜索历史摘要（不含完整 raw results）
    # 注意：使用 override_reducer，因为需要整体替换（修改列表中的元素）
    search_history_summary: Annotated[List[Dict[str, Any]], override_reducer]

    # Coverage state - 统一覆盖情况（整体替换）
    # 注意：使用 override_reducer，因为需要整体替换（更新覆盖状态）
    coverage_state: Annotated[Dict[str, Any], override_reducer]

    # Node traces - 每个节点运行时生成可训练的 trace（累积）
    node_traces: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Last assessment - 保存最近一次 Evidence Assessor 输出（整体替换）
    last_assessment: Annotated[Dict[str, Any], override_reducer]

    # ========== 兼容旧字段（由新字段派生） ==========

    # Planner output（兼容）
    normalized_question: Optional[str]  # 派生自 question_context["normalized_question"]
    question_type: Optional[str]  # 派生自 question_context["question_type"]
    intent: Optional[str]  # 派生自 question_context["intent"]
    entities: List[Dict[str, Any]]  # 派生自 question_context["entities"]
    time_scope: Optional[str]  # 派生自 question_context["time_scope"]

    # Round management
    round_id: int
    max_search_rounds: int
    next_action: str  # search/answer

    # Query plans（兼容）
    sub_questions: List[Dict[str, Any]]  # 派生自 active_plan["sub_questions"]
    current_query_plan: Dict[str, Any]  # 派生自 active_plan
    search_history: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Search results
    raw_results_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]
    reranked_results_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Evidence - Evidence Assessor 输出
    # 注意：使用 override_reducer，因为 evidence_assessor_node 已经手动去重合并
    # 如果使用 extend_list_reducer，会导致多轮重复膨胀
    evidence_pool: Annotated[List[Dict[str, Any]], override_reducer]
    selected_evidence: List[Dict[str, Any]]  # Evidence Assessor 选择的证据（按 sub_question）
    selected_evidence_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]  # 保留：兼容旧逻辑

    # Coverage tracking - Evidence Assessor 输出（兼容）
    coverage_by_sub_question: List[Dict[str, Any]]  # 每个 sub_question 的覆盖状态
    coverage_matrix: Dict[str, Any]
    covered_aspects: List[str]
    missing_aspects: List[str]
    contradictions: List[str]
    decision_reason: Optional[str]  # Evidence Assessor 的判断原因
    stop_reason: Optional[str]  # evidence_sufficient/max_round_forced/null
    limitations: List[str]  # 非核心限制或强制回答限制

    # Query generation constraints - Evidence Assessor 输出（当 action=search 时）
    next_round_search_focus: Optional[str]  # 下一轮搜索重点方向
    query_requirements: Optional[Dict[str, Any]]  # 下一轮 query 生成的约束条件

    # Answer
    answer_outline: List[str]
    final_answer: Optional[Dict[str, Any]]

    # Trajectory for RL（保留）
    trajectory: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Canonical training-friendly trajectory（由 finance_graph.build_standardized_trajectory 生成）
    standardized_trajectory: Dict[str, Any]


class FinanceInputState(TypedDict, total=False):
    """Input state for Finance Deep Research Agent."""

    question: str
    max_search_rounds: Optional[int]


class FinanceOutputState(TypedDict, total=False):
    """Output state for Finance Deep Research Agent."""

    final_answer: Dict[str, Any]
    trajectory: List[Dict[str, Any]]