"""State definitions for Finance Deep Research Agent.

修改说明（按技术文档重构）：
- 全局 State 只保存运行必需信息
- 每个节点通过独立的输入适配函数接收最小化输入
- 删除所有 legacy 兼容字段，统一从新聚合容器读取
- trajectory / standardized_trajectory 删除，训练轨迹由 node_traces 离线生成
"""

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

    数据职责划分：
    - 全局 State：保存运行所需的最小状态
    - 节点输入：只包含当前组件需要的信息（通过 build_*_input 适配函数）
    - 外部日志：完整 Raw Results、Rerank 结果和调试数据 → node_traces
    - 训练轨迹：任务结束后根据 node_traces 离线构建
    """

    # ========== 用户输入 ==========

    question: str
    current_date: str

    # ========== 轮次控制 ==========

    round_id: int
    max_search_rounds: int
    next_action: str  # search / answer
    stop_reason: Optional[str]  # core_covered / non_core_missing / data_unavailable / no_increment / query_exhausted / max_round_forced

    # ========== 标准字段 ==========

    # Question context - 保存问题级信息，避免重复
    question_context: Dict[str, Any]  # 包含：original_question, question_type, entities, time_scope, current_date

    # Initial sub_questions - 由 Initial Planner 生成，整个任务中 ID 不变
    initial_sub_questions: List[Dict[str, Any]]  # 每个包含：sub_question_id, question, priority, keyword_query, semantic_query

    # Active plan - 当前轮实际要执行的搜索计划
    active_plan: Dict[str, Any]  # 包含：round_id, plan_type, action, sub_questions/search_tasks, constraints

    # Round plans - 每一轮历史计划摘要（累积）
    round_plans: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Search history - 搜索历史摘要（不含完整 raw results）
    search_history_summary: Annotated[List[Dict[str, Any]], override_reducer]

    # Search results - 当前轮搜索结果
    raw_results_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]
    reranked_results_by_round: Annotated[List[Dict[str, Any]], extend_list_reducer]

    # Evidence - Evidence Assessor 输出
    evidence_pool: Annotated[List[Dict[str, Any]], override_reducer]
    selected_evidence: List[Dict[str, Any]]

    # Coverage state - 统一覆盖情况（整体替换）
    coverage_state: Annotated[Dict[str, Any], override_reducer]

    # Last assessment - 保存最近一次 Evidence Assessor 输出（整体替换）
    last_assessment: Annotated[Dict[str, Any], override_reducer]

    # Last round tracking - 用于判断 no_increment
    last_round_new_evidence_count: int
    last_round_coverage_changed: bool

    # Query history - 分离逻辑 query 和工具执行
    logical_queries: Annotated[List[str], extend_list_reducer]  # 模型生成的原始 query（去重用）
    tool_executions: Annotated[List[str], extend_list_reducer]  # 展开到工具后的实际调用（fingerprint）

    # Answer
    final_answer: Optional[Dict[str, Any]]

    # Node traces - 每个节点运行时生成可训练的 trace（累积）
    node_traces: Annotated[List[Dict[str, Any]], extend_list_reducer]


class FinanceInputState(TypedDict, total=False):
    """Input state for Finance Deep Research Agent."""

    question: str
    current_date: str
    max_search_rounds: Optional[int]


class FinanceOutputState(TypedDict, total=False):
    """Output state for Finance Deep Research Agent."""

    final_answer: Dict[str, Any]
    node_traces: List[Dict[str, Any]]
