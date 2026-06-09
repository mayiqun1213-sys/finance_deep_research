"""Main LangGraph implementation for Finance Deep Research Agent."""

import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from finance_deep_research.finance_state import FinanceAgentState, FinanceInputState
from finance_deep_research.finance_prompts import (
    FINANCE_PLANNER_PROMPT,
    EVIDENCE_SELECTOR_PROMPT,
    SUFFICIENCY_JUDGE_PROMPT,
    ANSWER_OUTLINE_PROMPT,
)
from finance_deep_research.tools.search_registry import load_search_tools
from finance_deep_research.tools.search_env import SearchEnv
from finance_deep_research.rerank.bge_rerank_client import BgeRerankClient, load_rerank_config


# Configuration loader
def load_agent_config(config_path: str = "configs/finance_agent.yaml") -> Dict[str, Any]:
    """Load agent configuration from YAML file."""
    config_file = Path(config_path)
    if config_file.exists():
        return yaml.safe_load(config_file.read_text(encoding="utf-8"))
    return {}


# JSON parsing helper with fallback
def parse_json_with_fallback(text: str) -> Dict[str, Any]:
    """Parse JSON from LLM output with error handling."""
    try:
        # Try direct parse
        return json.loads(text)
    except json.JSONDecodeError:
        # Try extracting JSON from markdown code block
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            if end > start:
                return json.loads(text[start:end].strip())
        if "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end > start:
                return json.loads(text[start:end].strip())
        # Return minimal valid structure
        return {
            "action": "search",
            "normalized_question": text[:200],
            "sub_questions": []
        }


# Initialize configurable model with base_url support
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key", "base_url"),
)

# Global components (initialized at module load)
_global_search_env: Optional[SearchEnv] = None
_global_reranker: Optional[BgeRerankClient] = None
_global_agent_config: Optional[Dict[str, Any]] = None
_global_initialized: bool = False


def initialize_components(
    search_tools_config_path: str = "configs/finance_search_tools.yaml",
    rerank_config_path: str = "configs/finance_rerank.yaml",
    agent_config_path: str = "configs/finance_agent.yaml",
    force: bool = False
) -> None:
    """Initialize global components for the graph.

    Args:
        search_tools_config_path: Path to search tools config
        rerank_config_path: Path to rerank config
        agent_config_path: Path to agent config
        force: Force re-initialization even if already initialized
    """
    global _global_search_env, _global_reranker, _global_agent_config, _global_initialized

    if _global_initialized and not force:
        return  # Already initialized, skip unless forced

    _global_agent_config = load_agent_config(agent_config_path)

    tool_registry = load_search_tools(search_tools_config_path)
    _global_search_env = SearchEnv(
        tool_registry=tool_registry,
        concurrent=_global_agent_config.get("search", {}).get("concurrent", False)
    )

    rerank_config = load_rerank_config(rerank_config_path)
    _global_reranker = BgeRerankClient(config=rerank_config)
    _global_initialized = True


def get_search_env(config: RunnableConfig) -> SearchEnv:
    """Get search environment from config or global."""
    search_env = config.get("configurable", {}).get("search_env")
    if search_env is None:
        if _global_search_env is None:
            initialize_components()
        return _global_search_env
    return search_env


def get_reranker(config: RunnableConfig) -> BgeRerankClient:
    """Get reranker from config or global."""
    reranker = config.get("configurable", {}).get("reranker")
    if reranker is None:
        if _global_reranker is None:
            initialize_components()
        return _global_reranker
    return reranker


def get_agent_config(config: RunnableConfig) -> Dict[str, Any]:
    """Get agent config from config or global."""
    agent_cfg = config.get("configurable", {}).get("agent_config")
    if agent_cfg is None:
        if _global_agent_config is None:
            initialize_components()
        return _global_agent_config
    return agent_cfg


def get_model_config(model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Get model configuration with base_url from config or environment.

    Args:
        model_cfg: Model configuration from agent config

    Returns:
        Complete model configuration dictionary
    """
    base_url = model_cfg.get("base_url") or os.environ.get("OPENAI_BASE_URL")
    api_key = model_cfg.get("api_key") or os.environ.get("OPENAI_API_KEY")

    return {
        "base_url": base_url,
        "api_key": api_key,
    }


async def question_planner_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Plan the question and generate tool queries.

    Args:
        state: Current agent state
        config: Runtime configuration

    Returns:
        Updated state with query plan
    """
    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})

    # Prepare history state for context
    history_state = {
        "search_history": state.get("search_history", []),
        "missing_aspects": state.get("missing_aspects", [])
    }

    # Format prompt
    prompt = FINANCE_PLANNER_PROMPT.format(
        question=state["question"],
        history_state=json.dumps(history_state, ensure_ascii=False, indent=2)
    )

    # Configure model with base_url support
    model_base_config = get_model_config(model_cfg)
    planner_model = configurable_model.with_config({
        "model": model_cfg.get("planner_model", "openai:deepseek-v4-pro"),
        "max_tokens": model_cfg.get("planner_model_max_tokens", 2000),
        "base_url": model_base_config.get("base_url"),
        "api_key": model_base_config.get("api_key"),
        "tags": ["langsmith:nostream"]
    })

    # Get plan from LLM
    response = await planner_model.ainvoke([HumanMessage(content=prompt)])

    # Parse response with fallback
    query_plan = parse_json_with_fallback(response.content)

    # Build trajectory record
    trajectory_record = {
        "stage": "planner",
        "round_id": state.get("round_id", 1),
        "timestamp": datetime.now().isoformat(),
        "action": {"query_plan": query_plan},
        "observation": {"raw_response": response.content}
    }

    return {
        "round_id": 1,
        "normalized_question": query_plan.get("normalized_question"),
        "question_type": query_plan.get("question_type"),
        "intent": query_plan.get("intent"),
        "entities": query_plan.get("entities", []),
        "time_scope": query_plan.get("time_scope"),
        "sub_questions": query_plan.get("sub_questions", []),
        "current_query_plan": query_plan,
        "next_action": "search",
        "search_history": [query_plan],
        "trajectory": [trajectory_record]
    }


async def search_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Execute searches across all configured tools.

    Args:
        state: Current agent state
        config: Runtime configuration

    Returns:
        Updated state with raw search results
    """
    search_env = get_search_env(config)
    agent_cfg = get_agent_config(config)

    # Debug: check if search_env is properly initialized
    if search_env is None:
        print("ERROR: search_env is None!")
        return {
            "raw_results_by_round": [{}],
            "trajectory": [{
                "stage": "search",
                "round_id": state["round_id"],
                "timestamp": datetime.now().isoformat(),
                "action": {"query_plan": state["current_query_plan"]},
                "observation": {"raw_results_count": 0, "error": "search_env is None"}
            }]
        }

    # Debug: check tool_registry
    print(f"DEBUG: search_env.tool_registry keys: {list(search_env.tool_registry.keys())}")

    # Debug: check current_query_plan
    query_plan = state.get("current_query_plan", {})
    sub_questions = query_plan.get("sub_questions", [])
    print(f"DEBUG: sub_questions count: {len(sub_questions)}")

    if not sub_questions:
        print("ERROR: No sub_questions in query_plan!")
        return {
            "raw_results_by_round": [{}],
            "trajectory": [{
                "stage": "search",
                "round_id": state["round_id"],
                "timestamp": datetime.now().isoformat(),
                "action": {"query_plan": query_plan},
                "observation": {"raw_results_count": 0, "error": "no sub_questions"}
            }]
        }

    # Run searches
    print(f"DEBUG: Running search with top_k_per_tool: {agent_cfg.get('agent', {}).get('search_top_k_per_tool', 5)}")
    raw_results = search_env.run(
        query_plan=query_plan,
        top_k_per_tool=agent_cfg.get("agent", {}).get("search_top_k_per_tool", 5)
    )

    # Debug: check raw_results
    print(f"DEBUG: raw_results keys: {list(raw_results.keys())}")
    for sq_id, docs in raw_results.items():
        print(f"DEBUG: {sq_id} has {len(docs)} results")
        if docs:
            print(f"DEBUG: First doc from {sq_id}: {docs[0].source_tool} - {docs[0].title[:50] if docs[0].title else 'N/A'}")

    # Convert to dict format for state
    raw_results_dump = {
        k: [doc.model_dump() if hasattr(doc, "model_dump") else doc for doc in v]
        for k, v in raw_results.items()
    }

    total_count = sum(len(v) for v in raw_results.values())
    print(f"DEBUG: Total raw_results_count: {total_count}")

    # Build trajectory record
    trajectory_record = {
        "stage": "search",
        "round_id": state["round_id"],
        "timestamp": datetime.now().isoformat(),
        "action": {"query_plan": query_plan},
        "observation": {"raw_results_count": total_count}
    }

    return {
        "raw_results_by_round": [raw_results_dump],
        "trajectory": [trajectory_record]
    }


async def rerank_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Rerank search results using BGE rerank API.

    Args:
        state: Current agent state
        config: Runtime configuration

    Returns:
        Updated state with reranked results
    """
    import time

    node_start_time = time.time()
    node_start_timestamp = datetime.now().isoformat()  # 记录节点开始时间

    reranker = get_reranker(config)
    agent_cfg = get_agent_config(config)
    top_k = agent_cfg.get("agent", {}).get("rerank_top_k_per_sub_question", 10)

    # Get latest raw results
    raw_results_dump = state["raw_results_by_round"][-1] if state.get("raw_results_by_round") else {}

    reranked = {}
    rerank_timings = []  # Track timing for each API call

    for subq in state.get("sub_questions", []):
        sub_question_id = subq.get("sub_question_id")
        sub_question = subq.get("sub_question")
        docs = raw_results_dump.get(sub_question_id, [])

        # Build rerank query combining original question and sub-question
        rerank_query = f"原始问题：{state['question']}\n当前子问题：{sub_question}"

        # Rerank documents with timing
        api_start_time = time.time()
        ranked_docs = reranker.rerank_dicts(
            query=rerank_query,
            documents=docs,
            top_k=top_k
        )
        api_elapsed = time.time() - api_start_time

        rerank_timings.append({
            "sub_question_id": sub_question_id,
            "doc_count": len(docs),
            "api_time": api_elapsed
        })

        reranked[sub_question_id] = ranked_docs

    node_elapsed = time.time() - node_start_time

    # Build trajectory record with detailed timing
    trajectory_record = {
        "stage": "rerank",
        "round_id": state["round_id"],
        "timestamp": datetime.now().isoformat(),
        "node_start_timestamp": node_start_timestamp,  # 新增：节点开始时间
        "action": {"top_k": top_k},
        "observation": {
            "reranked_results_count": sum(len(v) for v in reranked.values()),
            "node_total_time": node_elapsed,
            "api_timings": rerank_timings,
            "api_total_time": sum(t["api_time"] for t in rerank_timings)
        }
    }

    return {
        "reranked_results_by_round": [reranked],
        "trajectory": [trajectory_record]
    }


async def evidence_selector_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Select useful evidence from reranked results.

    Optimized version with:
    1. Simplified output format (only indices and reasons)
    2. Concurrent LLM calls for multiple sub_questions

    Args:
        state: Current agent state
        config: Runtime configuration

    Returns:
        Updated state with selected evidence
    """
    import time
    import asyncio

    # 记录节点进入时间（在所有操作之前）
    entry_time = time.time()
    entry_timestamp = datetime.now().isoformat()

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})

    # Get minimum evidence count from config (default: 3)
    selector_cfg = agent_cfg.get("selector", {})
    min_evidence_count = selector_cfg.get("min_evidence_per_sub_question", 3)

    # Get latest reranked results
    reranked = state["reranked_results_by_round"][-1] if state.get("reranked_results_by_round") else {}

    # Prepare tasks for concurrent execution
    sub_questions = state.get("sub_questions", [])

    async def select_evidence_for_subq(subq: dict) -> dict:
        """Select evidence for a single sub_question."""
        sub_question_id = subq.get("sub_question_id")
        sub_question = subq.get("sub_question")
        docs = reranked.get(sub_question_id, [])
        print(len(docs))
        if not docs:
            return {
                "sub_question_id": sub_question_id,
                "useful_indices": [],
                "reasons": [],
                "doc_count": 0,
                "llm_time": 0
            }

        # Format simplified prompt
        prompt = EVIDENCE_SELECTOR_PROMPT.format(
            original_question=state["question"],
            sub_question=json.dumps(subq, ensure_ascii=False),
            reranked_results=json.dumps(docs, ensure_ascii=False, indent=2),
            min_evidence_count=min_evidence_count
        )

        # Configure model
        model_base_config = get_model_config(model_cfg)
        selector_model = configurable_model.with_config({
            "model": model_cfg.get("selector_model", "openai:deepseek-v4-pro"),
            "max_tokens": model_cfg.get("selector_model_max_tokens", 500),  # 减少输出 tokens
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"]
        })

        # Get selection from LLM with timing
        llm_start_time = time.time()
        response = await selector_model.ainvoke([HumanMessage(content=prompt)])
        llm_elapsed = time.time() - llm_start_time

        # Parse simplified output
        selection = parse_json_with_fallback(response.content)
        useful_indices = selection.get("useful_indices", [])
        reasons = selection.get("reasons", [])

        # Fallback: ensure minimum evidence count
        if len(useful_indices) < min_evidence_count and len(docs) > len(useful_indices):
            # Add top docs not already selected
            for i in range(len(docs)):
                if i not in useful_indices:
                    useful_indices.append(i)
                    reasons.append(f"FALLBACK: 自动补充 rerank top {i}")
                    if len(useful_indices) >= min_evidence_count:
                        break

        return {
            "sub_question_id": sub_question_id,
            "useful_indices": useful_indices,
            "reasons": reasons,
            "doc_count": len(docs),
            "llm_time": llm_elapsed
        }

    # Concurrent execution for all sub_questions
    llm_start_time = time.time()
    results = await asyncio.gather(*[
        select_evidence_for_subq(subq) for subq in sub_questions
    ])
    total_llm_time = time.time() - llm_start_time

    # Build evidence objects from results
    selected_by_round = {}
    new_evidence = []
    llm_timings = []

    for result in results:
        sub_question_id = result["sub_question_id"]
        useful_indices = result["useful_indices"]
        reasons = result["reasons"]
        docs = reranked.get(sub_question_id, [])

        llm_timings.append({
            "sub_question_id": sub_question_id,
            "doc_count": result["doc_count"],
            "llm_time": result["llm_time"]
        })

        # Build evidence objects from indices
        useful_evidence = []
        for idx, doc_idx in enumerate(useful_indices):
            if doc_idx < len(docs):
                doc = docs[doc_idx]
                reason = reasons[idx] if idx < len(reasons) else "Selected by LLM"

                evidence = {
                    "evidence_id": f"E_{sub_question_id}_{uuid.uuid4().hex[:8]}",
                    "document_index": doc_idx,
                    "source_doc_id": doc.get("doc_id", f"doc_{doc_idx}"),
                    "source_tool": doc.get("source_tool", "unknown"),
                    "rerank_score": doc.get("rerank_score"),
                    "content_preview": doc.get("content", "")[:200],  # 简短预览
                    "title": doc.get("title", ""),
                    "reason_to_keep": reason,
                    "source_sub_question_id": sub_question_id
                }
                useful_evidence.append(evidence)
                new_evidence.append(evidence)

        selected_by_round[sub_question_id] = {
            "useful_indices": useful_indices,
            "reasons": reasons,
            "useful_evidence_count": len(useful_evidence)
        }

    # 记录节点结束时间
    exit_time = time.time()
    node_elapsed = exit_time - entry_time

    # Build trajectory record with detailed timing
    trajectory_record = {
        "stage": "evidence_selector",
        "round_id": state["round_id"],
        "timestamp": datetime.now().isoformat(),
        "node_start_timestamp": entry_timestamp,
        "action": {
            "processed_sub_questions": len(sub_questions),
            "min_evidence_count": min_evidence_count,
            "concurrent_execution": True
        },
        "observation": {
            "selected_evidence_count": len(new_evidence),
            "node_total_time": node_elapsed,
            "llm_timings": llm_timings,
            "llm_total_time": sum(t["llm_time"] for t in llm_timings),
            "wall_clock_llm_time": total_llm_time  # 并发后的实际等待时间
        }
    }

    return {
        "selected_evidence_by_round": [selected_by_round],
        "evidence_pool": new_evidence,
        "trajectory": [trajectory_record]
    }


async def sufficiency_judge_node(
    state: FinanceAgentState,
    config: RunnableConfig
) -> Command[Literal["answer_node", "followup_query_planner_node"]]:
    """Judge if evidence is sufficient to answer the question.

    Args:
        state: Current agent state
        config: Runtime configuration

    Returns:
        Command to proceed to answer_node or followup_query_planner_node
    """
    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})
    max_search_rounds = agent_cfg.get("agent", {}).get("max_search_rounds", 3)

    # Format prompt
    prompt = SUFFICIENCY_JUDGE_PROMPT.format(
        original_question=state["question"],
        normalized_question=state.get("normalized_question", state["question"]),
        sub_questions=json.dumps(state.get("sub_questions", []), ensure_ascii=False, indent=2),
        evidence_pool=json.dumps(state.get("evidence_pool", []), ensure_ascii=False, indent=2),
        search_history=json.dumps(state.get("search_history", []), ensure_ascii=False, indent=2),
        current_round=state.get("round_id", 1),
        max_search_rounds=max_search_rounds
    )

    # Configure model with base_url support
    model_base_config = get_model_config(model_cfg)
    judge_model = configurable_model.with_config({
        "model": model_cfg.get("judge_model", "openai:deepseek-v4-pro"),
        "max_tokens": model_cfg.get("judge_model_max_tokens", 2000),
        "base_url": model_base_config.get("base_url"),
        "api_key": model_base_config.get("api_key"),
        "tags": ["langsmith:nostream"]
    })

    # Get judgement from LLM
    response = await judge_model.ainvoke([HumanMessage(content=prompt)])
    judgement = parse_json_with_fallback(response.content)

    # Build update payload
    update = {
        "covered_aspects": judgement.get("covered_aspects", []),
        "missing_aspects": judgement.get("missing_aspects", []),
        "contradictions": judgement.get("contradictions", []),
        "answer_outline": judgement.get("answer_outline", []),
        "trajectory": [{
            "stage": "sufficiency_judge",
            "round_id": state["round_id"],
            "timestamp": datetime.now().isoformat(),
            "action": {"judgement": judgement},
            "observation": {"decision": judgement.get("action")}
        }]
    }

    # Check if we should force answer due to max rounds
    current_round = state.get("round_id", 1)
    force_answer_on_max_round = agent_cfg.get("judge", {}).get("force_answer_on_max_round", True)

    if judgement.get("action") == "answer" or (force_answer_on_max_round and current_round >= max_search_rounds):
        update["next_action"] = "answer"
        return Command(goto="answer_node", update=update)

    # Continue searching
    update["next_action"] = "search"
    update["current_query_plan"] = judgement.get("next_round_query_plan", {"sub_questions": []})
    return Command(goto="followup_query_planner_node", update=update)


async def followup_query_planner_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Plan follow-up queries for the next search round.

    Args:
        state: Current agent state
        config: Runtime configuration

    Returns:
        Updated state with next round query plan
    """
    next_round = state.get("round_id", 1) + 1
    followup_plan = state.get("current_query_plan", {"sub_questions": []})

    # Build trajectory record
    trajectory_record = {
        "stage": "followup_query_planner",
        "round_id": next_round,
        "timestamp": datetime.now().isoformat(),
        "action": {"query_plan": followup_plan},
        "observation": {"round_increment": next_round}
    }

    return {
        "round_id": next_round,
        "sub_questions": followup_plan.get("sub_questions", []),
        "search_history": [followup_plan],
        "trajectory": [trajectory_record]
    }


async def answer_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Generate the final answer from evidence pool.

    Args:
        state: Current agent state
        config: Runtime configuration

    Returns:
        Updated state with final answer
    """
    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})
    save_trajectory = agent_cfg.get("agent", {}).get("save_trajectory", True)

    # Build final answer dict (outline only for first version)
    final_answer = {
        "answer_outline": state.get("answer_outline", []),
        "evidence_pool": state.get("evidence_pool", []),
        "limitations": state.get("missing_aspects", []),
        "normalized_question": state.get("normalized_question"),
        "question_type": state.get("question_type")
    }

    # Save trajectory if configured
    if save_trajectory:
        trajectory_dir = Path(agent_cfg.get("agent", {}).get("trajectory_dir", "outputs/finance_trajectories"))
        trajectory_dir.mkdir(parents=True, exist_ok=True)

        trajectory_file = trajectory_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.json"
        trajectory_data = {
            "question": state.get("question"),
            "normalized_question": state.get("normalized_question"),
            "rounds": state.get("trajectory", []),
            "final_answer": final_answer,
            "evidence_pool": state.get("evidence_pool", []),
            "search_history": state.get("search_history", [])
        }

        trajectory_file.write_text(json.dumps(trajectory_data, ensure_ascii=False, indent=2))

    # Build trajectory record
    trajectory_record = {
        "stage": "answer",
        "round_id": state.get("round_id"),
        "timestamp": datetime.now().isoformat(),
        "action": {"final_answer_generated": True},
        "observation": {"answer_outline_length": len(state.get("answer_outline", []))}
    }

    return {
        "final_answer": final_answer,
        "trajectory": [trajectory_record]
    }


def build_finance_deep_researcher(
    search_tools_config_path: str = "configs/finance_search_tools.yaml",
    rerank_config_path: str = "configs/finance_rerank.yaml",
    agent_config_path: str = "configs/finance_agent.yaml"
) -> StateGraph:
    """Build the finance deep researcher graph.

    Args:
        search_tools_config_path: Path to search tools config
        rerank_config_path: Path to rerank config
        agent_config_path: Path to agent config

    Returns:
        Compiled StateGraph
    """
    # Load configurations
    agent_config = load_agent_config(agent_config_path)

    # Initialize search environment
    tool_registry = load_search_tools(search_tools_config_path)
    search_env = SearchEnv(
        tool_registry=tool_registry,
        concurrent=agent_config.get("search", {}).get("concurrent", False)
    )

    # Initialize reranker
    rerank_config = load_rerank_config(rerank_config_path)
    reranker = BgeRerankClient(config=rerank_config)

    # Build graph
    builder = StateGraph(
        FinanceAgentState,
        input=FinanceInputState,
        config_schema=RunnableConfig
    )

    # Add nodes
    builder.add_node("question_planner", question_planner_node)
    builder.add_node("search_node", search_node)
    builder.add_node("rerank_node", rerank_node)
    builder.add_node("evidence_selector", evidence_selector_node)
    builder.add_node("sufficiency_judge", sufficiency_judge_node)
    builder.add_node("followup_query_planner_node", followup_query_planner_node)
    builder.add_node("answer_node", answer_node)

    # Add edges
    builder.add_edge(START, "question_planner")
    builder.add_edge("question_planner", "search_node")
    builder.add_edge("search_node", "rerank_node")
    builder.add_edge("rerank_node", "evidence_selector")
    builder.add_edge("evidence_selector", "sufficiency_judge")
    builder.add_edge("followup_query_planner_node", "search_node")
    builder.add_edge("answer_node", END)

    return builder.compile()


# Default compiled graph for langgraph.json
finance_deep_researcher = build_finance_deep_researcher()