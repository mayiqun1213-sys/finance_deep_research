"""Main LangGraph implementation for Finance Deep Research Agent.

优化版本：
1. 默认启用搜索并发（max_workers=20）
2. Rerank 按 sub_question 并发执行
3. Evidence Selector 输入瘦身（slim_docs_for_selector）
4. 使用 logging 替代 print
5. 统一时间统计体系（TimingLedger + ContextVar）- 完整账本，无缺口，并发安全
6. trajectory 兼容字段使用 node_total_time，禁止外层旧差分口径
"""

import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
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
from finance_deep_research.timing_ledger import (
    TimingLedger,
    reset_timing_ledger,
    get_timing_ledger,
    format_timing_report,
)

# 配置 logger
logger = logging.getLogger(__name__)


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
        return json.loads(text)
    except json.JSONDecodeError:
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
        return {
            "action": "search",
            "normalized_question": text[:200],
            "sub_questions": []
        }


def slim_docs_for_selector(docs: List[Dict[str, Any]], max_doc_chars: int = 500) -> List[Dict[str, Any]]:
    """Slim down documents for Evidence Selector input."""
    slim_docs = []
    for i, d in enumerate(docs):
        content = d.get("content") or d.get("text") or ""
        title = d.get("title") or ""
        metadata = d.get("metadata") or {}
        publish_time = (
            d.get("publish_time")
            or d.get("pub_time")
            or metadata.get("publish_time")
            or metadata.get("pubTs")
            or ""
        )
        slim_docs.append({
            "idx": i,
            "title": title[:100],
            "source_tool": d.get("source_tool", ""),
            "publish_time": str(publish_time)[:30] if publish_time else "",
            "rerank_score": d.get("rerank_score"),
            "content": content[:max_doc_chars],
        })
    return slim_docs


# Initialize configurable model
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key", "base_url"),
)

# Global components (graph 需要复用，不随问题重建)
_global_search_env: Optional[SearchEnv] = None
_global_reranker: Optional[BgeRerankClient] = None
_global_agent_config: Optional[Dict[str, Any]] = None
_global_initialized: bool = False
_global_graph: Optional[Any] = None


def initialize_components(
    search_tools_config_path: str = "configs/finance_search_tools.yaml",
    rerank_config_path: str = "configs/finance_rerank.yaml",
    agent_config_path: str = "configs/finance_agent.yaml",
    force: bool = False
) -> None:
    """Initialize global components (graph 可以复用)."""
    global _global_search_env, _global_reranker, _global_agent_config, _global_initialized

    if _global_initialized and not force:
        return

    _global_agent_config = load_agent_config(agent_config_path)
    search_cfg = _global_agent_config.get("search", {})
    concurrent = search_cfg.get("concurrent", True)
    max_workers = search_cfg.get("max_workers", 20)

    tool_registry = load_search_tools(search_tools_config_path)
    _global_search_env = SearchEnv(
        tool_registry=tool_registry,
        concurrent=concurrent,
        max_workers=max_workers
    )

    rerank_config = load_rerank_config(rerank_config_path)
    _global_reranker = BgeRerankClient(config=rerank_config)
    _global_initialized = True

    logger.info(f"Components initialized: concurrent={concurrent}, max_workers={max_workers}")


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
    """Get model configuration with base_url from config or environment."""
    base_url = model_cfg.get("base_url") or os.environ.get("OPENAI_BASE_URL")
    api_key = model_cfg.get("api_key") or os.environ.get("OPENAI_API_KEY")
    return {"base_url": base_url, "api_key": api_key}


async def question_planner_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Plan the question and generate tool queries."""
    ledger = get_timing_ledger()
    ledger.start_stage("planner", state.get("round_id", 1))

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})

    # Input preparation
    with ledger.timing_block("input_prepare_time"):
        history_state = {
            "search_history": state.get("search_history", []),
            "missing_aspects": state.get("missing_aspects", [])
        }
        current_date = datetime.now().strftime("%Y年%m月%d日")

    # Prompt construction
    with ledger.timing_block("prompt_build_time"):
        prompt = FINANCE_PLANNER_PROMPT.format(
            question=state["question"],
            history_state=json.dumps(history_state, ensure_ascii=False, indent=2),
            current_date=current_date
        )
        model_base_config = get_model_config(model_cfg)
        planner_model = configurable_model.with_config({
            "model": model_cfg.get("planner_model", "openai:deepseek-v4-pro"),
            "max_tokens": model_cfg.get("planner_model_max_tokens", 2000),
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"]
        })

    # LLM call (真实计时)
    llm_start = time.perf_counter()
    response = await planner_model.ainvoke([HumanMessage(content=prompt)])
    llm_elapsed = time.perf_counter() - llm_start
    ledger.add_time("llm_call_time", llm_elapsed)

    # JSON parse
    with ledger.timing_block("json_parse_time"):
        query_plan = parse_json_with_fallback(response.content)

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Planner completed: llm_time={llm_elapsed:.2f}s")

    ledger.set_api_time(llm_elapsed)
    ledger.set_input_summary({"question_length": len(state["question"])})
    ledger.set_output_summary({
        "normalized_question": query_plan.get("normalized_question"),
        "sub_questions_count": len(query_plan.get("sub_questions", []))
    })
    ledger.end_stage()

    trajectory_record = {
        "stage": "planner",
        "round_id": state.get("round_id", 1),
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"query_plan": query_plan},
        "observation": {"raw_response": response.content, "llm_time": llm_elapsed}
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
    """Execute searches across all configured tools."""
    ledger = get_timing_ledger()
    ledger.start_stage("search", state["round_id"])

    search_env = get_search_env(config)
    agent_cfg = get_agent_config(config)

    # Input preparation
    with ledger.timing_block("input_prepare_time"):
        query_plan = state.get("current_query_plan", {})
        sub_questions = query_plan.get("sub_questions", [])
        top_k_per_tool = agent_cfg.get("agent", {}).get("search_top_k_per_tool", 5)

    if search_env is None or not sub_questions:
        ledger.end_stage(status="error")
        error_record = {
            "stage": "search",
            "round_id": state["round_id"],
            "timestamp": datetime.now().isoformat(),
            "node_start_time": ledger.stages[-1]["node_start_time"],
            "node_end_time": ledger.stages[-1]["node_end_time"],
            "node_total_time": ledger.stages[-1]["node_total_time"],
            "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
            "action": {"query_plan": query_plan},
            "observation": {"raw_results_count": 0, "error": "search_env is None or no sub_questions"}
        }
        return {"raw_results_by_round": [{}], "trajectory": [error_record]}

    # Search execution (真实计时)
    search_start = time.perf_counter()
    raw_results = search_env.run(query_plan=query_plan, top_k_per_tool=top_k_per_tool)
    search_elapsed = time.perf_counter() - search_start
    ledger.add_time("tool_api_time", search_elapsed)

    # Result normalization
    with ledger.timing_block("result_normalize_time"):
        raw_results_dump = {
            k: [doc.model_dump() if hasattr(doc, "model_dump") else doc for doc in v]
            for k, v in raw_results.items()
        }
        total_count = sum(len(v) for v in raw_results.values())

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Search completed: {total_count} results, elapsed={search_elapsed:.2f}s")

    ledger.set_api_time(search_elapsed)
    ledger.set_input_summary({"sub_questions_count": len(sub_questions)})
    ledger.set_output_summary({"raw_results_count": total_count})
    ledger.end_stage()

    trajectory_record = {
        "stage": "search",
        "round_id": state["round_id"],
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"query_plan": query_plan, "top_k_per_tool": top_k_per_tool},
        "observation": {"raw_results_count": total_count, "concurrent": search_env.concurrent}
    }

    return {
        "raw_results_by_round": [raw_results_dump],
        "trajectory": [trajectory_record]
    }


async def rerank_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Rerank search results using BGE rerank API (concurrent)."""
    ledger = get_timing_ledger()
    ledger.start_stage("rerank", state["round_id"])

    reranker = get_reranker(config)
    agent_cfg = get_agent_config(config)
    top_k = agent_cfg.get("agent", {}).get("rerank_top_k_per_sub_question", 10)

    # Input preparation
    with ledger.timing_block("input_prepare_time"):
        raw_results_dump = state["raw_results_by_round"][-1] if state.get("raw_results_by_round") else {}
        sub_questions = state.get("sub_questions", [])

    async def rerank_one_subq(subq: dict) -> tuple:
        sub_question_id = subq.get("sub_question_id")
        sub_question = subq.get("sub_question")
        docs = raw_results_dump.get(sub_question_id, [])

        if not docs:
            return (sub_question_id, [], {"doc_count": 0, "api_time": 0})

        rerank_query = f"原始问题：{state['question']}\n当前子问题：{sub_question}"

        try:
            api_start = time.perf_counter()
            ranked_docs = await asyncio.to_thread(
                reranker.rerank_dicts,
                query=rerank_query,
                documents=docs,
                top_k=top_k
            )
            api_elapsed = time.perf_counter() - api_start
            return (sub_question_id, ranked_docs, {"doc_count": len(docs), "api_time": api_elapsed})
        except Exception as e:
            logger.warning(f"Rerank failed for {sub_question_id}: {str(e)}")
            return (sub_question_id, [], {"doc_count": len(docs), "api_time": 0, "error": str(e)})

    # Concurrent rerank (真实计时)
    rerank_start = time.perf_counter()
    tasks = [rerank_one_subq(subq) for subq in sub_questions]
    results = await asyncio.gather(*tasks)
    rerank_elapsed = time.perf_counter() - rerank_start
    ledger.add_time("rerank_api_time", rerank_elapsed)

    # Result collection
    with ledger.timing_block("result_collect_time"):
        reranked = {}
        api_timings = []
        total_reranked = 0
        for sub_question_id, ranked_docs, timing_info in results:
            reranked[sub_question_id] = ranked_docs
            api_timings.append(timing_info)
            total_reranked += len(ranked_docs)

    # Logging
    with ledger.timing_block("logging_time"):
        logger.info(f"Rerank completed: {len(reranked)} sub_questions, elapsed={rerank_elapsed:.2f}s")

    ledger.set_api_time(sum(t.get("api_time", 0) for t in api_timings))
    ledger.set_input_summary({"sub_questions_count": len(sub_questions)})
    ledger.set_output_summary({"reranked_results_count": total_reranked})
    ledger.end_stage()

    trajectory_record = {
        "stage": "rerank",
        "round_id": state["round_id"],
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"top_k": top_k, "concurrent": True},
        "observation": {
            "reranked_results_count": total_reranked,
            "api_timings": api_timings
        }
    }

    return {
        "reranked_results_by_round": [reranked],
        "trajectory": [trajectory_record]
    }


async def evidence_selector_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Select useful evidence from reranked results.

    计时口径说明：
    - internal_breakdown 只记录互不重叠的 wall-clock 时间；
    - selector_parallel_wall_time 是整个并发 evidence selection 子任务的实际等待时间，
      已经包含子任务内的 doc truncate / prompt build / LLM / parse / fallback；
    - 各子任务的累计 LLM 时间、prompt 时间、parse 时间等放入 parallel_stats，
      不参与 internal_breakdown 求和，避免双计数。
    """
    ledger = get_timing_ledger()
    ledger.start_stage("evidence_selector", state["round_id"])

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})
    selector_cfg = agent_cfg.get("selector", {})
    min_evidence_count = selector_cfg.get("min_evidence_per_sub_question", 3)
    max_doc_chars = selector_cfg.get("max_doc_chars", 500)

    # Input preparation
    with ledger.timing_block("input_prepare_time"):
        reranked = state["reranked_results_by_round"][-1] if state.get("reranked_results_by_round") else {}
        sub_questions = state.get("sub_questions", [])
        model_base_config = get_model_config(model_cfg)
        selector_model = configurable_model.with_config({
            "model": model_cfg.get("selector_model", "openai:deepseek-v4-pro"),
            "max_tokens": model_cfg.get("selector_model_max_tokens", 500),
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"]
        })

    async def select_evidence_for_subq(subq: dict) -> dict:
        sub_question_id = subq.get("sub_question_id")
        docs = reranked.get(sub_question_id, [])

        if not docs:
            return {
                "sub_question_id": sub_question_id,
                "useful_indices": [],
                "reasons": [],
                "doc_count": 0,
                "llm_time": 0.0,
                "trunc_time": 0.0,
                "prompt_time": 0.0,
                "parse_time": 0.0,
                "fallback_time": 0.0,
            }

        # Doc truncation
        trunc_start = time.perf_counter()
        slim_docs = slim_docs_for_selector(docs, max_doc_chars=max_doc_chars)
        trunc_elapsed = time.perf_counter() - trunc_start

        # Prompt build
        prompt_build_start = time.perf_counter()
        prompt = EVIDENCE_SELECTOR_PROMPT.format(
            original_question=state["question"],
            sub_question=json.dumps(subq, ensure_ascii=False),
            reranked_results=json.dumps(slim_docs, ensure_ascii=False),
            min_evidence_count=min_evidence_count
        )
        prompt_elapsed = time.perf_counter() - prompt_build_start

        # LLM call
        llm_start = time.perf_counter()
        response = await selector_model.ainvoke([HumanMessage(content=prompt)])
        llm_elapsed = time.perf_counter() - llm_start

        # Parse
        parse_start = time.perf_counter()
        selection = parse_json_with_fallback(response.content)
        useful_indices = selection.get("useful_indices", [])
        reasons = selection.get("reasons", [])
        parse_elapsed = time.perf_counter() - parse_start

        # Fallback fill
        fallback_start = time.perf_counter()
        if len(useful_indices) < min_evidence_count and len(docs) > len(useful_indices):
            for i in range(len(docs)):
                if i not in useful_indices:
                    useful_indices.append(i)
                    reasons.append(f"FALLBACK: 自动补充 rerank top {i}")
                    if len(useful_indices) >= min_evidence_count:
                        break
        fallback_elapsed = time.perf_counter() - fallback_start

        return {
            "sub_question_id": sub_question_id,
            "useful_indices": useful_indices,
            "reasons": reasons,
            "doc_count": len(docs),
            "llm_time": llm_elapsed,
            "trunc_time": trunc_elapsed,
            "prompt_time": prompt_elapsed,
            "parse_time": parse_elapsed,
            "fallback_time": fallback_elapsed,
        }

    # Concurrent selector tasks.
    # 注意：selector_parallel_wall_time 是整个 gather 的 wall time，包含子任务中的所有步骤，
    # 因此不要再把 trunc_total/prompt_total/parse_total 计入 internal_breakdown。
    selector_parallel_start = time.perf_counter()
    results = await asyncio.gather(*[select_evidence_for_subq(subq) for subq in sub_questions])
    selector_parallel_elapsed = time.perf_counter() - selector_parallel_start
    ledger.add_time("selector_parallel_wall_time", selector_parallel_elapsed)

    # Parallel stats: cumulative timings, for diagnostics only.
    llm_total = sum(r.get("llm_time", 0.0) for r in results)
    trunc_total = sum(r.get("trunc_time", 0.0) for r in results)
    prompt_total = sum(r.get("prompt_time", 0.0) for r in results)
    parse_total = sum(r.get("parse_time", 0.0) for r in results)
    fallback_total = sum(r.get("fallback_time", 0.0) for r in results)
    max_subq_llm_time = max((r.get("llm_time", 0.0) for r in results), default=0.0)

    ledger.set_parallel_stats("llm_total_time", llm_total)
    ledger.set_parallel_stats("llm_wall_time", max_subq_llm_time)
    ledger.set_parallel_stats("selector_parallel_wall_time", selector_parallel_elapsed)
    ledger.set_parallel_stats("doc_truncate_total_time", trunc_total)
    ledger.set_parallel_stats("prompt_build_total_time", prompt_total)
    ledger.set_parallel_stats("parse_total_time", parse_total)
    ledger.set_parallel_stats("fallback_total_time", fallback_total)
    ledger.set_parallel_stats("sub_question_count", len(sub_questions))
    ledger.set_parallel_stats("api_total_time_semantics", "sum_of_parallel_llm_calls")

    # Evidence ID generation
    evidence_gen_start = time.perf_counter()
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
            "llm_time": result["llm_time"],
            "trunc_time": result.get("trunc_time", 0.0),
            "prompt_time": result.get("prompt_time", 0.0),
            "parse_time": result.get("parse_time", 0.0),
            "fallback_time": result.get("fallback_time", 0.0),
        })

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
                    "content_preview": doc.get("content", "")[:200],
                    "title": doc.get("title", ""),
                    "reason_to_keep": reason,
                    "source_sub_question_id": sub_question_id
                }
                new_evidence.append(evidence)

        selected_by_round[sub_question_id] = {
            "useful_indices": useful_indices,
            "reasons": reasons,
            "useful_evidence_count": len(useful_indices)
        }
    evidence_gen_elapsed = time.perf_counter() - evidence_gen_start
    ledger.add_time("evidence_id_generate_time", evidence_gen_elapsed)

    # Logging
    logging_start = time.perf_counter()
    logger.info(
        "Evidence selector completed: %s evidence, parallel_wall=%.2fs, total_llm=%.2fs",
        len(new_evidence), selector_parallel_elapsed, llm_total
    )
    logging_elapsed = time.perf_counter() - logging_start
    ledger.add_time("logging_time", logging_elapsed)

    # api_total_time is the cumulative time of all parallel LLM calls.
    ledger.set_api_time(llm_total)
    ledger.set_input_summary({"sub_questions_count": len(sub_questions), "max_doc_chars": max_doc_chars})
    ledger.set_output_summary({"selected_evidence_count": len(new_evidence)})
    ledger.end_stage()

    trajectory_record = {
        "stage": "evidence_selector",
        "round_id": state["round_id"],
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "parallel_stats": ledger.stages[-1].get("parallel_stats", {}),
        "action": {"min_evidence_count": min_evidence_count, "max_doc_chars": max_doc_chars},
        "observation": {"selected_evidence_count": len(new_evidence), "llm_timings": llm_timings}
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
    """Judge if evidence is sufficient to answer the question."""
    ledger = get_timing_ledger()
    ledger.start_stage("sufficiency_judge", state["round_id"])

    agent_cfg = get_agent_config(config)
    model_cfg = agent_cfg.get("model", {})
    max_search_rounds = agent_cfg.get("agent", {}).get("max_search_rounds", 3)

    # Input preparation (真实计时)
    with ledger.timing_block("input_prepare_time"):
        evidence_pool = state.get("evidence_pool", [])
        sub_questions = state.get("sub_questions", [])
        search_history = state.get("search_history", [])

    # Evidence pool format (真实计时)
    with ledger.timing_block("evidence_pool_format_time"):
        evidence_json = json.dumps(evidence_pool, ensure_ascii=False, indent=2)
        sub_questions_json = json.dumps(sub_questions, ensure_ascii=False, indent=2)
        search_history_json = json.dumps(search_history, ensure_ascii=False, indent=2)

    # Prompt build (真实计时)
    with ledger.timing_block("prompt_build_time"):
        prompt = SUFFICIENCY_JUDGE_PROMPT.format(
            original_question=state["question"],
            normalized_question=state.get("normalized_question", state["question"]),
            sub_questions=sub_questions_json,
            evidence_pool=evidence_json,
            search_history=search_history_json,
            current_round=state.get("round_id", 1),
            max_search_rounds=max_search_rounds
        )
        model_base_config = get_model_config(model_cfg)
        judge_model = configurable_model.with_config({
            "model": model_cfg.get("judge_model", "openai:deepseek-v4-pro"),
            "max_tokens": model_cfg.get("judge_model_max_tokens", 2000),
            "base_url": model_base_config.get("base_url"),
            "api_key": model_base_config.get("api_key"),
            "tags": ["langsmith:nostream"]
        })

    # LLM call (真实计时)
    llm_start = time.perf_counter()
    response = await judge_model.ainvoke([HumanMessage(content=prompt)])
    llm_elapsed = time.perf_counter() - llm_start
    ledger.add_time("llm_call_time", llm_elapsed)

    # Parse (真实计时)
    with ledger.timing_block("parse_time"):
        judgement = parse_json_with_fallback(response.content)

    # Logging (真实计时)
    with ledger.timing_block("logging_time"):
        logger.info(f"Sufficiency judge: round={state.get('round_id')}/{max_search_rounds}, action={judgement.get('action')}")

    ledger.set_api_time(llm_elapsed)
    ledger.set_input_summary({"evidence_pool_count": len(evidence_pool)})
    ledger.set_output_summary({"decision": judgement.get("action")})
    ledger.end_stage()

    trajectory_record = {
        "stage": "sufficiency_judge",
        "round_id": state["round_id"],
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"judgement": judgement},
        "observation": {"decision": judgement.get("action"), "llm_time": llm_elapsed}
    }

    update = {
        "covered_aspects": judgement.get("covered_aspects", []),
        "missing_aspects": judgement.get("missing_aspects", []),
        "contradictions": judgement.get("contradictions", []),
        "answer_outline": judgement.get("answer_outline", []),
        "trajectory": [trajectory_record]
    }

    current_round = state.get("round_id", 1)
    force_answer_on_max_round = agent_cfg.get("judge", {}).get("force_answer_on_max_round", True)

    if judgement.get("action") == "answer" or (force_answer_on_max_round and current_round >= max_search_rounds):
        update["next_action"] = "answer"
        return Command(goto="answer_node", update=update)

    update["next_action"] = "search"
    update["current_query_plan"] = judgement.get("next_round_query_plan", {"sub_questions": []})
    return Command(goto="followup_query_planner_node", update=update)


async def followup_query_planner_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Plan follow-up queries for the next search round.

    注意：使用真实计时，不人为添加耗时。
    """
    ledger = get_timing_ledger()
    next_round = state.get("round_id", 1) + 1
    ledger.start_stage("followup_query_planner", next_round)

    # 真实计时：获取 followup_plan
    reuse_start = time.perf_counter()
    followup_plan = state.get("current_query_plan", {"sub_questions": []})
    reuse_elapsed = time.perf_counter() - reuse_start
    ledger.add_time("reuse_plan_time", reuse_elapsed)

    # Logging (真实计时)
    logging_start = time.perf_counter()
    logger.debug(f"Followup query planner: round {next_round}, reuse_time={reuse_elapsed:.4f}s")
    logging_elapsed = time.perf_counter() - logging_start
    ledger.add_time("logging_time", logging_elapsed)

    ledger.set_output_summary({
        "round_increment": next_round,
        "mode": "reuse_judge_plan",
        "sub_questions_count": len(followup_plan.get("sub_questions", []))
    })
    ledger.end_stage()

    trajectory_record = {
        "stage": "followup_query_planner",
        "round_id": next_round,
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
        "action": {"query_plan": followup_plan, "mode": "reuse_judge_plan"},
        "observation": {"round_increment": next_round}
    }

    return {
        "round_id": next_round,
        "sub_questions": followup_plan.get("sub_questions", []),
        "search_history": [followup_plan],
        "trajectory": [trajectory_record]
    }


async def answer_node(state: FinanceAgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Generate the final answer from evidence pool."""
    ledger = get_timing_ledger()
    ledger.start_stage("answer", state.get("round_id"))

    agent_cfg = get_agent_config(config)
    save_trajectory = agent_cfg.get("agent", {}).get("save_trajectory", True)

    # Input preparation (真实计时)
    with ledger.timing_block("input_prepare_time"):
        final_answer = {
            "answer_outline": state.get("answer_outline", []),
            "evidence_pool": state.get("evidence_pool", []),
            "limitations": state.get("missing_aspects", []),
            "normalized_question": state.get("normalized_question"),
            "question_type": state.get("question_type")
        }

    # Trajectory save (真实计时)
    with ledger.timing_block("trajectory_save_time"):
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

    # Logging (真实计时)
    with ledger.timing_block("logging_time"):
        logger.info(f"Answer generated: outline_length={len(state.get('answer_outline', []))}")

    ledger.set_output_summary({"answer_outline_length": len(state.get("answer_outline", []))})
    ledger.end_stage()

    trajectory_record = {
        "stage": "answer",
        "round_id": state.get("round_id"),
        "timestamp": ledger.stages[-1]["node_start_time"],
        "start_time": ledger.stages[-1]["node_start_time"],
        "duration_seconds": ledger.stages[-1]["node_total_time"],
        "timing_source": "node_total_time",
        "api_total_time": ledger.stages[-1].get("api_total_time"),
        "node_start_time": ledger.stages[-1]["node_start_time"],
        "node_end_time": ledger.stages[-1]["node_end_time"],
        "node_total_time": ledger.stages[-1]["node_total_time"],
        "internal_breakdown": ledger.stages[-1]["internal_breakdown"],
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

    注意：
    - 组件初始化统一通过 initialize_components() 完成；
    - 不在本函数中创建未使用的局部 search_env / reranker，避免重复初始化和计时归因混乱；
    - 节点运行时通过 get_search_env()/get_reranker()/get_agent_config() 读取全局或 config 注入组件。
    """
    initialize_components(
        search_tools_config_path=search_tools_config_path,
        rerank_config_path=rerank_config_path,
        agent_config_path=agent_config_path,
        force=False,
    )

    agent_config = _global_agent_config or load_agent_config(agent_config_path)
    search_cfg = agent_config.get("search", {})
    concurrent = search_cfg.get("concurrent", True)
    max_workers = search_cfg.get("max_workers", 20)
    logger.info(f"Building graph: concurrent={concurrent}, max_workers={max_workers}")

    builder = StateGraph(
        FinanceAgentState,
        input=FinanceInputState,
        config_schema=RunnableConfig
    )

    builder.add_node("question_planner", question_planner_node)
    builder.add_node("search_node", search_node)
    builder.add_node("rerank_node", rerank_node)
    builder.add_node("evidence_selector", evidence_selector_node)
    builder.add_node("sufficiency_judge", sufficiency_judge_node)
    builder.add_node("followup_query_planner_node", followup_query_planner_node)
    builder.add_node("answer_node", answer_node)

    builder.add_edge(START, "question_planner")
    builder.add_edge("question_planner", "search_node")
    builder.add_edge("search_node", "rerank_node")
    builder.add_edge("rerank_node", "evidence_selector")
    builder.add_edge("evidence_selector", "sufficiency_judge")
    builder.add_edge("followup_query_planner_node", "search_node")
    builder.add_edge("answer_node", END)

    return builder.compile()


# Wrapper function with timing (包含 graph_build 计时)
async def run_with_timing(question: str, config: Optional[Dict] = None) -> Dict[str, Any]:
    """Run the finance deep researcher with complete timing tracking.

    修复点：
    - 声明 global _global_graph，避免 UnboundLocalError；
    - graph_build 放入 pipeline 内部，避免 stage_stats_sum 与 pipeline_total_time 口径不一致；
    - 无论 graph_build 或 graph.ainvoke 是否失败，都在 finally 中关闭 stage/pipeline/question 并输出 timing_report；
    - runtime_config 兼容传入 {"configurable": ...} 或直接传 configurable 内容两种方式。
    """
    global _global_graph

    ledger = reset_timing_ledger()
    ledger.start_question()

    status = "success"
    result: Dict[str, Any] = {}
    pipeline_started = False

    try:
        ledger.start_pipeline()
        pipeline_started = True

        # Graph build / reuse stage. 即使复用 graph，也记录一个极小 stage，保证 pipeline 账本闭合。
        ledger.start_stage("graph_build", round_id=0)
        graph_reused = _global_graph is not None
        try:
            if _global_graph is None:
                _global_graph = build_finance_deep_researcher()
            ledger.set_output_summary({"reused": graph_reused})
            ledger.end_stage()
        except Exception:
            logger.exception("Graph build failed")
            ledger.end_stage(status="failed")
            raise

        initial_state = {"question": question}
        if config and "configurable" in config:
            runtime_config = config
        else:
            runtime_config = {"configurable": config or {}}

        invoke_result = await _global_graph.ainvoke(initial_state, runtime_config)
        result = dict(invoke_result or {})

    except Exception as e:
        status = "failed"
        result = {"error": str(e)}
        logger.exception("Pipeline failed")

        # 如果异常发生时仍有未关闭 stage，尽量关闭，保证 timing_report 可用。
        if getattr(ledger, "_current_stage", None) is not None:
            try:
                ledger.end_stage(status="failed")
            except Exception:
                logger.exception("Failed to close current timing stage after exception")

    finally:
        if pipeline_started:
            try:
                ledger.end_pipeline()
            except Exception:
                logger.exception("Failed to end pipeline timing")

        try:
            ledger.end_question()
        except Exception:
            logger.exception("Failed to end question timing")

        timing_report = ledger.build_full_report()
        # 兼容旧测试脚本：直接提供 timing_data，避免外层再用相邻 timestamp 差分重新计算。
        result["timing_report"] = timing_report
        result["timing_data"] = timing_report
        result["status"] = status
        result["timing_source"] = "timing_report_node_total_time"

        # 打印格式化报告。如果 format 失败，不影响主流程。
        try:
            print(format_timing_report(timing_report))
        except Exception:
            logger.exception("Failed to format timing report")

    return result


# Default compiled graph for langgraph.json
# LangGraph 配置需要暴露 compiled graph；同时让 run_with_timing 复用该 graph，避免重复构建。
finance_deep_researcher = build_finance_deep_researcher()
_global_graph = finance_deep_researcher