"""Search environment for Finance Deep Research Agent.

优化版本：
1. 默认启用并发搜索
2. 使用 logging 替代 print
3. 搜索异常统计
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Optional

from finance_deep_research.schemas import SearchResult
from finance_deep_research.tools.http_search_tool import HttpSearchTool

logger = logging.getLogger(__name__)


class SearchEnv:
    """Environment for executing search queries across multiple tools.

    优化特性：
    - 默认启用并发执行
    - 可配置最大并发数
    - 异常处理：单个搜索失败不影响整体
    - 搜索统计：成功/失败计数
    """

    def __init__(
        self,
        tool_registry: Dict[str, HttpSearchTool],
        concurrent: bool = True,  # 默认启用并发
        max_workers: int = 20     # 默认20个并发
    ):
        """Initialize the search environment.

        Args:
            tool_registry: Dictionary of tool name to HttpSearchTool
            concurrent: Whether to execute searches concurrently (default: True)
            max_workers: Maximum number of concurrent workers (default: 20)
        """
        self.tool_registry = tool_registry
        self.concurrent = concurrent
        self.max_workers = max_workers

    def run(
        self,
        query_plan: Dict[str, Any],
        top_k_per_tool: int = 5
    ) -> Dict[str, List[SearchResult]]:
        """Execute searches based on query plan.

        Args:
            query_plan: Query plan containing sub_questions with tool_queries
            top_k_per_tool: Maximum results per tool per query

        Returns:
            Dictionary mapping sub_question_id to list of SearchResult
        """
        start_time = time.time()
        logger.info(f"SearchEnv.run: concurrent={self.concurrent}, max_workers={self.max_workers}")

        if self.concurrent:
            results, stats = self._run_concurrent(query_plan, top_k_per_tool)
        else:
            results, stats = self._run_serial(query_plan, top_k_per_tool)

        elapsed = time.time() - start_time
        logger.info(
            f"SearchEnv completed: "
            f"total_tasks={stats['total_tasks']}, "
            f"success={stats['success_tasks']}, "
            f"failed={stats['failed_tasks']}, "
            f"results={stats['total_results']}, "
            f"elapsed={elapsed:.2f}s"
        )

        return results

    def _run_serial(
        self,
        query_plan: Dict[str, Any],
        top_k_per_tool: int
    ) -> tuple[Dict[str, List[SearchResult]], Dict[str, Any]]:
        """Execute searches serially (fallback mode).

        Returns:
            Tuple of (results_by_sub_question, stats)
        """
        results_by_sub_question: Dict[str, List[SearchResult]] = {}
        stats = {
            "total_tasks": 0,
            "success_tasks": 0,
            "failed_tasks": 0,
            "total_results": 0,
            "elapsed_time": 0
        }

        sub_questions = query_plan.get("sub_questions", [])
        logger.debug(f"Processing {len(sub_questions)} sub_questions in serial mode")

        for subq in sub_questions:
            sub_question_id = subq.get("sub_question_id")
            tool_queries = subq.get("tool_queries", {})

            results_by_sub_question[sub_question_id] = []

            for tool_name, query_value in tool_queries.items():
                if query_value is None:
                    continue

                if tool_name not in self.tool_registry:
                    logger.warning(f"Tool {tool_name} not in registry")
                    continue

                # Handle both single query and list of queries
                queries = query_value if isinstance(query_value, list) else [query_value]

                for query in queries:
                    if not query:
                        continue

                    stats["total_tasks"] += 1
                    tool = self.tool_registry[tool_name]

                    try:
                        results = tool.search(
                            query=query,
                            sub_question_id=sub_question_id,
                            top_k=top_k_per_tool
                        )
                        results_by_sub_question[sub_question_id].extend(results)
                        stats["success_tasks"] += 1
                        stats["total_results"] += len(results)
                        logger.debug(f"{tool_name} returned {len(results)} results for query '{query[:30]}...'")
                    except Exception as e:
                        stats["failed_tasks"] += 1
                        logger.warning(f"{tool_name} failed: {str(e)}")

        return results_by_sub_question, stats

    def _run_concurrent(
        self,
        query_plan: Dict[str, Any],
        top_k_per_tool: int
    ) -> tuple[Dict[str, List[SearchResult]], Dict[str, Any]]:
        """Execute searches concurrently using ThreadPoolExecutor.

        Returns:
            Tuple of (results_by_sub_question, stats)
        """
        results_by_sub_question: Dict[str, List[SearchResult]] = {}
        tasks = []
        stats = {
            "total_tasks": 0,
            "success_tasks": 0,
            "failed_tasks": 0,
            "total_results": 0,
            "elapsed_time": 0,
            "concurrent": True,
            "max_workers": self.max_workers
        }

        # Build all search tasks
        for subq in query_plan.get("sub_questions", []):
            sub_question_id = subq.get("sub_question_id")
            tool_queries = subq.get("tool_queries", {})
            results_by_sub_question[sub_question_id] = []

            for tool_name, query_value in tool_queries.items():
                if query_value is None:
                    continue

                if tool_name not in self.tool_registry:
                    continue

                queries = query_value if isinstance(query_value, list) else [query_value]

                for query in queries:
                    if not query:
                        continue

                    tasks.append((sub_question_id, tool_name, query, top_k_per_tool))
                    stats["total_tasks"] += 1

        if not tasks:
            return results_by_sub_question, stats

        # Execute tasks concurrently with proper error handling
        def execute_task(task):
            """Execute a single search task."""
            sub_question_id, tool_name, query, top_k = task
            tool = self.tool_registry[tool_name]
            task_start_time = time.time()
            try:
                results = tool.search(
                    query=query,
                    sub_question_id=sub_question_id,
                    top_k=top_k
                )
                task_elapsed = time.time() - task_start_time
                return (sub_question_id, results, True, None, task_elapsed, tool_name)
            except Exception as e:
                task_elapsed = time.time() - task_start_time
                return (sub_question_id, [], False, str(e), task_elapsed, tool_name)

        start_time = time.time()
        tool_timings = []  # 记录每个工具的耗时

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(execute_task, task): task for task in tasks}

            for future in as_completed(futures):
                sub_question_id, results, success, error, task_elapsed, tool_name = future.result()
                results_by_sub_question[sub_question_id].extend(results)

                tool_timings.append({
                    "tool": tool_name,
                    "elapsed": task_elapsed,
                    "success": success,
                    "results_count": len(results) if success else 0
                })

                if success:
                    stats["success_tasks"] += 1
                    stats["total_results"] += len(results)
                else:
                    stats["failed_tasks"] += 1
                    task = futures[future]
                    logger.warning(f"Search failed: tool={task[1]}, query='{task[2][:30]}...', error={error}")

        stats["elapsed_time"] = time.time() - start_time
        stats["tool_timings"] = tool_timings  # 添加详细计时

        # 找出最慢的请求
        if tool_timings:
            slowest = max(tool_timings, key=lambda x: x["elapsed"])
            logger.info(f"Slowest search: {slowest['tool']} took {slowest['elapsed']:.2f}s")

        return results_by_sub_question, stats