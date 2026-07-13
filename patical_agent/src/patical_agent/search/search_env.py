"""Search environment for concurrent execution across multiple search tools.

Provides SearchEnv that orchestrates queries across a registry of HttpSearchTool
instances, with support for concurrent execution via ThreadPoolExecutor.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any

from patical_agent.schemas import SearchResult
from patical_agent.search.http_search_tool import HttpSearchTool

logger = logging.getLogger(__name__)


class SearchEnv:
    """Environment for executing search queries across multiple tools.

    Features:
    - Concurrent execution enabled by default
    - Configurable max concurrency
    - Individual search failures don't affect the whole batch
    - Search statistics: success/failure counts
    """

    def __init__(
        self,
        tool_registry: Dict[str, HttpSearchTool],
        concurrent: bool = True,
        max_workers: int = 20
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
            query_plan: Query plan containing sub_questions with tool_queries.
                Format: {"sub_questions": [{"sub_question_id": str, "tool_queries": {tool_name: query|[...]}}]}
            top_k_per_tool: Maximum results per tool per query

        Returns:
            Dictionary mapping sub_question_id to list of SearchResult
        """
        start_time = time.time()
        logger.info(
            "SearchEnv.run: concurrent=%s, max_workers=%s",
            self.concurrent, self.max_workers
        )

        if self.concurrent:
            results, stats = self._run_concurrent(query_plan, top_k_per_tool)
        else:
            results, stats = self._run_serial(query_plan, top_k_per_tool)

        elapsed = time.time() - start_time
        logger.info(
            "SearchEnv completed: "
            "total_tasks=%d, success=%d, failed=%d, results=%d, elapsed=%.2fs",
            stats["total_tasks"], stats["success_tasks"],
            stats["failed_tasks"], stats["total_results"], elapsed
        )

        return results

    def _run_serial(
        self,
        query_plan: Dict[str, Any],
        top_k_per_tool: int
    ) -> tuple:
        """Execute searches serially (fallback mode)."""
        results_by_sub_question: Dict[str, List[SearchResult]] = {}
        stats = {
            "total_tasks": 0,
            "success_tasks": 0,
            "failed_tasks": 0,
            "total_results": 0,
            "elapsed_time": 0
        }

        sub_questions = query_plan.get("sub_questions", [])
        logger.debug("Processing %d sub_questions in serial mode", len(sub_questions))

        for subq in sub_questions:
            sub_question_id = subq.get("sub_question_id")
            tool_queries = subq.get("tool_queries", {})
            time_range = subq.get("time_range")  # optional per-sub-question time range

            results_by_sub_question[sub_question_id] = []

            for tool_name, query_value in tool_queries.items():
                if query_value is None:
                    continue

                if tool_name not in self.tool_registry:
                    logger.warning("Tool %s not in registry", tool_name)
                    continue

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
                            top_k=top_k_per_tool,
                            time_range=time_range,
                        )
                        results_by_sub_question[sub_question_id].extend(results)
                        stats["success_tasks"] += 1
                        stats["total_results"] += len(results)
                        logger.debug(
                            "%s returned %d results for query '%s...'",
                            tool_name, len(results), query[:30]
                        )
                    except Exception as e:
                        stats["failed_tasks"] += 1
                        logger.warning("%s failed: %s", tool_name, str(e))

        return results_by_sub_question, stats

    def _run_concurrent(
        self,
        query_plan: Dict[str, Any],
        top_k_per_tool: int
    ) -> tuple:
        """Execute searches concurrently using ThreadPoolExecutor."""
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
            time_range = subq.get("time_range")  # optional per-sub-question time range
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

                    tasks.append((sub_question_id, tool_name, query, top_k_per_tool, time_range))
                    stats["total_tasks"] += 1

        if not tasks:
            return results_by_sub_question, stats

        def execute_task(task):
            """Execute a single search task."""
            sub_question_id, tool_name, query, top_k, time_range = task
            tool = self.tool_registry[tool_name]
            task_start_time = time.time()
            try:
                results = tool.search(
                    query=query,
                    sub_question_id=sub_question_id,
                    top_k=top_k,
                    time_range=time_range,
                )
                task_elapsed = time.time() - task_start_time
                return (sub_question_id, results, True, None, task_elapsed, tool_name)
            except Exception as e:
                task_elapsed = time.time() - task_start_time
                return (sub_question_id, [], False, str(e), task_elapsed, tool_name)

        start_time = time.time()
        tool_timings = []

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
                    logger.warning(
                        "Search failed: tool=%s, query='%s...', error=%s",
                        task[1], task[2][:30], error
                    )

        stats["elapsed_time"] = time.time() - start_time
        stats["tool_timings"] = tool_timings

        if tool_timings:
            slowest = max(tool_timings, key=lambda x: x["elapsed"])
            logger.info(
                "Slowest search: %s took %.2fs",
                slowest["tool"], slowest["elapsed"]
            )

        return results_by_sub_question, stats