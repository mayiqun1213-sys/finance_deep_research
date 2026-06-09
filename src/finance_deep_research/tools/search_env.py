"""Search environment for Finance Deep Research Agent."""

from typing import Dict, List, Any, Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor

from finance_deep_research.schemas import SearchResult
from finance_deep_research.tools.http_search_tool import HttpSearchTool


class SearchEnv:
    """Environment for executing search queries across multiple tools."""

    def __init__(
        self,
        tool_registry: Dict[str, HttpSearchTool],
        concurrent: bool = False,
        max_workers: int = 5
    ):
        """Initialize the search environment.

        Args:
            tool_registry: Dictionary of tool name to HttpSearchTool
            concurrent: Whether to execute searches concurrently
            max_workers: Maximum number of concurrent workers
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
        if self.concurrent:
            return self._run_concurrent(query_plan, top_k_per_tool)
        else:
            return self._run_serial(query_plan, top_k_per_tool)

    def _run_serial(
        self,
        query_plan: Dict[str, Any],
        top_k_per_tool: int
    ) -> Dict[str, List[SearchResult]]:
        """Execute searches serially.

        Args:
            query_plan: Query plan dictionary
            top_k_per_tool: Maximum results per tool

        Returns:
            Results grouped by sub_question_id
        """
        results_by_sub_question: Dict[str, List[SearchResult]] = {}

        sub_questions = query_plan.get("sub_questions", [])
        print(f"DEBUG SearchEnv: Processing {len(sub_questions)} sub_questions")

        for subq in sub_questions:
            sub_question_id = subq.get("sub_question_id")
            tool_queries = subq.get("tool_queries", {})

            print(f"DEBUG SearchEnv: sub_question_id={sub_question_id}, tool_queries keys={list(tool_queries.keys())}")

            results_by_sub_question[sub_question_id] = []

            for tool_name, query_value in tool_queries.items():
                if query_value is None:
                    print(f"DEBUG SearchEnv: Skipping {tool_name} - query is None")
                    continue

                if tool_name not in self.tool_registry:
                    print(f"DEBUG SearchEnv: Skipping {tool_name} - tool not in registry")
                    continue

                # Handle both single query and list of queries
                queries = query_value if isinstance(query_value, list) else [query_value]
                print(f"DEBUG SearchEnv: Tool {tool_name}, queries: {queries}")

                for query in queries:
                    if not query:
                        print(f"DEBUG SearchEnv: Empty query for {tool_name}")
                        continue

                    print(f"DEBUG SearchEnv: Calling {tool_name}.search(query='{query[:50]}...')")
                    tool = self.tool_registry[tool_name]
                    results = tool.search(
                        query=query,
                        sub_question_id=sub_question_id,
                        top_k=top_k_per_tool
                    )
                    print(f"DEBUG SearchEnv: {tool_name} returned {len(results)} results")
                    results_by_sub_question[sub_question_id].extend(results)

        return results_by_sub_question

    def _run_concurrent(
        self,
        query_plan: Dict[str, Any],
        top_k_per_tool: int
    ) -> Dict[str, List[SearchResult]]:
        """Execute searches concurrently using ThreadPoolExecutor.

        Args:
            query_plan: Query plan dictionary
            top_k_per_tool: Maximum results per tool

        Returns:
            Results grouped by sub_question_id
        """
        results_by_sub_question: Dict[str, List[SearchResult]] = {}
        tasks = []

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

        # Execute tasks concurrently
        def execute_task(task):
            sub_question_id, tool_name, query, top_k = task
            tool = self.tool_registry[tool_name]
            return (sub_question_id, tool.search(
                query=query,
                sub_question_id=sub_question_id,
                top_k=top_k
            ))

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = executor.map(execute_task, tasks)

            for sub_question_id, search_results in results:
                results_by_sub_question[sub_question_id].extend(search_results)

        return results_by_sub_question