"""Initial Planner node for the Search Agent.

The Initial Planner is the first node in the agent pipeline. It takes the user's
original question and produces a list of atomic sub-questions, each with both
keyword and semantic query variants for downstream search.

Key features:
- LLM-agnostic: accepts any OpenAI-compatible client
- Structured output with Pydantic validation
- JSON parse fallback (handles markdown code fences)
- Retry on parse failure
- Deterministic fallback on total failure
- Can be used standalone or as a LangGraph node
"""

import inspect
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional

from patical_agent.planner.models import InitialPlannerOutput, SearchQuery
from patical_agent.planner.prompts import (
    INITIAL_PLANNER_SYSTEM_PROMPT,
    INITIAL_PLANNER_USER_PROMPT,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

def parse_json_with_fallback(
    text: str,
    fallback: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Parse JSON from LLM output with markdown code fence extraction.

    Args:
        text: Raw LLM output text
        fallback: Optional fallback dict if parsing fails

    Returns:
        Parsed JSON dict, or fallback if parsing fails
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting from ```json ... ``` block
    if "```json" in text:
        start = text.find("```json") + 7
        end = text.find("```", start)
        if end > start:
            try:
                return json.loads(text[start:end].strip())
            except json.JSONDecodeError:
                pass

    # Try extracting from ``` ... ``` block
    if "```" in text:
        start = text.find("```") + 3
        end = text.find("```", start)
        if end > start:
            try:
                return json.loads(text[start:end].strip())
            except json.JSONDecodeError:
                pass

    if fallback is not None:
        return fallback

    return {"search_queries": []}


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------

def build_fallback_output(original_question: str) -> InitialPlannerOutput:
    """Build a fallback output wrapping the original question as a single search query.

    This is only used when the LLM call fails entirely (network error, etc.).
    It should never be used as a substitute for proper planning.
    """
    return InitialPlannerOutput(
        normalized_question=original_question,
        search_queries=[
            SearchQuery(
                query_id="SQ1",
                query=original_question,
            )
        ]
    )


# ---------------------------------------------------------------------------
# Initial Planner
# ---------------------------------------------------------------------------

@dataclass
class InitialPlannerConfig:
    """Configuration for the Initial Planner node."""

    model: str = field(
        default_factory=lambda: os.environ.get("PLANNER_MODEL", "deepseek-v4-flash")
    )
    base_url: str = field(
        default_factory=lambda: os.environ.get(
            "PLANNER_BASE_URL", "http://llm-gateway.respool2.wmcloud-stg.com/api/v3"
        )
    )
    api_key: str = field(
        default_factory=lambda: os.environ.get("PLANNER_API_KEY", "")
    )
    max_tokens: int = 4000
    temperature: float = 0.0
    max_retries: int = 1
    response_format: Optional[Dict[str, Any]] = field(
        default_factory=lambda: {"type": "json_object"}
    )


class InitialPlanner:
    """Initial Planner node for the Search Agent.

    Usage:
        from openai import OpenAI

        client = OpenAI(base_url="...", api_key="...")
        planner = InitialPlanner(client)
        result = planner.plan("宁德时代在欧洲的产能布局如何？")
        # result.search_queries -> [SearchQuery(...), ...]
    """

    def __init__(
        self,
        client: Any,  # OpenAI-compatible client
        config: Optional[InitialPlannerConfig] = None,
    ):
        """Initialize the Initial Planner.

        Args:
            client: An OpenAI-compatible client instance
            config: Optional configuration overrides
        """
        self.client = client
        self.config = config or InitialPlannerConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(
        self,
        original_question: str,
        current_date: Optional[str] = None,
    ) -> InitialPlannerOutput:
        """Decompose a user question into atomic search queries.

        Args:
            original_question: The user's raw question
            current_date: Optional date string for time reference (default: today)

        Returns:
            InitialPlannerOutput with validated search_queries

        Raises:
            ValueError: If original_question is empty
        """
        if not original_question or not original_question.strip():
            raise ValueError("original_question must not be empty")

        current_date = current_date or date.today().isoformat()

        # Attempt LLM call with retry on parse failure
        logger.info(
            "InitialPlanner.plan: question='%s...', date=%s, model=%s",
            original_question[:80], current_date, self.config.model
        )

        for attempt in range(self.config.max_retries + 1):
            try:
                raw_output = self._call_llm(original_question, current_date)
                parsed = self._parse_output(raw_output)
                return parsed
            except Exception as e:
                logger.warning(
                    "InitialPlanner attempt %d/%d failed: %s",
                    attempt + 1, self.config.max_retries + 1, e
                )
                if attempt >= self.config.max_retries:
                    break

        # Total failure — use fallback
        logger.error(
            "InitialPlanner failed after %d retries, using fallback",
            self.config.max_retries + 1
        )
        return build_fallback_output(original_question)

    async def aplan(
        self,
        original_question: str,
        current_date: Optional[str] = None,
    ) -> InitialPlannerOutput:
        """Async version of plan()."""
        if not original_question or not original_question.strip():
            raise ValueError("original_question must not be empty")

        current_date = current_date or date.today().isoformat()

        for attempt in range(self.config.max_retries + 1):
            try:
                raw_output = await self._acall_llm(original_question, current_date)
                parsed = self._parse_output(raw_output)
                return parsed
            except Exception as e:
                logger.warning(
                    "InitialPlanner attempt %d/%d failed: %s",
                    attempt + 1, self.config.max_retries + 1, e
                )
                if attempt >= self.config.max_retries:
                    break

        logger.error(
            "InitialPlanner failed after %d retries, using fallback"
        )
        return build_fallback_output(original_question)

    # ------------------------------------------------------------------
    # Internal: LLM call
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        original_question: str,
        current_date: str
    ) -> list:
        """Build the message list for the LLM call."""
        system = INITIAL_PLANNER_SYSTEM_PROMPT.replace("{current_date}", current_date)
        user = INITIAL_PLANNER_USER_PROMPT.format(original_question=original_question)
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _call_llm(self, original_question: str, current_date: str) -> str:
        """Call the LLM and return raw text output."""
        messages = self._build_messages(original_question, current_date)

        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if self.config.response_format is not None:
            kwargs["response_format"] = self.config.response_format

        response = self.client.chat.completions.create(**kwargs)

        content = response.choices[0].message.content
        logger.debug("LLM response length: %d chars", len(content) if content else 0)
        return content or ""

    async def _acall_llm(self, original_question: str, current_date: str) -> str:
        """Async version of _call_llm.

        Uses inspect.iscoroutinefunction() to reliably detect whether the
        client's create method is async (AsyncOpenAI) or sync (OpenAI).
        """
        import asyncio

        messages = self._build_messages(original_question, current_date)

        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if self.config.response_format is not None:
            kwargs["response_format"] = self.config.response_format

        create_method = self.client.chat.completions.create
        if inspect.iscoroutinefunction(create_method):
            response = await create_method(**kwargs)
        else:
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.client.chat.completions.create(**kwargs),
            )

        content = response.choices[0].message.content
        return content or ""

    # ------------------------------------------------------------------
    # Internal: parse + validate
    # ------------------------------------------------------------------

    def _parse_output(self, raw_text: str) -> InitialPlannerOutput:
        """Parse raw LLM text into validated InitialPlannerOutput.

        Raises:
            ValueError: If parsing or validation fails
        """
        parsed = parse_json_with_fallback(raw_text)

        # Validate required keys
        if "normalized_question" not in parsed or not parsed.get("normalized_question"):
            raise ValueError(
                f"LLM output missing 'normalized_question' key. "
                f"Keys found: {list(parsed.keys())}"
            )
        if "search_queries" not in parsed:
            raise ValueError(
                f"LLM output missing 'search_queries' key. "
                f"Keys found: {list(parsed.keys())}"
            )

        normalized_question = str(parsed.get("normalized_question") or "").strip()
        search_queries_raw = parsed["search_queries"]
        if not isinstance(search_queries_raw, list):
            raise ValueError(
                f"'search_queries' must be a list, got {type(search_queries_raw)}"
            )

        if len(search_queries_raw) == 0:
            raise ValueError("'search_queries' list is empty")

        # Build SearchQuery list with validation
        search_queries = []
        for i, sq_raw in enumerate(search_queries_raw):
            if not isinstance(sq_raw, dict):
                raise ValueError(
                    f"search_query[{i}] must be a dict, got {type(sq_raw)}"
                )

            # Validate required fields exist
            missing = []
            for field in ["query_id", "query"]:
                if field not in sq_raw or not sq_raw[field]:
                    missing.append(field)

            if missing:
                raise ValueError(
                    f"search_query[{i}] missing required fields: {missing}"
                )

            search_queries.append(SearchQuery(**sq_raw))

        output = InitialPlannerOutput(
            normalized_question=normalized_question,
            search_queries=search_queries,
        )

        # Validate continuity
        if not output.validate_continuity():
            # Auto-fix: renumber query_ids
            logger.warning(
                "query_ids not contiguous, auto-fixing. "
                "Got: %s",
                [sq.query_id for sq in search_queries]
            )
            for i, sq in enumerate(search_queries):
                sq.query_id = f"SQ{i + 1}"

        # Validate non-empty queries
        if not output.validate_non_empty_queries():
            raise ValueError(
                "Some search_queries have empty query fields"
            )

        logger.info(
            "InitialPlanner parsed %d search_queries: %s",
            len(search_queries),
            [sq.query_id for sq in search_queries]
        )

        return output

    # ------------------------------------------------------------------
    # LangGraph node interface
    # ------------------------------------------------------------------

    def to_dict_list(self, output: InitialPlannerOutput) -> List[Dict[str, Any]]:
        """Convert InitialPlannerOutput search_queries to a list of dicts for downstream state."""
        return [sq.model_dump() for sq in output.search_queries]

    def to_state_dict(self, output: InitialPlannerOutput) -> Dict[str, Any]:
        """Convert InitialPlannerOutput to a state patch for downstream graph nodes."""
        return {
            "normalized_question": output.normalized_question,
            "search_queries": self.to_dict_list(output),
        }


# ---------------------------------------------------------------------------
# Convenience: LangGraph node function
# ---------------------------------------------------------------------------

def build_initial_planner_node(
    planner: InitialPlanner,
) -> callable:
    """Build a LangGraph-compatible node function from an InitialPlanner instance.

    Args:
        planner: A configured InitialPlanner instance

    Returns:
        An async callable suitable for use as a LangGraph node

    Usage:
        from openai import OpenAI
        client = OpenAI(base_url="...", api_key="...")
        planner = InitialPlanner(client)
        planner_node = build_initial_planner_node(planner)

        # In LangGraph:
        graph.add_node("initial_planner", planner_node)
    """

    async def initial_planner_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """LangGraph node: reads original_question, writes search_queries.

        Raises:
            ValueError: If original_question is missing from state.
        """
        original_question = state.get("original_question", "")
        current_date = state.get("current_date")

        if not original_question:
            raise ValueError(
                "initial_planner_node: 'original_question' is missing or empty in state. "
                "The Initial Planner requires a non-empty question to produce search_queries."
            )

        output = await planner.aplan(
            original_question=original_question,
            current_date=current_date,
        )

        return planner.to_state_dict(output)

    return initial_planner_node