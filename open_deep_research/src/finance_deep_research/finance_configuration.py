"""Configuration management for Finance Deep Research Agent."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field


class FinanceAgentConfiguration(BaseModel):
    """Configuration for Finance Deep Research Agent."""

    # Agent settings
    max_search_rounds: int = Field(
        default=3,
        description="Maximum number of search rounds before forcing answer"
    )
    max_sub_questions: int = Field(
        default=2,
        description="Maximum number of sub-questions per round"
    )
    search_top_k_per_tool: int = Field(
        default=5,
        description="Maximum results per tool per query"
    )
    rerank_top_k_per_sub_question: int = Field(
        default=6,
        description="Maximum diversified reranked results per sub-question"
    )
    rerank_candidate_pool: int = Field(
        default=15,
        description="Candidate count scored before document/source diversification"
    )
    save_trajectory: bool = Field(
        default=True,
        description="Whether to save trajectory to file"
    )
    trajectory_dir: str = Field(
        default="outputs/finance_trajectories",
        description="Directory to save trajectory files"
    )

    # Planner settings
    allow_null_tool_query: bool = Field(
        default=True,
        description="Allow planner to output null for irrelevant tools"
    )
    max_structured_output_retries: int = Field(
        default=2,
        description="Maximum retries for structured output parsing"
    )

    # Selector settings
    min_support_level: int = Field(
        default=2,
        description="Minimum support level to keep evidence"
    )
    max_evidence_per_sub_question: int = Field(
        default=5,
        description="Maximum evidence items per sub-question"
    )
    assessor_max_doc_chars: int = Field(
        default=800,
        description="Maximum characters per candidate passed to the assessor"
    )
    max_per_document: int = Field(default=1, description="Evidence slots allowed per physical document")
    min_external_candidates: int = Field(default=1, description="External candidates reserved when available")
    require_external: bool = Field(default=True, description="Route and retain external/public information")

    # Judge settings
    conservative_stop: bool = Field(
        default=True,
        description="Stop early if evidence seems sufficient"
    )
    force_answer_on_max_round: bool = Field(
        default=True,
        description="Force answer when reaching max_search_rounds"
    )

    # Search settings
    concurrent_search: bool = Field(
        default=False,
        description="Execute searches concurrently"
    )
    search_timeout: int = Field(
        default=15,
        description="Timeout for search requests in seconds"
    )
    fail_fast: bool = Field(
        default=False,
        description="Stop on first search error"
    )

    # Model settings
    planner_model: str = Field(
        default="openai:gpt-4.1",
        description="Model for question planning"
    )
    planner_model_max_tokens: int = Field(
        default=2000,
        description="Max tokens for planner model"
    )
    selector_model: str = Field(
        default="openai:gpt-4.1-mini",
        description="Model for evidence selection"
    )
    selector_model_max_tokens: int = Field(
        default=2000,
        description="Max tokens for selector model"
    )
    judge_model: str = Field(
        default="openai:gpt-4.1",
        description="Model for sufficiency judgement"
    )
    judge_model_max_tokens: int = Field(
        default=2000,
        description="Max tokens for judge model"
    )
    answer_model: str = Field(
        default="openai:gpt-4.1-mini",
        description="Model for answer generation"
    )
    answer_model_max_tokens: int = Field(
        default=1000,
        description="Max tokens for answer model"
    )

    @classmethod
    def from_yaml(cls, config_path: str = "configs/finance_agent.yaml") -> "FinanceAgentConfiguration":
        """Load configuration from YAML file.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            FinanceAgentConfiguration instance
        """
        config_file = Path(config_path)
        if not config_file.exists():
            return cls()

        config_data = yaml.safe_load(config_file.read_text(encoding="utf-8"))

        # Flatten nested config structure
        flat_config = {}
        if "agent" in config_data:
            flat_config.update(config_data["agent"])
        if "planner" in config_data:
            flat_config.update(config_data["planner"])
        if "selector" in config_data:
            flat_config.update(config_data["selector"])
        if "assessor" in config_data:
            assessor = config_data["assessor"] or {}
            if "max_doc_chars" in assessor:
                flat_config["assessor_max_doc_chars"] = assessor["max_doc_chars"]
        if "evidence" in config_data:
            flat_config.update(config_data["evidence"])
        if "judge" in config_data:
            flat_config.update(config_data["judge"])
        if "search" in config_data:
            flat_config.update(config_data["search"])
        if "model" in config_data:
            flat_config.update(config_data["model"])

        return cls(**{k: v for k, v in flat_config.items() if v is not None})

    @classmethod
    def from_env(cls) -> "FinanceAgentConfiguration":
        """Load configuration from environment variables.

        Returns:
            FinanceAgentConfiguration instance
        """
        config = cls()

        # Override from environment if set
        if os.environ.get("FINANCE_MAX_SEARCH_ROUNDS"):
            config.max_search_rounds = int(os.environ["FINANCE_MAX_SEARCH_ROUNDS"])

        if os.environ.get("FINANCE_PLANNER_MODEL"):
            config.planner_model = os.environ["FINANCE_PLANNER_MODEL"]

        return config


def load_search_tools_config(config_path: str = "configs/finance_search_tools.yaml") -> Dict[str, Any]:
    """Load search tools configuration from YAML.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Search tools config not found: {config_path}")

    return yaml.safe_load(config_file.read_text(encoding="utf-8"))


def load_rerank_config(config_path: str = "configs/finance_rerank.yaml") -> Dict[str, Any]:
    """Load rerank configuration from YAML.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Rerank config not found: {config_path}")

    return yaml.safe_load(config_file.read_text(encoding="utf-8"))


def get_default_config_paths() -> Dict[str, str]:
    """Get default configuration file paths.

    Returns:
        Dictionary of config type to path
    """
    return {
        "agent": "configs/finance_agent.yaml",
        "search_tools": "configs/finance_search_tools.yaml",
        "rerank": "configs/finance_rerank.yaml"
    }
