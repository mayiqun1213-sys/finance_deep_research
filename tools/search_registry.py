"""Search tool registry for Finance Deep Research Agent."""

from pathlib import Path
from typing import Dict, Any

import yaml

from finance_deep_research.tools.http_search_tool import HttpSearchTool


def load_search_tools(config_path: str) -> Dict[str, HttpSearchTool]:
    """Load search tools from YAML configuration.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        Dictionary mapping tool names to HttpSearchTool instances
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Search tools config not found: {config_path}")

    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    registry = {}

    for tool_name, tool_cfg in config.get("tools", {}).items():
        if not tool_cfg.get("enabled", True):
            continue

        registry[tool_name] = HttpSearchTool(
            name=tool_name,
            config=tool_cfg
        )

    return registry


def get_default_search_tools_config_path() -> str:
    """Get the default path to search tools configuration.

    Returns:
        Default configuration file path
    """
    return "configs/finance_search_tools.yaml"