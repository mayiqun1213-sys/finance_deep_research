"""CLI package."""

from patical_agent.cli.search_cli import main as search_main
from patical_agent.cli.rerank_cli import main as rerank_main

__all__ = ["search_main", "rerank_main"]