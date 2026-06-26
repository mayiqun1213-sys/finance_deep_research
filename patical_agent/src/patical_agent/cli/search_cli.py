"""Search CLI — standalone search tool for finance data sources.

Usage:
    # Simple mode: search with a single query across specified tools
    patical-search --query "钨矿配额" --tools report_keyword,news_keyword

    # Advanced mode: full query plan from file
    patical-search --plan query_plan.json

    # Advanced mode: query plan from stdin
    cat query_plan.json | patical-search --plan -

    # Specify custom config path
    patical-search --config configs/search_tools.yaml --query "..."

    # Output to file
    patical-search --query "..." --tools ... --output results.json

Query plan format (JSON):
    {
        "sub_questions": [
            {
                "sub_question_id": "q1",
                "tool_queries": {
                    "report_keyword": "钨矿配额政策",
                    "news_keyword": "钨矿 国家配额 2025"
                }
            }
        ]
    }
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, List

from patical_agent.search import load_search_tools, SearchEnv
from patical_agent.schemas import SearchResult

logger = logging.getLogger(__name__)


def _resolve_config_path(config_arg: str) -> str:
    """Resolve config path: try as-is, then relative to package dir."""
    if os.path.exists(config_arg):
        return config_arg

    # Try relative to the package's configs directory
    pkg_dir = Path(__file__).resolve().parent.parent.parent.parent
    candidate = pkg_dir / "configs" / os.path.basename(config_arg)
    if candidate.exists():
        return str(candidate)

    return config_arg


def _build_simple_query_plan(
    query: str,
    tool_names: List[str],
    sub_question_id: str = "q1"
) -> Dict[str, Any]:
    """Build a simple query plan from a single query and tool names.

    Each tool gets the same query string.
    """
    return {
        "sub_questions": [
            {
                "sub_question_id": sub_question_id,
                "tool_queries": {
                    name: query for name in tool_names
                }
            }
        ]
    }


def _serialize_results(results: Dict[str, List[SearchResult]]) -> Dict[str, Any]:
    """Convert SearchResult objects to a JSON-serializable dict."""
    output = {}
    for sub_q_id, search_results in results.items():
        output[sub_q_id] = [r.to_dict() for r in search_results]
    return output


def _load_query_plan(plan_arg: str) -> Dict[str, Any]:
    """Load query plan from file or stdin."""
    if plan_arg == "-":
        raw = sys.stdin.read()
        return json.loads(raw)

    plan_path = Path(plan_arg)
    if not plan_path.exists():
        raise FileNotFoundError(f"Query plan file not found: {plan_arg}")
    return json.loads(plan_path.read_text(encoding="utf-8"))


def main(args: List[str] = None):
    """Entry point for the search CLI."""
    parser = argparse.ArgumentParser(
        description="Search finance data sources via HTTP search tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  patical-search --query "钨矿配额政策" --tools report_keyword,news_keyword
  patical-search --query "新能源趋势" --tools report_semantic,news_semantic --top-k 10
  patical-search --plan query_plan.json
  cat query_plan.json | patical-search --plan -
  patical-search --query "..." --tools report_keyword --output results.json --pretty
        """.strip()
    )

    # Input mode (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--query", "-q", type=str,
        help="Single query string (simple mode)"
    )
    input_group.add_argument(
        "--plan", "-p", type=str,
        help="Path to query plan JSON file, or '-' for stdin"
    )

    # Simple mode options
    parser.add_argument(
        "--tools", "-t", type=str,
        help="Comma-separated tool names (simple mode, e.g. 'report_keyword,news_keyword')"
    )
    parser.add_argument(
        "--sub-id", type=str, default="q1",
        help="Sub-question ID for simple mode (default: q1)"
    )

    # Common options
    parser.add_argument(
        "--config", "-c", type=str, default="configs/search_tools.yaml",
        help="Path to search tools YAML config (default: configs/search_tools.yaml)"
    )
    parser.add_argument(
        "--top-k", "-k", type=int, default=5,
        help="Max results per tool per query (default: 5)"
    )
    parser.add_argument(
        "--output", "-o", type=str,
        help="Output file path (default: stdout)"
    )
    parser.add_argument(
        "--pretty", action="store_true",
        help="Pretty-print JSON output"
    )
    parser.add_argument(
        "--max-workers", type=int, default=20,
        help="Max concurrent search workers (default: 20)"
    )
    parser.add_argument(
        "--serial", action="store_true",
        help="Run searches serially (no concurrency)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose logging output"
    )

    parsed_args = parser.parse_args(args)

    # Setup logging
    log_level = logging.DEBUG if parsed_args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )

    # Resolve config path
    config_path = _resolve_config_path(parsed_args.config)

    try:
        # Load tools
        logger.info("Loading search tools from: %s", config_path)
        tool_registry = load_search_tools(config_path)
        logger.info("Loaded %d tools: %s", len(tool_registry), list(tool_registry.keys()))

        # Build or load query plan
        if parsed_args.query:
            if not parsed_args.tools:
                parser.error("--tools is required when using --query (simple mode)")
            tool_names = [t.strip() for t in parsed_args.tools.split(",")]
            query_plan = _build_simple_query_plan(
                query=parsed_args.query,
                tool_names=tool_names,
                sub_question_id=parsed_args.sub_id
            )
            logger.info(
                "Simple mode: query='%s', tools=%s",
                parsed_args.query, tool_names
            )
        else:
            query_plan = _load_query_plan(parsed_args.plan)
            logger.info("Loaded query plan with %d sub-questions",
                        len(query_plan.get("sub_questions", [])))

        # Create search environment and run
        search_env = SearchEnv(
            tool_registry=tool_registry,
            concurrent=not parsed_args.serial,
            max_workers=parsed_args.max_workers
        )

        results = search_env.run(
            query_plan=query_plan,
            top_k_per_tool=parsed_args.top_k
        )

        # Serialize output
        output = _serialize_results(results)

        total_docs = sum(len(docs) for docs in results.values())
        logger.info("Search complete: %d total documents across %d sub-questions",
                    total_docs, len(results))

        # Write output
        indent = 2 if parsed_args.pretty else None
        json_output = json.dumps(output, ensure_ascii=False, indent=indent)

        if parsed_args.output:
            Path(parsed_args.output).write_text(json_output, encoding="utf-8")
            logger.info("Results written to: %s", parsed_args.output)
        else:
            sys.stdout.write(json_output)
            sys.stdout.write("\n")

    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON input: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.error("Search failed: %s", e)
        if parsed_args.verbose:
            raise
        sys.exit(1)


if __name__ == "__main__":
    main()