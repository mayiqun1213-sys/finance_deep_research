"""Rerank CLI — standalone rerank tool using BGE Rerank API.

Usage:
    # Rerank search results from a file
    patical-rerank --query "钨矿配额政策" --input results.json

    # Rerank from stdin
    cat results.json | patical-rerank --query "钨矿配额政策"

    # Specify custom config and top-k
    patical-rerank --query "..." --input results.json --top-k 10 --config configs/rerank.yaml

    # Output to file
    patical-rerank --query "..." --input results.json --output reranked.json

Input format (JSON):
    # Option A: Flat list of documents
    [
        {"title": "...", "content": "...", "doc_id": "...", ...},
        ...
    ]

    # Option B: Search output format (keyed by sub_question_id)
    {
        "q1": [{"title": "...", "content": "...", ...}, ...],
        "q2": [...]
    }

Output format (JSON):
    # Same structure as input, with "rerank_score" added to each document.
    # Documents are sorted by rerank_score descending within each group.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, List

from patical_agent.rerank import load_rerank_config, BgeRerankClient

logger = logging.getLogger(__name__)


def _resolve_config_path(config_arg: str) -> str:
    """Resolve config path: try as-is, then relative to package dir."""
    if os.path.exists(config_arg):
        return config_arg

    pkg_dir = Path(__file__).resolve().parent.parent.parent.parent
    candidate = pkg_dir / "configs" / os.path.basename(config_arg)
    if candidate.exists():
        return str(candidate)

    return config_arg


def _load_documents(input_arg: str) -> Dict[str, Any]:
    """Load documents from file or stdin.

    Returns a dict that can be either:
    - {"flat": [docs...]} for a flat list input
    - {"q1": [docs...], "q2": [...]} for grouped input
    """
    if input_arg and input_arg != "-":
        input_path = Path(input_arg)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_arg}")
        raw = input_path.read_text(encoding="utf-8")
    else:
        raw = sys.stdin.read()

    if not raw.strip():
        raise ValueError("Empty input")

    data = json.loads(raw)

    # Normalize: if it's a flat list, wrap it
    if isinstance(data, list):
        return {"flat": data}

    if isinstance(data, dict):
        return data

    raise ValueError(f"Unexpected input format: {type(data)}. Expected list or dict.")


def _rerank_group(
    reranker: BgeRerankClient,
    query: str,
    group_key: str,
    documents: List[Dict[str, Any]],
    top_k: int
) -> List[Dict[str, Any]]:
    """Rerank a single group of documents."""
    if not documents:
        return []

    logger.info(
        "Reranking group '%s': %d documents, top_k=%d",
        group_key, len(documents), top_k
    )

    ranked = reranker.rerank_dicts(
        query=query,
        documents=documents,
        top_k=top_k
    )

    logger.info(
        "Group '%s': %d documents after rerank (from %d)",
        group_key, len(ranked), len(documents)
    )

    return ranked


def main(args: List[str] = None):
    """Entry point for the rerank CLI."""
    parser = argparse.ArgumentParser(
        description="Rerank documents using BGE Rerank API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  patical-rerank --query "钨矿配额政策" --input results.json
  cat results.json | patical-rerank --query "钨矿配额政策"
  patical-rerank --query "..." --input results.json --top-k 10 --output reranked.json
  patical-rerank --query "..." --input - --pretty
        """.strip()
    )

    parser.add_argument(
        "--query", "-q", type=str, required=True,
        help="Query string for reranking"
    )
    parser.add_argument(
        "--input", "-i", type=str, default="-",
        help="Input file path (JSON), or '-' for stdin (default: stdin)"
    )
    parser.add_argument(
        "--config", "-c", type=str, default="configs/rerank.yaml",
        help="Path to rerank YAML config (default: configs/rerank.yaml)"
    )
    parser.add_argument(
        "--top-k", "-k", type=int, default=None,
        help="Number of top results to return (default: from config, typically 10)"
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
        # Load rerank config and create client
        logger.info("Loading rerank config from: %s", config_path)
        rerank_config = load_rerank_config(config_path)
        reranker = BgeRerankClient(config=rerank_config)

        # Load documents
        doc_groups = _load_documents(parsed_args.input)
        logger.info("Loaded %d document group(s)", len(doc_groups))

        # Determine top_k
        top_k = parsed_args.top_k or reranker.top_k

        # Rerank each group
        output = {}
        for group_key, documents in doc_groups.items():
            output[group_key] = _rerank_group(
                reranker=reranker,
                query=parsed_args.query,
                group_key=group_key,
                documents=documents,
                top_k=top_k
            )

        # If input was a flat list, output as flat list
        if len(output) == 1 and "flat" in output:
            json_output_data = output["flat"]
        else:
            json_output_data = output

        # Write output
        indent = 2 if parsed_args.pretty else None
        json_output = json.dumps(json_output_data, ensure_ascii=False, indent=indent)

        if parsed_args.output:
            Path(parsed_args.output).write_text(json_output, encoding="utf-8")
            logger.info("Results written to: %s", parsed_args.output)
        else:
            sys.stdout.write(json_output)
            sys.stdout.write("\n")

        total_docs = sum(len(docs) for docs in output.values())
        logger.info("Rerank complete: %d total documents", total_docs)

    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON input: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.error("Rerank failed: %s", e)
        if parsed_args.verbose:
            raise
        sys.exit(1)


if __name__ == "__main__":
    main()