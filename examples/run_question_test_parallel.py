"""Parallel test script for Finance Deep Research Agent.

This script runs multiple questions concurrently using asyncio,
significantly speeding up batch testing.

Usage:
    cd /datayes_data/yiqun.ma/new/open_deep_research
    python examples/run_question_test_parallel.py [--num N] [--parallel P] [--fast]
"""

import asyncio
import json
import os
import sys
import random
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any

# Set project root
project_root = Path(__file__).parent.parent

# Add src to Python path
sys.path.insert(0, str(project_root / "src"))

# Load environment from .env file manually
env_file = project_root / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            if "=" in line:
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip()


def load_questions(input_file: str, num_questions: int = None, random_select: bool = False):
    """Load and filter questions from JSONL file."""
    questions = []

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            # Filter: question_type is '单轮' and question length <= 100
            if data.get('question_type') == '单轮' and len(data.get('question', '')) <= 100:
                questions.append(data)

    print(f"Total questions matching criteria: {len(questions)}")

    if num_questions is not None and num_questions < len(questions):
        if random_select:
            questions = random.sample(questions, num_questions)
            print(f"Randomly selected {num_questions} questions")
        else:
            questions = questions[:num_questions]
            print(f"Selected first {num_questions} questions")

    return questions


async def run_single_question(
    question_data: dict,
    graph,
    semaphore: asyncio.Semaphore,
    idx: int,
    total: int
) -> Dict[str, Any]:
    """Run a single question through the research graph with semaphore control.

    Args:
        question_data: Question data dict from JSONL
        graph: The finance deep research graph
        semaphore: Semaphore to control concurrency
        idx: Question index
        total: Total number of questions

    Returns:
        Result dict with question, timing, and answer info
    """
    async with semaphore:
        question = question_data.get('question', '')
        sample_id = question_data.get('sample_id', 'N/A')

        print(f"[{idx}/{total}] Starting: {sample_id} - {question[:50]}...")

        start_time = datetime.now()
        result_info = {
            "sample_id": sample_id,
            "question": question,
            "question_length": len(question),
            "success": False,
            "error": None,
            "start_time": start_time.isoformat(),
        }

        try:
            # Initial state
            initial_state = {"question": question}
            config = {"configurable": {}}

            # Invoke the graph
            result = await graph.ainvoke(initial_state, config)

            end_time = datetime.now()
            wall_clock_time = (end_time - start_time).total_seconds()

            result_info["success"] = True
            result_info["end_time"] = end_time.isoformat()
            result_info["wall_clock_time"] = wall_clock_time
            result_info["trajectory_count"] = len(result.get("trajectory", []))
            result_info["total_rounds"] = result.get('round_id', 0)
            result_info["final_answer"] = result.get("final_answer", {})

            print(f"[{idx}/{total}] ✓ Done in {wall_clock_time:.1f}s - {sample_id}")

        except Exception as e:
            result_info["error"] = str(e)
            print(f"[{idx}/{total}] ✗ Failed: {sample_id} - {str(e)[:50]}")

        return result_info


async def run_questions_parallel(
    questions: List[Dict[str, Any]],
    graph,
    max_parallel: int = 5
) -> List[Dict[str, Any]]:
    """Run multiple questions concurrently.

    Args:
        questions: List of question data dicts
        graph: The finance deep research graph
        max_parallel: Maximum concurrent tasks

    Returns:
        List of results
    """
    semaphore = asyncio.Semaphore(max_parallel)
    total = len(questions)

    tasks = [
        run_single_question(q, graph, semaphore, i+1, total)
        for i, q in enumerate(questions)
    ]

    results = await asyncio.gather(*tasks)
    return results


def build_fast_graph():
    """Build graph with fast configuration."""
    from finance_deep_research.finance_graph import build_finance_deep_researcher

    # Use fast config
    return build_finance_deep_researcher(
        search_tools_config_path="configs/finance_search_tools.yaml",
        rerank_config_path="configs/finance_rerank.yaml",
        agent_config_path="configs/finance_agent_fast.yaml"
    )


async def run_test(
    input_file: str,
    num_questions: int = None,
    random_select: bool = False,
    max_parallel: int = 5,
    use_fast_config: bool = False,
    output_dir: str = None
):
    """Run parallel test."""
    # Import the graph
    try:
        if use_fast_config:
            print("Using FAST configuration for speed optimization...")
            graph = build_fast_graph()
        else:
            from finance_deep_research.finance_graph import finance_deep_researcher
            graph = finance_deep_researcher
    except ImportError as e:
        print(f"Import error: {e}")
        return

    # Load questions
    questions = load_questions(input_file, num_questions, random_select)
    if not questions:
        print("No questions to process.")
        return

    # Setup output directory
    if output_dir:
        output_path = Path(output_dir)
    else:
        output_path = project_root / "examples" / "test_results"
    output_path.mkdir(parents=True, exist_ok=True)

    # Results file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_suffix = "_fast" if use_fast_config else ""
    results_file = output_path / f"parallel_results_{timestamp}{config_suffix}.json"

    print(f"\n{'='*70}")
    print(f"Starting parallel test with {len(questions)} questions")
    print(f"Max parallel tasks: {max_parallel}")
    print(f"{'='*70}\n")

    start_time = datetime.now()

    # Run all questions in parallel
    results = await run_questions_parallel(questions, graph, max_parallel)

    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()

    # Calculate statistics
    successful = [r for r in results if r.get("success")]
    failed = [r for r in results if not r.get("success")]

    avg_time = sum(r.get("wall_clock_time", 0) for r in successful) / len(successful) if successful else 0

    # Save results
    output_data = {
        "test_config": {
            "input_file": input_file,
            "num_questions": num_questions,
            "random_select": random_select,
            "max_parallel": max_parallel,
            "use_fast_config": use_fast_config,
            "total_questions_loaded": len(questions),
        },
        "summary": {
            "total_time": total_time,
            "successful_count": len(successful),
            "failed_count": len(failed),
            "average_time_per_question": avg_time,
            "questions_per_minute": len(successful) / (total_time / 60) if total_time > 0 else 0,
        },
        "results": results
    }

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    # Print summary
    print(f"\n{'='*70}")
    print("📊 Test Summary")
    print(f"{'='*70}")
    print(f"Total wall-clock time: {total_time:.1f}s")
    print(f"Successful: {len(successful)} / {len(results)}")
    print(f"Failed: {len(failed)}")
    print(f"Average time per question: {avg_time:.1f}s")
    print(f"Questions per minute: {len(successful) / (total_time / 60):.1f}")
    print(f"\nResults saved to: {results_file}")
    print(f"{'='*70}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Run parallel finance deep research test')
    parser.add_argument('--input', '-i',
                        default='/datayes_data/yiqun.ma/scripts_data/fine_filter/question_seed_fine.keep.jsonl',
                        help='Input JSONL file path')
    parser.add_argument('--num', '-n', type=int, default=10,
                        help='Number of questions to test (default: 10)')
    parser.add_argument('--random', '-r', action='store_true',
                        help='Randomly select questions')
    parser.add_argument('--parallel', '-p', type=int, default=5,
                        help='Max concurrent tasks (default: 5)')
    parser.add_argument('--fast', '-f', action='store_true',
                        help='Use fast configuration (fewer rounds, fewer docs)')
    parser.add_argument('--output', '-o', default=None,
                        help='Output directory for results')

    args = parser.parse_args()

    print("=" * 70)
    print("Finance Deep Research Parallel Test")
    print("=" * 70)

    # Check API key
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")

    if not api_key:
        print("\nWarning: OPENAI_API_KEY not set.")
    else:
        print(f"\nAPI Key: {api_key[:8]}...")
        print(f"Base URL: {base_url}")

    print(f"\nInput file: {args.input}")
    print(f"Number of questions: {args.num}")
    print(f"Random selection: {args.random}")
    print(f"Max parallel tasks: {args.parallel}")
    print(f"Fast config: {args.fast}")
    print(f"Output directory: {args.output if args.output else 'examples/test_results'}")

    asyncio.run(run_test(
        input_file=args.input,
        num_questions=args.num,
        random_select=args.random,
        max_parallel=args.parallel,
        use_fast_config=args.fast,
        output_dir=args.output
    ))


if __name__ == "__main__":
    main()