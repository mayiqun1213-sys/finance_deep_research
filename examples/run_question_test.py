"""Test script for Finance Deep Research Agent.

This script runs the finance deep research graph with questions selected from
a JSONL file, filtering by:
- question_type == "单轮"
- question length <= 100 characters

Usage:
    cd /datayes_data/yiqun.ma/new/open_deep_research
    python examples/run_question_test.py [--num N] [--random] [--output OUTPUT_DIR]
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


def parse_timestamp(timestamp_str: str) -> datetime:
    """Parse ISO format timestamp string."""
    try:
        # Handle various ISO formats
        if timestamp_str.endswith('Z'):
            timestamp_str = timestamp_str[:-1] + '+00:00'
        return datetime.fromisoformat(timestamp_str)
    except:
        return None


def calculate_stage_timing(trajectory: list) -> dict:
    """Calculate execution time for each stage based on trajectory timestamps.

    Uses node internal timing (node_total_time) when available for accurate measurement.
    Falls back to timestamp difference when internal timing is not available.

    Args:
        trajectory: List of trajectory records with timestamps

    Returns:
        Dict with stage timing statistics
    """
    if not trajectory:
        return {}

    stage_times = defaultdict(list)
    stage_details = []

    for i, record in enumerate(trajectory):
        stage = record.get("stage", "unknown")
        round_id = record.get("round_id", 0)
        timestamp_str = record.get("timestamp", "")
        observation = record.get("observation", {})

        timestamp = parse_timestamp(timestamp_str)
        if timestamp is None:
            continue

        # Use node internal timing when available (more accurate)
        # For rerank: use node_total_time from observation
        node_total_time = observation.get("node_total_time")
        api_total_time = observation.get("api_total_time", 0)

        if node_total_time is not None:
            # Use precise internal timing
            duration_seconds = node_total_time
            timing_source = "internal"
        else:
            # Fallback: calculate duration from this stage to next
            if i < len(trajectory) - 1:
                next_timestamp_str = trajectory[i + 1].get("timestamp", "")
                next_timestamp = parse_timestamp(next_timestamp_str)
                if next_timestamp:
                    duration_seconds = (next_timestamp - timestamp).total_seconds()
                    timing_source = "trajectory_diff"
                else:
                    continue
            else:
                continue

        stage_times[stage].append(duration_seconds)

        stage_details.append({
            "stage": stage,
            "round_id": round_id,
            "start_time": timestamp_str,
            "duration_seconds": duration_seconds,
            "timing_source": timing_source,
            "api_total_time": api_total_time if api_total_time else None,
            "action": record.get("action", {}),
            "observation": observation
        })

    # Calculate statistics for each stage
    stage_stats = {}
    for stage, times in stage_times.items():
        if times:
            stage_stats[stage] = {
                "count": len(times),
                "total_time": sum(times),
                "avg_time": sum(times) / len(times),
                "min_time": min(times),
                "max_time": max(times),
            }

    # Calculate total time using wall clock time from trajectory timestamps
    if trajectory:
        first_ts = parse_timestamp(trajectory[0].get("timestamp", ""))
        last_ts = parse_timestamp(trajectory[-1].get("timestamp", ""))
        if first_ts and last_ts:
            total_time = (last_ts - first_ts).total_seconds()
        else:
            total_time = sum(s["total_time"] for s in stage_stats.values())
    else:
        total_time = 0

    return {
        "stage_stats": stage_stats,
        "stage_details": stage_details,
        "total_time": total_time if trajectory else 0,
        "total_stages": len(trajectory)
    }


def print_timing_report(timing_data: dict):
    """Print a formatted timing report.

    Args:
        timing_data: Timing statistics from calculate_stage_timing
    """
    print("\n" + "=" * 70)
    print("⏱️  Stage Timing Report - 各阶段执行时间")
    print("=" * 70)

    stage_stats = timing_data.get("stage_stats", {})
    total_time = timing_data.get("total_time", 0)

    if not stage_stats:
        print("\nNo timing data available.")
        return

    # Summary table
    print("\n📊 Stage Summary Table - 阶段汇总表")
    print("-" * 70)
    print(f"{'Stage':<25} | {'Count':>6} | {'Total(s)':>10} | {'Avg(s)':>10} | {'%':>8}")
    print("-" * 70)

    # Sort by total time (descending)
    sorted_stages = sorted(stage_stats.items(), key=lambda x: x[1]["total_time"], reverse=True)

    for stage, stats in sorted_stages:
        percentage = (stats["total_time"] / total_time * 100) if total_time > 0 else 0
        print(f"{stage:<25} | {stats['count']:>6} | {stats['total_time']:>10.2f} | {stats['avg_time']:>10.2f} | {percentage:>7.1f}%")

    print("-" * 70)
    print(f"{'TOTAL':<25} | {timing_data['total_stages']:>6} | {total_time:>10.2f} | {'--':>10} | {'100.0%':>8}")
    print()

    # Detailed timing per round
    stage_details = timing_data.get("stage_details", [])
    if stage_details:
        print("\n📋 Detailed Timing by Round - 每轮详细时间")
        print("-" * 70)

        # Group by round
        rounds = defaultdict(list)
        for detail in stage_details:
            rounds[detail["round_id"]].append(detail)

        for round_id in sorted(rounds.keys()):
            round_details = rounds[round_id]
            round_total = sum(d["duration_seconds"] for d in round_details)

            print(f"\n  Round {round_id} (Total: {round_total:.2f}s)")
            print("  " + "-" * 50)

            for detail in round_details:
                stage = detail["stage"]
                duration = detail["duration_seconds"]
                action_info = detail.get("action", {})
                obs_info = detail.get("observation", {})

                # Get key metrics from action/observation
                metrics = ""
                if stage == "planner":
                    sq_count = action_info.get("sub_questions_count", obs_info.get("sub_questions_count", ""))
                    if sq_count:
                        metrics = f"sub_questions: {sq_count}"
                elif stage == "search":
                    results_count = obs_info.get("raw_results_count", "")
                    if results_count:
                        metrics = f"docs: {results_count}"
                elif stage == "rerank":
                    results_count = obs_info.get("reranked_results_count", "")
                    if results_count:
                        metrics = f"docs: {results_count}"
                elif stage == "evidence_selector":
                    ev_count = obs_info.get("selected_evidence_count", "")
                    if ev_count:
                        metrics = f"evidence: {ev_count}"
                elif stage == "sufficiency_judge":
                    action_decision = action_info.get("decision", obs_info.get("action", ""))
                    if action_decision:
                        metrics = f"decision: {action_decision}"
                elif stage == "answer":
                    # No specific metrics for answer
                    pass

                print(f"    {stage:<20} {duration:>8.2f}s  {metrics}")

    # Performance insights
    print("\n" + "=" * 70)
    print("💡 Performance Insights - 性能分析")
    print("-" * 70)

    # Find slowest stages
    slowest = sorted_stages[:3] if sorted_stages else []
    if slowest:
        print("\n  Top 3 Time-Consuming Stages:")
        for stage, stats in slowest:
            percentage = (stats["total_time"] / total_time * 100) if total_time > 0 else 0
            print(f"    • {stage}: {stats['total_time']:.2f}s ({percentage:.1f}% of total)")

    # LLM vs non-LLM stages
    llm_stages = ["planner", "evidence_selector", "sufficiency_judge", "answer", "followup_query_planner"]
    llm_time = sum(stage_stats.get(s, {}).get("total_time", 0) for s in llm_stages)
    non_llm_time = total_time - llm_time

    print(f"\n  LLM Stages Time: {llm_time:.2f}s ({llm_time/total_time*100:.1f}%)")
    print(f"  Non-LLM Stages Time: {non_llm_time:.2f}s ({non_llm_time/total_time*100:.1f}%)")

    print()


def load_questions(input_file: str, num_questions: int = None, random_select: bool = False):
    """Load and filter questions from JSONL file.

    Args:
        input_file: Path to the JSONL file
        num_questions: Number of questions to select (None for all)
        random_select: If True, randomly select questions; otherwise, take first N

    Returns:
        List of filtered questions
    """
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


async def run_single_question(question_data: dict, graph, output_dir: Path = None):
    """Run a single question through the research graph.

    Args:
        question_data: Question data dict from JSONL
        graph: The finance deep research graph
        output_dir: Optional output directory for results

    Returns:
        Result dict with question, timing, and answer info
    """
    question = question_data.get('question', '')
    sample_id = question_data.get('sample_id', 'N/A')

    print(f"\n{'='*70}")
    print(f"Sample ID: {sample_id}")
    print(f"Question: {question}")
    print(f"Length: {len(question)} chars")
    print(f"{'='*70}\n")

    # Initial state
    initial_state = {
        "question": question,
    }

    # Configuration
    config = {
        "configurable": {}
    }

    # Track overall execution time
    start_time = datetime.now()
    print(f"Start Time: {start_time.isoformat()}")

    result_info = {
        "sample_id": sample_id,
        "question": question,
        "question_length": len(question),
        "success": False,
        "error": None,
        "start_time": start_time.isoformat(),
    }

    try:
        # Invoke the graph
        result = await graph.ainvoke(initial_state, config)

        end_time = datetime.now()
        wall_clock_time = (end_time - start_time).total_seconds()
        print(f"End Time: {end_time.isoformat()}")
        print(f"Wall Clock Time: {wall_clock_time:.2f}s")

        # Calculate and print timing report
        trajectory = result.get("trajectory", [])
        timing_data = calculate_stage_timing(trajectory)
        print_timing_report(timing_data)

        # Print results
        print("\n" + "=" * 70)
        print("--- Final Answer ---")
        print("=" * 70)
        if "final_answer" in result:
            final_answer = result["final_answer"]
            print(f"Question Type: {final_answer.get('question_type', 'N/A')}")
            print(f"Normalized Question: {final_answer.get('normalized_question', 'N/A')}")

            print("\nAnswer Outline:")
            for i, point in enumerate(final_answer.get("answer_outline", []), 1):
                print(f"  {i}. {point}")

            print("\nEvidence Pool (count: {}):".format(len(final_answer.get("evidence_pool", []))))
            for ev in final_answer.get("evidence_pool", [])[:5]:
                print(f"  - [{ev.get('source_tool')}] {ev.get('compressed_evidence', ev.get('supported_claim', 'N/A'))[:100]}...")

            print("\nLimitations:")
            for lim in final_answer.get("limitations", []):
                print(f"  - {lim}")

        # Print trajectory summary
        print("\n--- Trajectory Summary ---")
        print(f"Total stages: {len(trajectory)}")

        for record in trajectory:
            stage = record.get("stage", "unknown")
            round_id = record.get("round_id", 0)
            print(f"  Round {round_id} - Stage: {stage}")

        print(f"\nTotal search rounds: {result.get('round_id', 'N/A')}")

        result_info["success"] = True
        result_info["end_time"] = end_time.isoformat()
        result_info["wall_clock_time"] = wall_clock_time
        result_info["timing_data"] = timing_data
        result_info["trajectory_count"] = len(trajectory)
        result_info["total_rounds"] = result.get('round_id', 0)
        result_info["final_answer"] = result.get("final_answer", {})

    except Exception as e:
        print(f"\nError running graph: {e}")
        import traceback
        traceback.print_exc()
        result_info["error"] = str(e)

    print(f"\n{'='*70}\n")

    return result_info


async def run_questions_test(
    input_file: str,
    num_questions: int = None,
    random_select: bool = False,
    output_dir: str = None
):
    """Run multiple questions through the research graph.

    Args:
        input_file: Path to the JSONL file containing questions
        num_questions: Number of questions to test (None for all)
        random_select: If True, randomly select questions
        output_dir: Directory to save results
    """
    # Import the graph
    try:
        from finance_deep_research.finance_graph import finance_deep_researcher
    except ImportError as e:
        print(f"Import error: {e}")
        print("Please ensure the package is properly installed and configs exist.")
        return

    # Load questions
    questions = load_questions(input_file, num_questions, random_select)

    if not questions:
        print("No questions to process.")
        return

    # Setup output directory
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path = project_root / "examples" / "test_results"
        output_path.mkdir(parents=True, exist_ok=True)

    # Results file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = output_path / f"test_results_{timestamp}.json"

    # Run each question
    all_results = []
    for i, question_data in enumerate(questions, 1):
        print(f"\n{'#'*70}")
        print(f"# Progress: {i}/{len(questions)}")
        print(f"{'#'*70}")

        result = await run_single_question(question_data, finance_deep_researcher, output_path)
        all_results.append(result)

        # Save intermediate results after each question
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                "test_config": {
                    "input_file": input_file,
                    "num_questions": num_questions,
                    "random_select": random_select,
                    "total_questions_loaded": len(questions),
                    "completed": i,
                },
                "results": all_results
            }, f, ensure_ascii=False, indent=2)

    # Final summary
    print("\n" + "=" * 70)
    print("📊 Test Summary")
    print("=" * 70)

    successful = sum(1 for r in all_results if r.get("success"))
    failed = len(all_results) - successful

    print(f"Total questions: {len(all_results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if successful > 0:
        avg_time = sum(r.get("wall_clock_time", 0) for r in all_results if r.get("success")) / successful
        print(f"Average time (successful): {avg_time:.2f}s")

    print(f"\nResults saved to: {results_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Run finance deep research test with filtered questions')
    parser.add_argument('--input', '-i',
                        default='/datayes_data/yiqun.ma/scripts_data/fine_filter/question_seed_fine.keep.jsonl',
                        help='Input JSONL file path')
    parser.add_argument('--num', '-n', type=int, default=None,
                        help='Number of questions to test (default: all)')
    parser.add_argument('--random', '-r', action='store_true',
                        help='Randomly select questions instead of taking first N')
    parser.add_argument('--output', '-o', default=None,
                        help='Output directory for results')

    args = parser.parse_args()

    print("=" * 70)
    print("Finance Deep Research Test - 问题测试脚本")
    print("=" * 70)

    # Check API key
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")

    if not api_key:
        print("\nWarning: OPENAI_API_KEY not set.")
        print("Please set your API key in .env file.")
    else:
        print(f"\nAPI Key: {api_key[:8]}...")
        print(f"Base URL: {base_url}")

    print(f"\nInput file: {args.input}")
    print(f"Number of questions: {args.num if args.num else 'All'}")
    print(f"Random selection: {args.random}")
    print(f"Output directory: {args.output if args.output else 'examples/test_results'}")

    print("\nRunning test...")
    asyncio.run(run_questions_test(
        input_file=args.input,
        num_questions=args.num,
        random_select=args.random,
        output_dir=args.output
    ))


if __name__ == "__main__":
    main()