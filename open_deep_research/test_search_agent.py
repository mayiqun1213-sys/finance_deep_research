#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for the current search agent (refactor-v3).
Directly calls run_with_timing with sample questions.
"""

import asyncio
import json
import os
import sys
import time

# Add project root to path
PROJECT_ROOT = "/datayes_data/yiqun.ma/agent/open_deep_research"
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

# Load .env
from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# Change to project root for relative path resolution
os.chdir(PROJECT_ROOT)

from finance_deep_research.finance_graph import run_with_timing

TEST_QUESTIONS = [
    "最近三个月A股市场新能源汽车板块的表现如何？长城汽车和比亚迪的股价走势对比怎样？",
    # "请分析一下2025年央行降准对债券市场的影响",
    # "贵州茅台最新的财报数据如何？营收和利润增长情况怎样？",
]


async def test_single_question(question: str, idx: int = 1):
    """Test run_with_timing with a single question."""
    print(f"\n{'='*80}")
    print(f"Test #{idx}: {question}")
    print(f"{'='*80}")

    start = time.time()
    try:
        result = await run_with_timing(question)
        elapsed = time.time() - start

        status = result.get("status", "unknown")
        print(f"\nStatus: {status}")
        print(f"Elapsed: {elapsed:.1f}s")

        # Print timing report
        timing = result.get("timing_report", {})
        if timing:
            print(f"\n--- Timing Report ---")
            if isinstance(timing, dict):
                q_time = timing.get("question_total_time_s", "N/A")
                p_time = timing.get("pipeline_total_time_s", "N/A")
                s_time = timing.get("stages_in_pipeline_total_time_s", "N/A")
                print(f"  Question total: {q_time}s")
                print(f"  Pipeline total: {p_time}s")
                print(f"  Stages total:   {s_time}s")

        # Print final answer (truncated)
        final_answer = result.get("final_answer", {})
        if final_answer:
            answer_text = final_answer.get("answer", "") if isinstance(final_answer, dict) else str(final_answer)
            print(f"\n--- Final Answer ---")
            print(answer_text[:500])

        # Print standardized trajectory summary
        traj = result.get("standardized_trajectory", {})
        if traj:
            print(f"\n--- Trajectory Summary ---")
            print(f"  Total rounds: {traj.get('total_rounds', 'N/A')}")
            evidence_pool = traj.get("evidence_pool", [])
            print(f"  Evidence count: {len(evidence_pool) if evidence_pool else 0}")
            node_traces = traj.get("node_traces", [])
            print(f"  Node traces: {len(node_traces) if node_traces else 0}")

        return result

    except Exception as e:
        elapsed = time.time() - start
        print(f"\nFAILED after {elapsed:.1f}s: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "failed", "error": str(e)}


async def main():
    print("=" * 80)
    print("Finance Deep Research Agent Test (refactor-v3)")
    print("=" * 80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"OpenAI Base URL: {os.environ.get('OPENAI_BASE_URL', 'N/A')}")
    print(f"Test questions: {len(TEST_QUESTIONS)}")

    results = []
    for i, q in enumerate(TEST_QUESTIONS, 1):
        result = await test_single_question(q, i)
        results.append({"question": q, "result": result})

    print(f"\n{'='*80}")
    print("Test Summary")
    print(f"{'='*80}")
    success = sum(1 for r in results if r["result"].get("status") == "success")
    failed = sum(1 for r in results if r["result"].get("status") == "failed")
    print(f"  Total: {len(results)}, Success: {success}, Failed: {failed}")

    # Save results
    output_file = os.path.join(PROJECT_ROOT, "outputs", "test_results.json")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    asyncio.run(main())