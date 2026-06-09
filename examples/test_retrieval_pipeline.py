"""Test script for Finance Deep Research retrieval pipeline.

This script focuses on examining the intermediate results of each stage:
1. Retrieval - documents retrieved for each sub-question
2. Rerank - reranked results with scores
3. Evidence Selection - final selected evidence

Usage:
    cd /datayes_data/yiqun.ma/new/open_deep_research
    python examples/test_retrieval_pipeline.py
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime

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


def print_separator(title: str = "", char: str = "=", width: int = 80):
    """Print a visual separator."""
    if title:
        padding = (width - len(title) - 2) // 2
        print(f"\n{char * padding} {title} {char * padding}")
    else:
        print(char * width)


def print_sub_question_header(sq_id: str, sq_text: str, index: int):
    """Print sub-question header."""
    print_separator(f"Sub-Question {index}: {sq_id}", "-")
    print(f"Question: {sq_text}")


def print_retrieval_results(docs: list, max_show: int = 10):
    """Print retrieval results for a sub-question."""
    print(f"\n  [Retrieval Results - 原始召回] Total: {len(docs)} documents")
    print("-" * 60)

    for i, doc in enumerate(docs[:max_show], 1):
        # Handle different doc formats
        if isinstance(doc, dict):
            content = doc.get("content", doc.get("page_content", ""))
            title = doc.get("title", "N/A")
            source_tool = doc.get("source_tool", "unknown")
            doc_id = doc.get("doc_id", "N/A")
        else:
            content = getattr(doc, "page_content", str(doc))
            title = getattr(doc, "title", "N/A")
            source_tool = getattr(doc, "source_tool", "unknown")
            doc_id = getattr(doc, "doc_id", "N/A")

        # Truncate content for display
        content_preview = content[:200].replace("\n", " ") if content else "N/A"

        print(f"\n  [{i}] Tool: {source_tool} | Doc ID: {doc_id}")
        print(f"      Title: {title[:80]}..." if len(str(title)) > 80 else f"      Title: {title}")
        print(f"      Content: {content_preview}...")

    if len(docs) > max_show:
        print(f"\n  ... and {len(docs) - max_show} more documents")


def print_rerank_results(reranked_docs: list, max_show: int = 10):
    """Print reranked results for a sub-question."""
    print(f"\n  [Rerank Results - 重排序后] Total: {len(reranked_docs)} documents")
    print("-" * 60)

    for i, doc in enumerate(reranked_docs[:max_show], 1):
        if isinstance(doc, dict):
            content = doc.get("content", doc.get("page_content", ""))
            score = doc.get("rerank_score", doc.get("score", "N/A"))
            title = doc.get("title", "N/A")
            source_tool = doc.get("source_tool", "unknown")
        else:
            content = getattr(doc, "page_content", str(doc))
            score = getattr(doc, "rerank_score", getattr(doc, "score", "N/A"))
            title = getattr(doc, "title", "N/A")
            source_tool = getattr(doc, "source_tool", "unknown")

        content_preview = content[:150].replace("\n", " ") if content else "N/A"

        # Format score
        score_str = f"{score:.4f}" if isinstance(score, (int, float)) else str(score)

        print(f"\n  [{i}] Rerank Score: {score_str}")
        print(f"      Tool: {source_tool}")
        print(f"      Title: {title[:80]}..." if len(str(title)) > 80 else f"      Title: {title}")
        print(f"      Content: {content_preview}...")

    if len(reranked_docs) > max_show:
        print(f"\n  ... and {len(reranked_docs) - max_show} more documents")


def print_selector_results(selection: dict, reranked_docs: list = None):
    """Print evidence selector results for a sub-question.

    Args:
        selection: Selection result dict containing useful_evidence, rejected_evidence, etc.
        reranked_docs: Optional list of reranked docs to show which docs were selected/rejected
    """
    print(f"\n  [Evidence Selector Results - 精选证据]")
    print("-" * 60)

    useful_evidence = selection.get("useful_evidence", [])
    rejected = selection.get("rejected_evidence", [])
    reasoning = selection.get("selection_reasoning", "N/A")

    print(f"\n  Selected Evidence: {len(useful_evidence)} items")
    print(f"  Rejected Evidence: {len(rejected)} items")

    if reranked_docs:
        print(f"  Input Documents (Reranked): {len(reranked_docs)} items")
        # Calculate selection rate
        if len(reranked_docs) > 0:
            selection_rate = len(useful_evidence) / len(reranked_docs) * 100
            print(f"  Selection Rate: {selection_rate:.1f}%")

    print(f"\n  Selection Reasoning: {reasoning[:500]}..." if len(str(reasoning)) > 500 else f"\n  Selection Reasoning: {reasoning}")

    if useful_evidence:
        print(f"\n  --- ✅ Selected Evidence Details ---")
        for i, ev in enumerate(useful_evidence, 1):
            ev_id = ev.get("evidence_id", "N/A")
            claim = ev.get("supported_claim", ev.get("claim", "N/A"))
            relevance = ev.get("relevance_reason", "N/A")
            doc_idx = ev.get("document_index", "N/A")

            # Try to find the original document
            original_doc = None
            if reranked_docs and isinstance(doc_idx, int) and 0 <= doc_idx < len(reranked_docs):
                original_doc = reranked_docs[doc_idx]

            print(f"\n    [{i}] Evidence ID: {ev_id}")
            print(f"        Document Index in Reranked: {doc_idx}")
            if original_doc:
                orig_title = original_doc.get("title", "N/A")
                print(f"        Original Doc Title: {orig_title[:60]}..." if len(str(orig_title)) > 60 else f"        Original Doc Title: {orig_title}")
            print(f"        Supported Claim: {str(claim)[:150]}..." if len(str(claim)) > 150 else f"        Supported Claim: {claim}")
            print(f"        Relevance: {str(relevance)[:100]}..." if len(str(relevance)) > 100 else f"        Relevance: {relevance}")

    if rejected:
        print(f"\n  --- ❌ Rejected Evidence ---")
        for i, ev in enumerate(rejected[:5], 1):  # Show top 5 rejected
            reason = ev.get("rejection_reason", "N/A")
            doc_idx = ev.get("document_index", "N/A")

            # Try to find the original document
            original_doc = None
            if reranked_docs and isinstance(doc_idx, int) and 0 <= doc_idx < len(reranked_docs):
                original_doc = reranked_docs[doc_idx]

            print(f"\n    [{i}] Document Index: {doc_idx}")
            if original_doc:
                orig_title = original_doc.get("title", "N/A")
                print(f"        Original Doc Title: {orig_title[:60]}..." if len(str(orig_title)) > 60 else f"        Original Doc Title: {orig_title}")
            print(f"        Rejection Reason: {str(reason)[:150]}..." if len(str(reason)) > 150 else f"        Rejection Reason: {reason}")


def analyze_round(result: dict, round_id: int):
    """Analyze a single round of the research process."""
    print_separator(f"Round {round_id} Analysis", "=")

    # Get sub-questions for this round
    sub_questions = result.get("sub_questions", [])
    print(f"\nTotal Sub-Questions: {len(sub_questions)}")

    # Get retrieval results for this round
    raw_by_round = result.get("raw_results_by_round", [])
    rerank_by_round = result.get("reranked_results_by_round", [])
    selector_by_round = result.get("selected_evidence_by_round", [])

    # Get data for this round
    raw_data = raw_by_round[round_id] if round_id < len(raw_by_round) else {}
    rerank_data = rerank_by_round[round_id] if round_id < len(rerank_by_round) else {}
    selector_data = selector_by_round[round_id] if round_id < len(selector_by_round) else {}

    # Print summary table first
    print("\n  [📊 Pipeline Summary Table - 流水线汇总表]")
    print("  " + "-" * 90)
    print(f"  {'Sub-Question ID':<20} | {'Retrieval':>10} | {'Rerank':>10} | {'Selected':>10} | {'Rate':>10}")
    print("  " + "-" * 90)

    total_raw = 0
    total_rerank = 0
    total_selected = 0

    for idx, sq in enumerate(sub_questions, 1):
        sq_id = sq.get("sub_question_id", f"sq_{idx}")
        raw_docs = raw_data.get(sq_id, [])
        reranked_docs = rerank_data.get(sq_id, [])
        selection = selector_data.get(sq_id, {})

        raw_count = len(raw_docs)
        rerank_count = len(reranked_docs)
        selected_count = len(selection.get("useful_evidence", []))

        rate = f"{selected_count / rerank_count * 100:.1f}%" if rerank_count > 0 else "N/A"

        print(f"  {sq_id:<20} | {raw_count:>10} | {rerank_count:>10} | {selected_count:>10} | {rate:>10}")

        total_raw += raw_count
        total_rerank += rerank_count
        total_selected += selected_count

    print("  " + "-" * 90)
    total_rate = f"{total_selected / total_rerank * 100:.1f}%" if total_rerank > 0 else "N/A"
    print(f"  {'TOTAL':<20} | {total_raw:>10} | {total_rerank:>10} | {total_selected:>10} | {total_rate:>10}")
    print()

    # Process each sub-question in detail
    for idx, sq in enumerate(sub_questions, 1):
        sq_id = sq.get("sub_question_id", f"sq_{idx}")
        sq_text = sq.get("sub_question", "N/A")

        print_sub_question_header(sq_id, sq_text, idx)

        # 1. Raw retrieval results
        raw_docs = raw_data.get(sq_id, [])
        if raw_docs:
            print_retrieval_results(raw_docs)
        else:
            print("\n  [Retrieval Results] No documents found")

        # 2. Rerank results
        reranked_docs = rerank_data.get(sq_id, [])
        if reranked_docs:
            print_rerank_results(reranked_docs)
        else:
            print("\n  [Rerank Results] No reranked documents")

        # 3. Selector results
        selection = selector_data.get(sq_id, {})
        if selection:
            print_selector_results(selection, reranked_docs)
        else:
            print("\n  [Evidence Selector Results] No selection made")


def run_pipeline_test():
    """Run the pipeline test with detailed intermediate output."""
    print_separator("Finance Deep Research - Pipeline Test", "=")

    # Import the graph
    try:
        from finance_deep_research.finance_graph import finance_deep_researcher
    except ImportError as e:
        print(f"Import error: {e}")
        print("Please ensure the package is properly installed and configs exist.")
        return

    # Test question
    test_question = "商洛电子2025年来自网络通信行业的销售收入增长了81.9%，具体原因是什么？"

    print(f"\nTest Question: {test_question}")
    print(f"Start Time: {datetime.now().isoformat()}")

    # Initial state
    initial_state = {
        "question": test_question,
    }

    # Configuration
    config = {
        "configurable": {}
    }

    async def run_and_analyze():
        """Run the graph and analyze results."""
        try:
            print("\nRunning research graph...")
            result = await finance_deep_researcher.ainvoke(initial_state, config)

            # Print summary
            print_separator("Pipeline Summary", "=")

            total_rounds = result.get("round_id", 0)
            print(f"\nTotal Rounds: {total_rounds}")

            # Analyze each round
            for round_id in range(total_rounds + 1):
                analyze_round(result, round_id)

            # Print final evidence pool
            print_separator("Final Evidence Pool", "=")
            evidence_pool = result.get("evidence_pool", [])
            print(f"\nTotal Evidence Collected: {len(evidence_pool)}")

            for i, ev in enumerate(evidence_pool[:10], 1):  # Show first 10
                ev_id = ev.get("evidence_id", "N/A")
                source_sq = ev.get("source_sub_question_id", "N/A")
                claim = ev.get("supported_claim", ev.get("compressed_evidence", "N/A"))
                tool = ev.get("source_tool", "N/A")

                print(f"\n[{i}] ID: {ev_id}")
                print(f"    From Sub-Question: {source_sq}")
                print(f"    Source Tool: {tool}")
                print(f"    Claim: {str(claim)[:150]}...")

            if len(evidence_pool) > 10:
                print(f"\n... and {len(evidence_pool) - 10} more evidence items")

            # Print trajectory
            print_separator("Trajectory Summary", "=")
            trajectory = result.get("trajectory", [])

            stage_counts = {}
            for record in trajectory:
                stage = record.get("stage", "unknown")
                stage_counts[stage] = stage_counts.get(stage, 0) + 1

            print("\nStage Execution Counts:")
            for stage, count in sorted(stage_counts.items()):
                print(f"  - {stage}: {count}")

            # Save detailed results to file
            output_file = project_root / "examples" / "pipeline_test_output.json"
            with open(output_file, "w", encoding="utf-8") as f:
                # Convert result to serializable format
                serializable_result = {}
                for key, value in result.items():
                    try:
                        json.dumps(value)  # Test if serializable
                        serializable_result[key] = value
                    except (TypeError, ValueError):
                        serializable_result[key] = str(value)

                json.dump(serializable_result, f, ensure_ascii=False, indent=2)

            print(f"\n\nDetailed results saved to: {output_file}")

        except Exception as e:
            print(f"\nError running graph: {e}")
            import traceback
            traceback.print_exc()

    asyncio.run(run_and_analyze())


def main():
    """Main entry point."""
    # Check API key
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")

    if not api_key:
        print("\nWarning: OPENAI_API_KEY not set.")
        print("Please set your API key in .env file.")
        return

    print(f"API Key: {api_key[:8]}...")
    print(f"Base URL: {base_url}")

    run_pipeline_test()


if __name__ == "__main__":
    main()