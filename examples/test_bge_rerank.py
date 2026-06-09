"""Test script for BGE Rerank API performance.

This script tests the BGE rerank API independently to diagnose
whether the slow rerank performance in the agent is caused by:
1. The BGE API itself being slow
2. Agent internal implementation issues (serial calls, etc.)

Usage:
    cd /datayes_data/yiqun.ma/new/open_deep_research
    python examples/test_bge_rerank.py
"""

import asyncio
import json
import time
import sys
from pathlib import Path
from datetime import datetime

# Set project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

# Sample documents for testing
SAMPLE_DOCUMENTS = [
    {
        "doc_id": "doc_1",
        "title": "商络电子2025年网络通信业务收入大幅增长",
        "content": "商络电子发布2025年财报，网络通信业务收入同比增长81.9%，主要受益于下游数据中心、5G基站建设需求爆发，以及立功科技并表带来的协同效应。",
        "source_tool": "report_semantic"
    },
    {
        "doc_id": "doc_2",
        "title": "顺络电子业绩创新高，新兴战略市场强劲增长",
        "content": "顺络电子2025年上半年实现营收32.24亿元，同比+19.80%，在AI+应用、汽车电子、数据中心等新兴战略市场实现了持续强劲的高速增长。",
        "source_tool": "news_semantic"
    },
    {
        "doc_id": "doc_3",
        "title": "通信行业需求结构变化分析",
        "content": "2025年通信行业需求从传统连接向高价值升级转变。5G基站总数突破规模覆盖，数据中心交换机需求持续增长，物联网连接数达到150亿台。",
        "source_tool": "report_semantic"
    },
    {
        "doc_id": "doc_4",
        "title": "商络电子调研纪要",
        "content": "调研时间：2026-05-06。公司资产负债率在已披露的同业公司中处于偏高水平，负债率上升主要由业务高速增长驱动。2025年度，公司将立功科技纳入资产负债表合并范围，但利润表暂未合并。",
        "source_tool": "report_semantic"
    },
    {
        "doc_id": "doc_5",
        "title": "电子分销行业业绩综述",
        "content": "商络电子前三季度营业收入为61.9亿元，同比增长32.8%；归母净利润为1.41亿元，同比增长164.3%。电子分销公司业绩呈现较快增长，表明电子产业全面复苏。",
        "source_tool": "news_semantic"
    },
    {
        "doc_id": "doc_6",
        "title": "数据中心交换机市场份额分析",
        "content": "根据IDC数据，2025年数据中心交换机市场规模持续扩大，主要厂商份额分布。800G交换机需求增长，CPO技术成为新趋势。",
        "source_tool": "report_semantic"
    },
    {
        "doc_id": "doc_7",
        "title": "5G基站建设进展",
        "content": "截至2025年6月底，中国5G基站总数突破特定规模，覆盖全国98%以上的人口密集区域，5G用户规模达8.92亿。",
        "source_tool": "news_semantic"
    },
    {
        "doc_id": "doc_8",
        "title": "立功科技业务介绍",
        "content": "立功科技专注于网络通信领域，主要产品包括交换机、路由器等网络设备。2025年被商络电子纳入合并报表范围。",
        "source_tool": "report_semantic"
    },
    {
        "doc_id": "doc_9",
        "title": "光模块出货量数据",
        "content": "2025年光模块出货量持续增长，数据中心需求驱动高速光模块市场。主要厂商产能扩充以满足需求。",
        "source_tool": "indicator_keyword"
    },
    {
        "doc_id": "doc_10",
        "title": "AI算力需求分析",
        "content": "AI应用规模起量之年，互联网公司继续增强AI资本开支投入。数据中心、算力基础设施需求爆发式增长。",
        "source_tool": "report_semantic"
    },
]

# Test queries
TEST_QUERIES = [
    "商络电子2025年网络通信业务收入增长81.9%的原因是什么？",
    "商络电子网络通信业务的主要客户有哪些？",
    "2025年通信行业下游需求情况如何？",
]


def print_separator(title: str = "", char: str = "=", width: int = 80):
    """Print a visual separator."""
    if title:
        padding = (width - len(title) - 2) // 2
        print(f"\n{char * padding} {title} {char * padding}")
    else:
        print(char * width)


def test_single_rerank_call(reranker, query: str, documents: list, top_k: int = 10):
    """Test a single rerank API call and measure time.

    Args:
        reranker: BGE rerank client instance
        query: Query string for reranking
        documents: List of documents to rerank
        top_k: Number of top results to return

    Returns:
        Dict with test results including timing and results
    """
    start_time = time.time()

    try:
        results = reranker.rerank_dicts(
            query=query,
            documents=documents,
            top_k=top_k
        )
        elapsed_time = time.time() - start_time

        return {
            "success": True,
            "elapsed_time": elapsed_time,
            "input_doc_count": len(documents),
            "output_doc_count": len(results),
            "results": results,
            "error": None
        }
    except Exception as e:
        elapsed_time = time.time() - start_time
        return {
            "success": False,
            "elapsed_time": elapsed_time,
            "input_doc_count": len(documents),
            "output_doc_count": 0,
            "results": [],
            "error": str(e)
        }


def test_multiple_rerank_calls_serial(reranker, queries: list, documents: list, top_k: int = 10):
    """Test multiple rerank API calls in serial (like the agent does).

    Args:
        reranker: BGE rerank client instance
        queries: List of query strings
        documents: List of documents to rerank
        top_k: Number of top results to return

    Returns:
        List of test results for each call
    """
    results = []
    total_start_time = time.time()

    for i, query in enumerate(queries, 1):
        print(f"\n  Running serial call {i}/{len(queries)}...")
        result = test_single_rerank_call(reranker, query, documents, top_k)
        result["call_index"] = i
        result["query"] = query
        results.append(result)

    total_elapsed_time = time.time() - total_start_time

    return {
        "results": results,
        "total_elapsed_time": total_elapsed_time,
        "avg_elapsed_time": total_elapsed_time / len(queries),
        "call_mode": "serial"
    }


async def test_multiple_rerank_calls_concurrent(reranker, queries: list, documents: list, top_k: int = 10, max_concurrent: int = 5):
    """Test multiple rerank API calls concurrently (potential optimization).

    Note: BGE rerank client is synchronous, so we use asyncio with thread pool.

    Args:
        reranker: BGE rerank client instance
        queries: List of query strings
        documents: List of documents to rerank
        top_k: Number of top results to return
        max_concurrent: Maximum concurrent calls

    Returns:
        Dict with test results
    """
    import concurrent.futures

    results = []
    total_start_time = time.time()

    # Create a thread pool for concurrent execution
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        futures = []
        for i, query in enumerate(queries, 1):
            future = executor.submit(
                test_single_rerank_call,
                reranker,
                query,
                documents,
                top_k
            )
            futures.append((i, query, future))

        # Collect results
        for i, query, future in futures:
            result = future.result()
            result["call_index"] = i
            result["query"] = query
            results.append(result)
            print(f"  Completed concurrent call {i}/{len(queries)}: {result['elapsed_time']:.2f}s")

    total_elapsed_time = time.time() - total_start_time

    return {
        "results": results,
        "total_elapsed_time": total_elapsed_time,
        "avg_elapsed_time": sum(r["elapsed_time"] for r in results) / len(results),
        "max_elapsed_time": max(r["elapsed_time"] for r in results),
        "call_mode": "concurrent",
        "max_concurrent": max_concurrent
    }


def test_different_doc_counts(reranker, query: str, base_documents: list):
    """Test rerank performance with different document counts.

    Args:
        reranker: BGE rerank client instance
        query: Query string for reranking
        base_documents: List of base documents to test with

    Returns:
        List of test results for different doc counts
    """
    test_counts = [1, 3, 5, 10, 20, len(base_documents)]

    # If we have fewer documents than test counts, adjust
    max_available = len(base_documents)
    test_counts = [c for c in test_counts if c <= max_available]

    # If we need more documents, create duplicates
    if len(base_documents) < 20:
        # Duplicate documents to create larger test sets
        extended_docs = base_documents.copy()
        while len(extended_docs) < 20:
            extended_docs.extend(base_documents.copy())
        base_documents = extended_docs[:20]
        test_counts = [c for c in [1, 3, 5, 10, 20] if c <= len(base_documents)]

    results = []

    for count in test_counts:
        docs = base_documents[:count]
        result = test_single_rerank_call(reranker, query, docs, top_k=count)
        result["doc_count"] = count
        results.append(result)
        print(f"    {count} docs: {result['elapsed_time']:.2f}s")

    return results


def print_test_report(report: dict):
    """Print a formatted test report.

    Args:
        report: Test report dictionary
    """
    print_separator("BGE Rerank API Test Report", "=")

    print(f"\nTest Time: {report['test_time']}")
    print(f"API URL: {report['api_url']}")
    print(f"Timeout: {report['timeout']}s")

    # Single call test
    print_separator("Single Call Test", "-")
    single_result = report.get("single_call_test", {})
    if single_result:
        print(f"\n  Query: {single_result.get('query', 'N/A')[:80]}...")
        print(f"  Input Docs: {single_result.get('input_doc_count', 0)}")
        print(f"  Output Docs: {single_result.get('output_doc_count', 0)}")
        print(f"  Elapsed Time: {single_result.get('elapsed_time', 0):.2f}s")
        print(f"  Success: {single_result.get('success', False)}")
        if single_result.get('error'):
            print(f"  Error: {single_result['error']}")

        # Show top 3 results
        if single_result.get('results'):
            print("\n  Top 3 Results:")
            for i, doc in enumerate(single_result['results'][:3], 1):
                score = doc.get('rerank_score', 'N/A')
                title = doc.get('title', 'N/A')[:60]
                print(f"    [{i}] Score: {score:.4f} - {title}...")

    # Document count test
    print_separator("Document Count Scaling Test", "-")
    doc_count_results = report.get("doc_count_test", [])
    if doc_count_results:
        print(f"\n  {'Doc Count':>10} | {'Time(s)':>10} | {'Per Doc(s)':>10}")
        print("  " + "-" * 35)
        for result in doc_count_results:
            count = result.get('doc_count', 0)
            elapsed = result.get('elapsed_time', 0)
            per_doc = elapsed / count if count > 0 else 0
            print(f"  {count:>10} | {elapsed:>10.2f} | {per_doc:>10.4f}")

    # Serial vs Concurrent test
    print_separator("Serial vs Concurrent Comparison", "-")

    serial_results = report.get("serial_test", {})
    concurrent_results = report.get("concurrent_test", {})

    if serial_results:
        print(f"\n  Serial Mode ({len(serial_results.get('results', []))} calls):")
        print(f"    Total Time: {serial_results.get('total_elapsed_time', 0):.2f}s")
        print(f"    Avg Time per Call: {serial_results.get('avg_elapsed_time', 0):.2f}s")

    if concurrent_results:
        print(f"\n  Concurrent Mode ({len(concurrent_results.get('results', []))} calls, max {concurrent_results.get('max_concurrent', 0)} workers):")
        print(f"    Total Time: {concurrent_results.get('total_elapsed_time', 0):.2f}s")
        print(f"    Avg Time per Call: {concurrent_results.get('avg_elapsed_time', 0):.2f}s")
        print(f"    Max Time per Call: {concurrent_results.get('max_elapsed_time', 0):.2f}s")

    if serial_results and concurrent_results:
        speedup = serial_results.get('total_elapsed_time', 0) / concurrent_results.get('total_elapsed_time', 1)
        print(f"\n  🚀 Speedup Factor: {speedup:.2f}x")

    # Performance diagnosis
    print_separator("Performance Diagnosis", "=")
    print()

    avg_single_time = single_result.get('elapsed_time', 0) if single_result else 0

    if avg_single_time > 30:
        print("  🔴 CRITICAL: BGE API is extremely slow!")
        print(f"    Single call with 10 docs took {avg_single_time:.2f}s")
        print("    Recommendations:")
        print("    1. Check BGE server health and load")
        print("    2. Consider reducing input document count")
        print("    3. Consider deploying local rerank model")

    elif avg_single_time > 10:
        print("  🟡 WARNING: BGE API is slow!")
        print(f"    Single call with 10 docs took {avg_single_time:.2f}s")
        print("    Recommendations:")
        print("    1. Monitor API response time trends")
        print("    2. Consider concurrent calls in agent")

    elif avg_single_time > 5:
        print("  🟢 OK: BGE API response time is acceptable")
        print(f"    Single call with 10 docs took {avg_single_time:.2f}s")

    else:
        print("  ✅ GOOD: BGE API is fast")
        print(f"    Single call with 10 docs took {avg_single_time:.2f}s")

    # Check if concurrent helps
    if serial_results and concurrent_results:
        speedup = serial_results.get('total_elapsed_time', 0) / concurrent_results.get('total_elapsed_time', 1)
        if speedup > 1.5:
            print(f"\n  💡 Using concurrent calls can speed up {speedup:.2f}x")
            print("    Recommendation: Modify agent to use concurrent rerank calls")


def run_bge_test():
    """Run the BGE rerank API test."""
    print_separator("BGE Rerank API Performance Test", "=")
    print("\nThis test will help diagnose:")
    print("  1. Whether BGE API itself is slow")
    print("  2. Whether concurrent calls can improve performance")
    print("  3. How performance scales with document count")

    # Load BGE rerank client
    try:
        from finance_deep_research.rerank.bge_rerank_client import BgeRerankClient, load_rerank_config
    except ImportError as e:
        print(f"\nImport error: {e}")
        print("Please ensure the package is properly installed.")
        return

    # Load config
    config_path = project_root / "configs" / "finance_rerank.yaml"
    if not config_path.exists():
        print(f"\nConfig file not found: {config_path}")
        return

    rerank_config = load_rerank_config(str(config_path))
    reranker = BgeRerankClient(rerank_config)

    print(f"\nAPI URL: {reranker.url}")
    print(f"Timeout: {reranker.timeout}s")
    print(f"Default Top K: {reranker.top_k}")

    # Prepare test data
    query = TEST_QUERIES[0]
    documents = SAMPLE_DOCUMENTS

    print(f"\nTest Query: {query}")
    print(f"Test Documents: {len(documents)}")

    report = {
        "test_time": datetime.now().isoformat(),
        "api_url": reranker.url,
        "timeout": reranker.timeout,
    }

    # Test 1: Single call
    print("\n--- Test 1: Single Call ---")
    print(f"Testing with {len(documents)} documents...")
    single_result = test_single_rerank_call(reranker, query, documents, top_k=10)
    single_result["query"] = query
    report["single_call_test"] = single_result

    # Test 2: Document count scaling
    print("\n--- Test 2: Document Count Scaling ---")
    print("Testing with different document counts...")
    doc_count_results = test_different_doc_counts(reranker, query, documents)
    report["doc_count_test"] = doc_count_results

    # Test 3: Serial calls (simulating agent behavior)
    print("\n--- Test 3: Serial Calls (Agent-like behavior) ---")
    serial_result = test_multiple_rerank_calls_serial(reranker, TEST_QUERIES, documents, top_k=10)
    report["serial_test"] = serial_result

    # Test 4: Concurrent calls (potential optimization)
    print("\n--- Test 4: Concurrent Calls (Optimization) ---")
    concurrent_result = asyncio.run(
        test_multiple_rerank_calls_concurrent(reranker, TEST_QUERIES, documents, top_k=10, max_concurrent=5)
    )
    report["concurrent_test"] = concurrent_result

    # Print report
    print_test_report(report)

    # Save report
    output_file = project_root / "examples" / "bge_rerank_test_report.json"
    with open(output_file, "w", encoding="utf-8") as f:
        # Convert results to serializable format
        serializable_report = {}
        for key, value in report.items():
            try:
                json.dumps(value)
                serializable_report[key] = value
            except (TypeError, ValueError):
                serializable_report[key] = str(value)
        json.dump(serializable_report, f, ensure_ascii=False, indent=2)

    print(f"\n\nTest report saved to: {output_file}")


def main():
    """Main entry point."""
    run_bge_test()


if __name__ == "__main__":
    main()