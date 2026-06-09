"""Test search tools directly."""

import sys
sys.path.insert(0, 'src')
import os

from finance_deep_research.tools.search_registry import load_search_tools
from finance_deep_research.tools.search_env import SearchEnv
from finance_deep_research.tools.http_search_tool import HttpSearchTool

# 测试单个工具
print("=== 测试单个工具 ===")
config = {
    "name": "test",
    "url": "http://vip.rpsearch.wmcloud.com/rpsearch/search/research",
    "method": "POST",
    "timeout": 10,
    "max_results": 3,
    "query_param": "input",
    "fixed_params": {"highlight": "true", "size": 3, "privilege": 1}
}
tool = HttpSearchTool("report_keyword", config)
results = tool.search("长江存储", "SQ1", 3)
print(f"report_keyword results: {len(results)}")
if results:
    print(f"  First title: {results[0].title[:80] if results[0].title else 'N/A'}")
    print(f"  First content: {results[0].content[:100] if results[0].content else 'N/A'}")

# 加载所有工具
print("\n=== 测试加载所有工具 ===")
tools = load_search_tools('configs/finance_search_tools.yaml')
print('Loaded tools:', list(tools.keys()))

# 创建搜索环境并测试
print("\n=== 测试 SearchEnv ===")
env = SearchEnv(tools)

query_plan = {
    'sub_questions': [
        {
            'sub_question_id': 'SQ1',
            'tool_queries': {
                'report_keyword': '长江存储 估值',
                'news_keyword': '长江存储 上市',
                'indicator_keyword': None,
                'report_semantic': ['长江存储估值'],
                'news_semantic': ['长江存储融资'],
                'meeting_semantic': None,
                'announcement_semantic': None
            }
        }
    ]
}

results = env.run(query_plan, top_k_per_tool=3)
print('Results by sub_question:', {k: len(v) for k, v in results.items()})

# 查看结果
for sq_id, docs in results.items():
    print(f"\n{sq_id} results:")
    for i, doc in enumerate(docs[:2]):
        print(f"  [{i}] {doc.source_tool}: {doc.title[:60] if doc.title else 'N/A'}")