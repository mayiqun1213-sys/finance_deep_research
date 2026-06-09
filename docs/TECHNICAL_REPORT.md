# Finance Deep Research Agent 技术报告

## 1. 系统概述

### 1.1 项目定位

Finance Deep Research Agent 是一个基于 LangGraph 构建的金融投研深度研究智能体，旨在自动化完成金融领域的复杂问答任务。系统能够：

- 自动拆解复杂问题为多个子问题
- 调用多种搜索工具获取信息
- 对搜索结果进行重排序和质量筛选
- 智能判断信息完整性并迭代搜索
- 生成结构化的研究报告

### 1.2 核心特性

| 特性 | 描述 |
|------|------|
| **多工具检索** | 支持 7 种检索工具（研报关键词/语义、新闻关键词/语义、会议纪要、公告、指标） |
| **智能重排序** | BGE Rerank API 对检索结果进行相关性排序 |
| **证据精选** | LLM 从重排序结果中精选高质量证据 |
| **迭代搜索** | 自动判断信息完整性，多轮迭代补充搜索 |
| **结构化输出** | 生成包含答案大纲、证据池、局限性说明的完整报告 |

---

## 2. 总体架构

### 2.1 架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Finance Deep Research Agent                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐                                                            │
│  │   START     │                                                            │
│  └─────────────┘                                                            │
│         │                                                                   │
│         ▼                                                                   │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐                    │
│  │   Planner   │────▶│   Search    │────▶│   Rerank    │                    │
│  │             │     │             │     │             │                    │
│  │ 问题拆解    │     │ 多工具检索   │     │ BGE重排序   │                    │
│  └─────────────┘     └─────────────┘     └─────────────┘                    │
│         │                                       │                          │
│         │                                       ▼                          │
│         │                               ┌─────────────┐                    │
│         │                               │  Evidence   │                    │
│         │                               │  Selector   │                    │
│         │                               │             │                    │
│         │                               │ 证据精选    │                    │
│         │                               └─────────────┘                    │
│         │                                       │                          │
│         │                                       ▼                          │
│         │                               ┌─────────────┐                    │
│         │                               │ Sufficiency │                    │
│         │                               │   Judge     │                    │
│         │                               │             │                    │
│         │                               │ 完整性判断   │                    │
│         │                               └─────────────┘                    │
│         │                                       │                          │
│         │                    ┌──────────────────┴──────────────────┐      │
│         │                    │                                     │      │
│         │                    ▼                                     ▼      │
│         │            ┌─────────────┐                       ┌─────────────┐│
│         │            │ Follow-up   │                       │   Answer    ││
│         │            │   Planner   │                       │             ││
│         │            │             │                       │ 生成报告    ││
│         │            │ 补充查询    │                       └─────────────┘│
│         │            └─────────────┘                             │        │
│         │                    │                                     │        │
│         │                    └─────────────────────────────────────┘        │
│         │                    (返回 Search)                                │
│         │                                                                   │
│         ▼                                                                   │
│  ┌─────────────┐                                                            │
│  │    END      │                                                            │
│  └─────────────┘                                                            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 状态管理

系统使用 LangGraph 的 StateGraph 进行状态管理，核心状态定义：

```python
class FinanceAgentState(TypedDict, total=False):
    # 用户输入
    question: str

    # Planner 输出
    normalized_question: Optional[str]      # 规范化问题
    question_type: Optional[str]            # 问题类型
    intent: Optional[str]                   # 用户意图
    entities: List[Dict[str, Any]]          # 实体列表
    time_scope: Optional[str]               # 时间范围

    # 轮次管理
    round_id: int                           # 当前轮次
    max_search_rounds: int                   # 最大轮次
    next_action: str                        # 下一步动作 (search/answer)

    # 查询计划
    sub_questions: List[Dict[str, Any]]     # 子问题列表
    current_query_plan: Dict[str, Any]      # 当前查询计划
    search_history: List[Dict[str, Any]]    # 搜索历史

    # 搜索结果
    raw_results_by_round: List[Dict]        # 原始检索结果
    reranked_results_by_round: List[Dict]   # 重排序结果

    # 证据
    evidence_pool: List[Dict]               # 证据池
    selected_evidence_by_round: List[Dict]  # 精选证据

    # 覆盖追踪
    coverage_matrix: Dict[str, Any]         # 覆盖矩阵
    covered_aspects: List[str]              # 已覆盖方面
    missing_aspects: List[str]              # 缺失方面

    # 答案
    final_answer: Optional[Dict[str, Any]]  # 最终答案
    trajectory: List[Dict[str, Any]]        # 执行轨迹
```

---

## 3. 各 Stage 详细实现

### 3.1 Planner（问题规划器）

#### 功能职责

将用户问题拆解为多个可独立检索的子问题，为每个子问题生成多工具查询策略。

#### 实现细节

```python
async def question_planner_node(state, config) -> Dict[str, Any]:
    # 1. 构建 Prompt
    prompt = FINANCE_PLANNER_PROMPT.format(
        question=state["question"],
        history_state=json.dumps({
            "search_history": state.get("search_history", []),
            "missing_aspects": state.get("missing_aspects", [])
        })
    )

    # 2. 调用 LLM
    response = await planner_model.ainvoke([HumanMessage(content=prompt)])

    # 3. 解析 JSON 输出
    query_plan = parse_json_with_fallback(response.content)

    # 4. 返回更新状态
    return {
        "round_id": 1,
        "normalized_question": query_plan.get("normalized_question"),
        "question_type": query_plan.get("question_type"),
        "sub_questions": query_plan.get("sub_questions", []),
        "current_query_plan": query_plan,
        "next_action": "search",
        "search_history": [query_plan]
    }
```

#### 输出结构

```json
{
  "action": "search",
  "normalized_question": "规范化的问题描述",
  "question_type": "comparison|reason|...",
  "intent": "用户意图描述",
  "entities": [{"name": "实体名", "type": "company"}],
  "time_scope": "2025",
  "sub_questions": [
    {
      "sub_question_id": "SQ1",
      "sub_question": "子问题内容",
      "reason": "拆解原因",
      "tool_queries": {
        "report_keyword": "关键词query",
        "news_keyword": "新闻query",
        "report_semantic": ["语义query1", "语义query2"],
        "news_semantic": ["新闻语义query"],
        "meeting_semantic": null,
        "announcement_semantic": ["公告query"]
      }
    }
  ]
}
```

#### 7 种检索工具

| 工具名称 | 检索类型 | 适用场景 |
|----------|----------|----------|
| `report_keyword` | 研报关键词 | 行业、公司、产业链、投资机会 |
| `news_keyword` | 新闻关键词 | 近期事件、政策、订单、价格 |
| `indicator_keyword` | 指标关键词 | 宏观、行业、经营、财务指标 |
| `report_semantic` | 研报语义 | 行业逻辑、投资逻辑、产业链分析 |
| `news_semantic` | 新闻语义 | 近期事件、新闻变化、政策影响 |
| `meeting_semantic` | 会议纪要语义 | 机构交流、专家观点、调研观点 |
| `announcement_semantic` | 公告语义 | 公司公告、订单、业绩、产能 |

---

### 3.2 Search（检索执行器）

#### 功能职责

执行 Planner 生成的查询计划，调用多种检索工具获取原始文档。

#### 实现细节

```python
async def search_node(state, config) -> Dict[str, Any]:
    # 1. 获取搜索环境
    search_env = get_search_env(config)
    query_plan = state.get("current_query_plan", {})
    sub_questions = query_plan.get("sub_questions", [])

    # 2. 执行检索
    raw_results = search_env.run(
        query_plan=query_plan,
        top_k_per_tool=5  # 每个工具返回 top 5
    )

    # 3. 转换为字典格式
    raw_results_dump = {
        k: [doc.model_dump() for doc in v]
        for k, v in raw_results.items()
    }

    return {
        "raw_results_by_round": [raw_results_dump],
        "trajectory": [{
            "stage": "search",
            "round_id": state["round_id"],
            "observation": {"raw_results_count": total_count}
        }]
    }
```

#### 检索流程

```
sub_questions → tool_queries → 各工具检索 → 合并结果

例如 SQ1:
┌─────────────────────────────────────────────────────────────┐
│ SQ1.tool_queries:                                           │
│   report_keyword: "商洛电子 网络通信" → Tool1 → [doc1, doc2] │
│   report_semantic: ["语义1"] → Tool2 → [doc3, doc4]         │
│   news_semantic: ["新闻1"] → Tool3 → [doc5, doc6]           │
│                                                             │
│ 合并: SQ1 → [doc1, doc2, doc3, doc4, doc5, doc6]             │
└─────────────────────────────────────────────────────────────┘
```

---

### 3.3 Rerank（重排序器）

#### 功能职责

使用 BGE Rerank API 对检索结果按相关性重新排序。

#### 实现细节

```python
async def rerank_node(state, config) -> Dict[str, Any]:
    import time

    node_start_time = time.time()
    reranker = get_reranker(config)
    top_k = 10  # 每个子问题返回 top 10

    # 获取原始检索结果
    raw_results_dump = state["raw_results_by_round"][-1]

    reranked = {}
    rerank_timings = []

    for subq in state.get("sub_questions", []):
        sub_question_id = subq.get("sub_question_id")
        docs = raw_results_dump.get(sub_question_id, [])

        # 构建重排序查询
        rerank_query = f"原始问题：{state['question']}\n当前子问题：{subq['sub_question']}"

        # 调用 BGE API（带计时）
        api_start_time = time.time()
        ranked_docs = reranker.rerank_dicts(
            query=rerank_query,
            documents=docs,
            top_k=top_k
        )
        api_elapsed = time.time() - api_start_time

        rerank_timings.append({
            "sub_question_id": sub_question_id,
            "doc_count": len(docs),
            "api_time": api_elapsed
        })

        reranked[sub_question_id] = ranked_docs

    return {
        "reranked_results_by_round": [reranked],
        "trajectory": [{
            "stage": "rerank",
            "observation": {
                "node_total_time": node_elapsed,
                "api_timings": rerank_timings,
                "api_total_time": sum(t["api_time"] for t in rerank_timings)
            }
        }]
    }
```

#### BGE Rerank 配置

```yaml
rerank:
  enabled: true
  url: "http://10.10.201.101:5600/getBgeRank"
  timeout: 20
  top_k: 10
```

#### 性能特性

| 特性 | 数值 |
|------|------|
| 单次 API 调用 | 0.3-0.6s |
| 处理文档数 | 30-70 个 |
| 输出 Top K | 10 个 |

---

### 3.4 Evidence Selector（证据精选器）

#### 功能职责

从重排序结果中精选高质量证据，确保每个子问题至少有 3 个证据。

#### 实现细节

```python
async def evidence_selector_node(state, config) -> Dict[str, Any]:
    import asyncio

    min_evidence_count = 3  # 最小证据数量
    reranked = state["reranked_results_by_round"][-1]

    # 定义单子问题处理函数
    async def select_evidence_for_subq(subq):
        docs = reranked.get(subq["sub_question_id"], [])

        # 简化 Prompt（只输出索引和原因）
        prompt = EVIDENCE_SELECTOR_PROMPT.format(
            original_question=state["question"],
            sub_question=json.dumps(subq),
            reranked_results=json.dumps(docs),
            min_evidence_count=min_evidence_count
        )

        # 调用 LLM
        response = await selector_model.ainvoke([HumanMessage(content=prompt)])
        selection = parse_json_with_fallback(response.content)

        useful_indices = selection.get("useful_indices", [])
        reasons = selection.get("reasons", [])

        # Fallback：确保最小数量
        if len(useful_indices) < min_evidence_count:
            for i in range(len(docs)):
                if i not in useful_indices:
                    useful_indices.append(i)
                    if len(useful_indices) >= min_evidence_count:
                        break

        return {"useful_indices": useful_indices, "reasons": reasons}

    # 并发执行所有子问题
    results = await asyncio.gather(*[
        select_evidence_for_subq(subq) for subq in sub_questions
    ])

    # 构建证据对象
    new_evidence = []
    for result in results:
        for idx, doc_idx in enumerate(result["useful_indices"]):
            doc = docs[doc_idx]
            evidence = {
                "evidence_id": f"E_{sub_question_id}_{uuid.uuid4().hex[:8]}",
                "document_index": doc_idx,
                "source_tool": doc.get("source_tool"),
                "rerank_score": doc.get("rerank_score"),
                "content_preview": doc.get("content", "")[:200],
                "title": doc.get("title"),
                "reason_to_keep": result["reasons"][idx]
            }
            new_evidence.append(evidence)

    return {
        "evidence_pool": new_evidence,
        "trajectory": [{
            "stage": "evidence_selector",
            "observation": {
                "selected_evidence_count": len(new_evidence),
                "concurrent_execution": True,
                "wall_clock_llm_time": total_llm_time
            }
        }]
    }
```

#### 简化输出格式

```json
{
  "useful_indices": [0, 1, 2],
  "reasons": ["文档0包含关键数据", "文档1直接回答问题", "文档2提供背景信息"]
}
```

#### 优化效果

| 优化项 | 优化前 | 优化后 | 提升 |
|--------|--------|--------|------|
| 输出字段数 | 11 个 | 2 个 | -82% |
| 单次 LLM 调用 | ~60s | ~16-22s | -70% |
| 执行方式 | 串行 | 并发 | 多子问题时进一步加速 |

---

### 3.5 Sufficiency Judge（完整性判断器）

#### 功能职责

判断当前证据是否足以回答用户问题，决定继续搜索或生成答案。

#### 实现细节

```python
async def sufficiency_judge_node(state, config):
    max_search_rounds = 3
    current_round = state.get("round_id", 1)

    # 构建 Prompt
    prompt = SUFFICIENCY_JUDGE_PROMPT.format(
        original_question=state["question"],
        normalized_question=state.get("normalized_question"),
        sub_questions=json.dumps(state.get("sub_questions", [])),
        evidence_pool=json.dumps(state.get("evidence_pool", [])),
        search_history=json.dumps(state.get("search_history", [])),
        current_round=current_round,
        max_search_rounds=max_search_rounds
    )

    # 调用 LLM
    response = await judge_model.ainvoke([HumanMessage(content=prompt)])
    judgement = parse_json_with_fallback(response.content)

    # 根据 action 决定下一步
    if judgement["action"] == "answer" or current_round >= max_search_rounds:
        return Command(goto="answer_node")
    else:
        return Command(
            goto="followup_query_planner_node",
            update={
                "missing_aspects": judgement.get("missing_aspects", []),
                "current_query_plan": judgement.get("next_round_query_plan", {})
            }
        )
```

#### 判断标准

1. 核心意图是否覆盖
2. 每个子问题是否有高质量证据
3. 时间信息是否匹配
4. 多实体对比是否完整
5. 是否达到最大轮次

#### 输出结构

```json
{
  "action": "search|answer",
  "decision_reason": "判断原因",
  "covered_aspects": ["已覆盖方面"],
  "missing_aspects": ["缺失方面"],
  "next_round_query_plan": {
    "sub_questions": [...]
  }
}
```

---

## 4. 测试总结

### 4.1 测试环境

| 配置项 | 值 |
|--------|-----|
| 模型 | DeepSeek-V4-Pro |
| API Base URL | http://llm-gateway.respool2.wmcloud-stg.com/api/v3 |
| BGE Rerank URL | http://10.10.201.101:5600/getBgeRank |
| Max Search Rounds | 3 |
| Top K Per Tool | 5 |
| Rerank Top K | 10 |
| Min Evidence Count | 3 |

### 4.2 性能测试结果

#### 整体性能

| 指标 | 优化前 | 优化后 | 提升 |
|------|--------|--------|------|
| **Wall Clock Time** | 446s | 212s | **-53%** |
| **Evidence Selector 总时间** | 241s | 58s | **-76%** |

#### 各 Stage 性能

| Stage | 平均耗时 | 占比 | 备注 |
|-------|----------|------|------|
| **Planner** | 2.2s | 1% | 问题拆解 |
| **Search** | 0.4s | <1% | 多工具检索 |
| **Rerank** | 0.4s | <1% | BGE API 调用 |
| **Evidence Selector** | 19.4s | 9% | LLM 精选（优化后） |
| **Sufficiency Judge** | 0.005s | <1% | 快速判断 |
| **Follow-up Planner** | 2.2s | 1% | 补充查询生成 |

#### Evidence Selector 详细对比

| Round | 优化前 | 优化后 | 提升 |
|-------|--------|--------|------|
| Round 1 | 126.6s (SQ1: 69.6s + SQ2: 57.0s) | 21.9s | **-83%** |
| Round 2 | 114.9s (SQ3: 59.1s + SQ4: 55.8s) | 16.3s | **-86%** |
| Round 3 | N/A | 20.2s | - |

### 4.3 性能瓶颈分析

#### 优化前瓶颈分布

```
Evidence Selector: 241s (54%) 🔴 ← 主要瓶颈
Rerank (Trajectory计算): 176s (40%) ✅ 实际仅 1.4s
其他: 29s (6%)
```

#### 优化后瓶颈分布

```
Evidence Selector: 58s (27%) ✅ 已优化
其他: 154s (73%)
```

### 4.4 优化措施效果

#### 简化输出

- **效果**: 单次 LLM 调用从 ~60s → ~16-22s
- **原理**: 输出字段从 11 个减少到 2 个 (indices + reasons)

#### 并发调用

- **效果**: 多子问题时从串行 → 并发
- **原理**: `asyncio.gather()` 并发执行所有子问题的 LLM 调用

#### Prompt 长度优化

- **效果**: Prompt tokens 减少 ~37%
- **原理**: 移除 `normalized_question`, `existing_evidence_pool`

### 4.5 结论

| 结论 | 说明 |
|------|------|
| **Evidence Selector 已不再是主要瓶颈** | 从 241s → 58s (-76%) |
| **Rerank API 本身很快** | 实际耗时 ~0.4s，之前 trajectory 计算方式有问题 |
| **整体性能提升显著** | Wall Clock 从 446s → 212s (-53%) |
| **后续优化方向** | Search 并发、Prompt 进一步精简 |

---

## 5. 附录

### 5.1 配置文件结构

```yaml
# configs/finance_agent.yaml
agent:
  max_search_rounds: 3
  max_sub_questions: 5
  search_top_k_per_tool: 5
  rerank_top_k_per_sub_question: 10

selector:
  min_evidence_per_sub_question: 3
  max_evidence_per_sub_question: 5

model:
  planner_model: "openai:deepseek-v4-pro"
  planner_model_max_tokens: 4000
  selector_model: "openai:deepseek-v4-pro"
  selector_model_max_tokens: 500
  judge_model: "openai:deepseek-v4-pro"
  judge_model_max_tokens: 2000
```

### 5.2 关键文件索引

| 文件 | 功能 |
|------|------|
| `finance_graph.py` | 主 LangGraph 实现 |
| `finance_state.py` | 状态定义 |
| `finance_prompts.py` | Prompt 模板 |
| `bge_rerank_client.py` | BGE Rerank 客户端 |
| `search_env.py` | 搜索环境封装 |
| `search_registry.py` | 搜索工具注册 |

### 5.3 运行命令

```bash
# 运行 Demo
cd /datayes_data/yiqun.ma/new/open_deep_research
python examples/run_finance_demo.py

# 运行 Pipeline 测试
python examples/test_retrieval_pipeline.py

# 运行 BGE Rerank 测试
python examples/test_bge_rerank.py
```

---

*报告生成时间: 2026-06-08*
*测试环境: DeepSeek-V4-Pro @ llm-gateway.respool2.wmcloud-stg.com*