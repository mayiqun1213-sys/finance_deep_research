# Finance Search Framework 3.0

## 1. Design goals

Current scope boundary: all seven enabled search tools are still broadcast for
every sub-question, and no clarification flow is introduced for ambiguous user
questions. Those two capabilities are intentionally deferred.

The graph is optimized for real financial Q&A rather than exhaustive report writing:

1. **Answer after one retrieval round when evidence is sufficient.** Evidence Assessor autonomously decides whether a core gap requires follow-up.
2. **The planner describes the information need, not search endpoints.** Each target contains exactly one semantic query and one keyword query.
3. **Evidence is document-diverse by construction.** One physical document can occupy at most one candidate/evidence slot, even if several tools retrieve it.
4. **Public/external evidence is observable and reserved.** Every enabled tool is called, including external endpoints; an external candidate/evidence is reserved whenever one is available.
5. **Every component has a stable, training-friendly contract.** New persisted records use `schema_version = "3.0"`.

The implementation keeps the useful upstream `open_deep_research` ideas—a small
LangGraph state, explicit node boundaries, bounded research loops, concurrent
tool execution, and a final evidence-compression step—but replaces the upstream
open-ended researcher loop with a finance-specific planner/router/assessor path.
That change is intentional: real Q&A needs predictable latency and trainable
component records more than unconstrained breadth.

## 2. Runtime flow

```mermaid
flowchart LR
    Q["User question"] --> P["Initial Planner"]
    P --> R["Deterministic Query Router"]
    R --> S["Concurrent Search"]
    S --> B["BGE Rerank: candidate pool"]
    B --> D["Document/source diversification"]
    D --> A["Evidence Assessor"]
    A -->|"answer by default"| G["Answer Generator"]
    A -->|"high-value core gap only"| F["Follow-up Planner"]
    F --> R
```

`max_search_rounds=3` is only a safety ceiling. Evidence Assessor decides whether to answer or continue after every round.

## 3. Component contracts

### 3.1 Graph input

```json
{
  "question": "用户原始问题",
  "current_date": "2026-06-23",
  "max_search_rounds": 3
}
```

Only `question` is required. The other fields can be supplied by runtime configuration.

### 3.2 Initial Planner

Input:

```json
{
  "question": "用户原始问题",
  "current_date": "2026-06-23"
}
```

Output (`InitialPlannerOutput`):

```json
{
  "schema_version": "3.0",
  "question_type": "fact_lookup",
  "entities": ["实体"],
  "time_scope": "2026Q1",
  "sub_questions": [
    {
      "sub_question_id": "SQ1",
      "sub_question": "单一、可检索的核心目标",
      "query_pair": {
        "semantic_query": "自然语言信息需求",
        "keyword_query": "实体 核心字段 2026Q1"
      },
      "target_missing": []
    }
  ],
  "constraints": {"must_cover": ["回答不可缺少项"]}
}
```

Hard invariants:

- `sub_questions`: simple questions default to 1; complex multi-entity/multi-field tasks allow up to 6.
- IDs are assigned by code and are globally unique across rounds; the model never generates IDs.
- Exactly two query strings per target.
- No tool name appears in model-generated queries.
- Multiple entities requesting the same field stay in one target.

### 3.3 Deterministic Query Router

The router sends every search target to **all enabled tools**. Semantic tools always receive `semantic_query`; keyword tools always receive `keyword_query`. The planner does not select or suppress tools.

| Tool | Query used |
|---|---|
| `report_keyword` | `keyword_query` |
| `news_keyword` | `keyword_query` |
| `indicator_keyword` | `keyword_query` |
| `report_semantic` | `semantic_query` |
| `news_semantic` | `semantic_query` |
| `meeting_semantic` | `semantic_query` |
| `announcement_semantic` | `semantic_query` |

With the current configuration this creates **seven API calls per target**. Calls run concurrently. Disabled/unavailable tools are removed at runtime.

Search node output:

```json
{
  "schema_version": "3.0",
  "round_id": 1,
  "results_by_sub_question": {
    "SQ1": ["SearchResult", "..."]
  }
}
```

`SearchResult` contains `doc_id`, `source_tool`, `sub_question_id`, `query`, `title`, `content`, `source`, `publish_time`, `url`, scores, and raw `metadata`.

### 3.4 Rerank and diversity layer

Rerank first scores a larger `rerank_candidate_pool`; code then applies:

- canonical identity: `doc_id`, else normalized URL, else title + source;
- at most one item per physical document;
- source-family round-robin;
- at least one external candidate when one exists;
- final assessor candidate limit per sub-question.

Output:

```json
{
  "schema_version": "3.0",
  "round_id": 1,
  "diverse_candidates_by_sub_question": {
    "SQ1": [
      {
        "doc_id": "...",
        "canonical_doc_key": "...",
        "source_access": "external",
        "rerank_score": 0.91
      }
    ]
  }
}
```

### 3.5 Evidence Assessor

Input contains only the normalized question, active targets, diversified current candidates, accumulated evidence, compact coverage, search history and round budget. Candidate indices are local to each sub-question.

Answer output:

```json
{
  "action": "answer",
  "selected": [{"sub_question_id": "SQ1", "indices": [0, 1]}],
  "retained_evidence_ids": [],
  "coverage": [{"sub_question_id": "SQ1", "status": "covered"}],
  "missing": [],
  "stop_reason": "evidence_sufficient"
}
```

Follow-up output (rare path):

```json
{
  "action": "search",
  "selected": [{"sub_question_id": "SQ1", "indices": [0]}],
  "retained_evidence_ids": [],
  "coverage": [{"sub_question_id": "SQ1", "status": "partial"}],
  "missing": ["准确且会影响核心结论的原子事实"],
  "followup": {
    "strategy_change": "从新闻切换到原始公告"
  }
}
```

Evidence Assessor's normalized `action` controls routing. Code additionally enforces `must_cover`, the maximum-round bound, and stops repeated zero-yield searches with `no_incremental_evidence`. Model-selected indices are validated, deduplicated again, and supplemented with the best available external candidate when needed.

### 3.6 Follow-up Planner

Input: original question, exact missing facts, prior queries and the required strategy change.

Output uses the same `PlannedSearchTarget` contract as the initial planner. It produces at most two targets and never names tools. Repeated endpoint/query fingerprints are removed before execution.

### 3.7 Graph output

```json
{
  "final_answer": {
    "schema_version": "3.0",
    "answer": "可直接展示的 Markdown 答案",
    "citations": [{"number": 1, "evidence_id": "E_...", "title": "...", "url": "..."}],
    "used_evidence_ids": ["E_..."],
    "limitations": ["..."],
    "parse_mode": "plain_text",
    "parse_status": "success"
  },
  "node_traces": ["NodeTrace", "..."]
}
```

## 4. Training-data record

Each `node_trace` is a component-level supervised example:

```json
{
  "schema_version": "3.0",
  "node_name": "planner|search|rerank|evidence_assessor|followup_planner|answer",
  "round_id": 1,
  "node_input": {},
  "node_output": {},
  "state_delta": {},
  "quality_flags": {},
  "created_at": "ISO-8601"
}
```

Recommended dataset views:

- planner SFT: planner `node_input -> node_output`;
- assessor SFT/preference: assessor input and normalized decision;
- query-rewrite SFT: follow-up input and output;
- answer SFT: question + numbered evidence -> Markdown answer with `[n]` references;
- end-to-end trajectory: all traces ordered by `(round_id, node order)`.

Recommended quality filters:

- JSON parses and matches schema version 3.0;
- `unique_document_count == evidence_count`;
- `has_external_evidence == true` when external candidates were available;
- no repeated query fingerprint in a follow-up;
- retain the Assessor's answer/search decision and rationale for later preference-data construction;
- distinguish `evidence_sufficient`, `search_exhausted`, and `max_round_reached` stop reasons.
- calculate search yield from the deduplicated Evidence Pool and original missing sub-question IDs;
- stop after two consecutive zero-gain rounds, or when the Follow-up Planner produces no query below the `0.85` history-similarity threshold.

Raw API payloads may contain licensed or sensitive fields. Keep them outside SFT records unless data governance explicitly permits them; the compact contracts are the preferred training surface.

## 5. Configuration knobs

Main settings in `configs/finance_agent.yaml`:

- `max_search_rounds`: total round ceiling;
- `search_top_k_per_tool`: recall per endpoint;
- `rerank_candidate_pool`: documents scored before diversity selection;
- `rerank_top_k_per_sub_question`: diversified candidate count sent to assessor;
- `evidence.max_per_document`: physical-document quota;
- `evidence.min_external_candidates`: external candidate reservation;
- `evidence.require_external`: external routing and evidence policy;
- `evidence.max_per_sub_question`: final selected evidence cap.

Tool metadata in `configs/finance_search_tools.yaml` explicitly declares `query_mode`, `source_family`, and `access`.
