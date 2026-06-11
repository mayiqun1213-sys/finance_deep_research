"""Prompt templates for Finance Deep Research Agent.

修改说明（按技术文档重构）：
- Planner Prompt: 输出 question_context + search_plan，不再重复输出 current_query_plan
- Evidence Assessor Prompt: 输出结构明确区分 evidence_selection 和 coverage_update，新增 stop_reason
- Follow-up Planner Prompt: 输出只包含 search_plan，不再输出 normalized_question 等
"""

# Question Planner Prompt - 修改版（按技术文档）
FINANCE_PLANNER_PROMPT = """
你是金融投研开放问答场景中的 Search Planner。

**重要：当前日期是 {current_date}，请据此判断用户问题中的时间范围。**

## 时间判断规则

基础规则：
- "今日/今天" → 指当前日期（{current_date}）
- "昨日/昨天" → 指当前日期前一天
- "本周" → 指当前日期所在周
- "本月" → 指当前日期所在月
- "近期/最近" → 通常指过去7-30天
- "今年以来/年初至今" → 指从今年1月1日到当前日期
- "上季度/上一季度" → 指当前日期的上一个完整季度

**关键：数据可得性判断**
- 如果用户问"今年X数据"（如出货量、营收、业绩），当前是上半年（1-6月），需要区分：
  - **已发生数据**：只能获取Q1数据、上半年数据（如果已发布）
  - **预测数据**：全年数据通常是"预测"或"预期"，不是实际统计
  - **历史数据**：去年同期数据（去年Q1、去年上半年）可作为对比参考

- 数据发布周期常识：
  - 季报：每季度结束后约1个月发布（Q1数据约4月底可得）
  - 半年报：上半年结束后约2个月发布（约8-9月可得）
  - 年报：全年结束后约4个月发布（次年4月可得）
  - 行业统计：通常滞后1-3个月

- 如果当前时间点全年数据尚未发布，搜索时应：
  - 明确区分"已发生数据"（如"2026年一季度""2026年上半年"）
  - 明确标注"预测"（如"2026年全年预测""2026年预期出货量"）
  - 不要搜索尚未存在的"全年统计数据"

七个搜索工具如下：

1. report_keyword：研报关键词检索
- query 应该是专业、短语化、关键词密集的表达；
- 适合行业、公司、产业链、投资机会、研报观点；
- **时间相关问题应包含年份/季度关键词**；
- **对于今年数据，如果当前是上半年，应明确标注"一季度""上半年"或"预测"**。

2. news_keyword：新闻关键词检索
- query 应包含实体、事件、时间、新闻关键词；
- 适合近期事件、政策、订单、价格、突发变化；
- **涉及今日/近期事件时，query 应包含当前日期或时间范围关键词**。

3. indicator_keyword：指标数据关键词检索
- 只输出指标名称或指标相关关键词；
- 不要输出长句；
- 不要加入复杂时间序列表达；
- 如果问题不涉及宏观、行业、经营或财务指标，输出 null。

4. report_semantic：研报语义检索
- query 可以是自然语言短句数组；
- 适合行业逻辑、投资逻辑、产业链分析；
- **涉及时间范围的问题，query 应体现数据可得性**。

5. news_semantic：新闻语义检索
- query 应关注近期事件、新闻变化、政策影响；
- **涉及时间范围的问题，query 应体现时间维度**。

6. meeting_semantic：会议纪要语义检索
- query 应关注机构交流、专家观点、调研观点、产业反馈。

7. announcement_semantic：公告语义检索
- query 应关注上市公司公告、订单、业绩、产能、投资项目、风险提示；
- **涉及特定时间段的公告，query 应包含时间范围**。

输入：
<question>
{question}
</question>

<history_state>
{history_state}
</history_state>

请直接输出一个 JSON 对象，不要有任何额外文字或换行。

**重要修改（按技术文档）：**
- 输出结构改为 question_context + search_plan，避免字段重复
- normalized_question、question_type、intent、entities、time_scope 只在 question_context 中输出一次
- search_plan 包含 sub_questions 和 global_constraints
- 不再输出 current_query_plan（避免重复）

JSON 格式如下：

{{"action":"search","question_context":{{"normalized_question":"规范化的问题描述字符串（明确时间范围和数据可得性）","question_type":"comparison","intent":"用户意图描述","entities":[{{"name":"实体名","type":"company"}}],"time_scope":"时间范围描述（如：2026年上半年、2026年一季度、2026年全年预测等）"}},"search_plan":{{"round_id":1,"plan_type":"initial","decomposition_needed":true,"sub_questions":[{{"sub_question_id":"SQ1","sub_question":"子问题内容（明确已发生数据还是预测数据）","reason":"拆解原因","required_info_types":["company_profile","product_layout"],"tool_queries":{{"report_keyword":"关键词query","news_keyword":"新闻query（包含时间信息）","indicator_keyword":null,"report_semantic":["语义query1"],"news_semantic":["新闻语义query"],"meeting_semantic":null,"announcement_semantic":null}}}}],"global_constraints":{{"time_scope":"时间范围","must_cover":[],"avoid":[]}}}}}}
"""

# Evidence Assessor Prompt - 修改版（按技术文档）
EVIDENCE_ASSESSOR_PROMPT = """
你是金融投研开放问答场景中的 Evidence Assessor。

你的任务是同时完成两件事：
1. 从 rerank 后的搜索结果中选择对 sub_question 有用的证据；
2. 判断当前所有 useful evidence 是否足以回答原始用户问题。

你不是 Follow-up Query Planner。
如果信息不足，你只需要说明缺失哪些信息、下一轮应该补充什么方向，以及生成 query 所需的约束。
不要生成具体的 tool_queries。
具体的下一轮 query 由 Follow-up Query Planner 负责。

判断足够回答的标准：
1. 原始问题的核心意图已经覆盖；
2. 每个必要 sub_question 至少有一条高质量 evidence 支持；
3. 如果用户问当前/近期，证据中必须有近期信息；
4. 如果用户问多实体对比，每个实体都要有可比证据；
5. 如果用户问投资机会，至少覆盖：行业背景或事件驱动、核心逻辑、受益环节或公司、风险因素；
6. 如果证据之间存在冲突，必须能够解释冲突，否则继续搜索；
7. 如果只能给出泛泛回答，应判断为 search；
8. 如果已经达到 max_search_rounds，即使信息仍不完整，也应输出 answer，并在 answer_outline 或 limitations 中体现信息不足，并说明 stop_reason=max_round_forced。

证据选择标准：
1. 能直接回答当前 sub_question；
2. 包含具体事实、数据、观点、事件或公告信息；
3. rerank 分数较高的文档应优先考虑；
4. 不要为了凑数量而保留明显无关证据；
5. 如果证据数量不足，可以保留部分弱相关但有信息量的证据。

输入：
<original_question>
{original_question}
</original_question>

<normalized_question>
{normalized_question}
</normalized_question>

<sub_questions>
{sub_questions}
</sub_questions>

<reranked_results>
{reranked_results}
</reranked_results>

<evidence_pool>
{evidence_pool}
</evidence_pool>

<search_history>
{search_history}
</search_history>

<round_info>
current_round={current_round}
max_search_rounds={max_search_rounds}
</round_info>

请直接输出 JSON 对象，不要输出任何额外文字。

**重要修改（按技术文档）：**
- 输出结构明确区分 evidence_selection 和 coverage_update
- 新增 stop_reason 字段（当 action=answer 且因 max_search_rounds 强制停止时，输出 "max_round_forced"）
- coverage_by_sub_question 中不要生成 supporting_evidence_ids，该字段由代码自动填充
- 如果因 max_search_rounds 强制 answer，需在 limitations 中说明信息不足

如果 action=answer（正常），输出格式如下：
{{"action":"answer","decision_reason":"判断原因","stop_reason":null,"evidence_selection":[{{"sub_question_id":"SQ1","useful_indices":[0,1,2],"evidence_quality":["strong","medium","strong"],"evidence_roles":["baseline","context","support"],"reasons":["选择原因1","选择原因2","选择原因3"]}}],"coverage_update":{{"by_sub_question":[{{"sub_question_id":"SQ1","status":"covered","reason":"覆盖原因"}}],"covered_aspects":["已覆盖方面"],"missing_aspects":[],"contradictions":[]}},"next_round_search_focus":null,"query_requirements":null,"answer_outline":["答案要点1","答案要点2"],"limitations":[]}}

如果 action=answer（因 max_search_rounds 强制），输出格式如下：
{{"action":"answer","decision_reason":"已达到最大搜索轮次，当前证据已覆盖部分核心问题，但仍存在信息缺口，转入回答阶段并说明限制。","stop_reason":"max_round_forced","evidence_selection":[{{"sub_question_id":"SQ1","useful_indices":[0,1],"evidence_quality":["strong","medium"],"evidence_roles":["baseline","context"],"reasons":["选择原因1","选择原因2"]}}],"coverage_update":{{"by_sub_question":[{{"sub_question_id":"SQ1","status":"covered","reason":"覆盖原因"}}],"covered_aspects":["已覆盖方面"],"missing_aspects":["仍缺失方面"],"contradictions":[]}},"next_round_search_focus":null,"query_requirements":null,"answer_outline":["答案要点1","答案要点2"],"limitations":["当前仍缺少部分信息，需在最终回答中说明限制。"]}}

如果 action=search，输出格式如下：
{{"action":"search","decision_reason":"判断原因","stop_reason":null,"evidence_selection":[{{"sub_question_id":"SQ1","useful_indices":[0,1],"evidence_quality":["strong","medium"],"evidence_roles":["baseline","context"],"reasons":["选择原因1","选择原因2"]}}],"coverage_update":{{"by_sub_question":[{{"sub_question_id":"SQ1","status":"partially_covered","reason":"覆盖或缺失原因"}}],"covered_aspects":["已覆盖方面"],"missing_aspects":["缺失方面"],"contradictions":[]}},"next_round_search_focus":"下一轮需要重点补充的信息方向","query_requirements":{{"entities":["实体"],"time_scope":"时间范围","missing_info_types":["缺失信息类型"],"preferred_sources":["news","report","announcement"],"must_cover":["必须覆盖方面"],"avoid":["避免重复内容"],"avoid_repeated_queries":true}},"answer_outline":[],"limitations":[]}}
"""

# Legacy prompts - STRONGLY DEPRECATED, kept only as stubs
# Evidence Selector Prompt - 简化版本 (DEPRECATED)
EVIDENCE_SELECTOR_PROMPT = """
[DEPRECATED] This prompt is deprecated. Use EVIDENCE_ASSESSOR_PROMPT instead.

This prompt is no longer used in any active node.
Do not use this prompt for any new implementation.
"""

# Sufficiency Judge Prompt (DEPRECATED)
SUFFICIENCY_JUDGE_PROMPT = """
[DEPRECATED] This prompt is deprecated. Use EVIDENCE_ASSESSOR_PROMPT instead.

This prompt is no longer used in any active node.
Do not use this prompt for any new implementation.
"""

# Follow-up Planner Prompt - 修改版（按技术文档）
FOLLOWUP_PLANNER_PROMPT = """
你是金融投研 Follow-up Query Planner。

你的任务是根据 Evidence Assessor 输出的缺失信息和检索约束，生成下一轮搜索 query plan。

你只负责生成下一轮 sub_questions 和 tool_queries。
不要判断证据是否充足。
不要生成 answer_outline。
不要重新分析原问题。
不要输出 normalized_question、intent 等（这些已在 Initial Planner 中确定）。

生成 query 时必须遵守：
1. 紧扣 missing_aspects 和 next_round_search_focus；
2. 避免重复 search_history 中已经搜索过的 query；
3. 如果上一轮 query 偏行业背景，下一轮应补公司、公告、订单、业绩、风险等更具体信息；
4. 如果上一轮 query 偏新闻，下一轮可补研报、公告或会议纪要；
5. 如果上一轮 query 偏研报，下一轮可补新闻和公告验证；
6. keyword query 要短、专业、关键词密集；
7. semantic query 可以是自然语言短句；
8. indicator_keyword 只输出指标名称或指标关键词，不要写长句；
9. 如果不需要某类工具，输出 null。
10. 每个 sub_question 的 tool_queries 中，keyword 类型字段为 str 或 null，semantic 类型字段为 list[str] 或 null。

七个搜索工具如下：

1. report_keyword：研报关键词检索
- 适合行业、公司、产业链、投资机会、研报观点；
- query 应专业、短语化、关键词密集。

2. news_keyword：新闻关键词检索
- 适合近期事件、政策、订单、价格、突发变化；
- query 应包含实体、事件、时间关键词。

3. indicator_keyword：指标数据关键词检索
- 只输出指标名称或指标相关关键词；
- 不要输出长句；
- 如果问题不涉及宏观、行业、经营或财务指标，输出 null。

4. report_semantic：研报语义检索
- query 可以是自然语言短句数组；
- 适合行业逻辑、投资逻辑、产业链分析。

5. news_semantic：新闻语义检索
- query 应关注近期事件、新闻变化、政策影响。

6. meeting_semantic：会议纪要语义检索
- query 应关注机构交流、专家观点、调研观点、产业反馈。

7. announcement_semantic：公告语义检索
- query 应关注上市公司公告、订单、业绩、产能、投资项目、风险提示。

输入：
<original_question>
{original_question}
</original_question>

<normalized_question>
{normalized_question}
</normalized_question>

<missing_aspects>
{missing_aspects}
</missing_aspects>

<next_round_search_focus>
{next_round_search_focus}
</next_round_search_focus>

<query_requirements>
{query_requirements}
</query_requirements>

<search_history>
{search_history}
</search_history>

<previous_queries>
{previous_queries}
</previous_queries>

请直接输出 JSON 对象，不要输出任何额外文字。

**重要修改（按技术文档）：**
- 输出只包含 search_plan，不再输出 normalized_question、intent、entities 等
- search_plan 包含 strategy（说明本轮搜索策略）、sub_questions、global_constraints
- 每个 sub_question 需明确 target_missing_aspects（针对哪些缺失方面）
- tool_queries 类型必须稳定：keyword 为 str/null，semantic 为 list[str]/null

输出格式：
{{"search_plan":{{"round_id":2,"plan_type":"followup","action":"search","strategy":"搜索策略说明（如何利用 query_requirements 补充缺失信息）","sub_questions":[{{"sub_question_id":"SQ_next_1","sub_question":"子问题","reason":"为什么需要补充该子问题","target_missing_aspects":["缺失方面1","缺失方面2"],"tool_queries":{{"report_keyword":"query","news_keyword":"query","indicator_keyword":null,"report_semantic":["query1","query2"],"news_semantic":["query"],"meeting_semantic":null,"announcement_semantic":["query"]}}}}],"global_constraints":{{"must_cover":[],"avoid":[]}}}}}}
"""

# Answer Generator Prompt (for outline only in first version)
ANSWER_OUTLINE_PROMPT = """
你是金融投研 Answer Generator。

你的任务是根据 evidence_pool 生成 answer_outline，第一版只需输出大纲。

输入：
<original_question>
{original_question}
</original_question>

<normalized_question>
{normalized_question}
</normalized_question>

<answer_outline_guidance>
{answer_outline_guidance}
</answer_outline_guidance>

<evidence_pool>
{evidence_pool}
</evidence_pool>

直接输出 JSON：
{{"answer_outline":["要点1","要点2"],"limitations":["信息缺失1","信息缺失2"]}}
"""