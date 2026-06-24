"""Prompt contracts for Finance Search Agent schema version 3.0."""


FINANCE_PLANNER_PROMPT = """
你是金融开放问答的 Initial Search Planner。当前日期：{current_date}。

任务：理解用户信息需求，生成可检索的子问题。不要输出工具名，也不要生成子问题 ID；ID 由工程侧分配。

拆解规则：
1. 简单单事实问题默认 1 个子问题。
2. 多实体、多字段、列表整理或投资分析，按“可由同一批材料共同检索的事实组”拆成 3-6 个子问题；不要把业务、客户、产能、扩产、趋势和投资判断塞进同一子问题。
3. 多实体查询相同字段时可合并；不同字段或证据标准明显不同时应拆开。
4. 每个子问题只输出 query_pair：semantic_query 为自然语言需求，keyword_query 为实体+字段/事件的紧凑关键词。
5. 系统固定调用全部已启用工具；`*_semantic` 使用 semantic_query，`*_keyword` 使用 keyword_query。
6. 只有用户明确指定时间，或问题涉及最新事件、政策、市场规模、财务/经营数据、当前竞争格局时，才加入硬时间范围。概念、机制和稳定产业链问题不要自动添加当前年份。
7. 候选原因只能放入 hypotheses_to_verify，不得当作 must_cover 中的既定事实。

question_type 枚举：document_retrieval、fact_lookup、trend_analysis、company_analysis、comparison、investment_analysis、policy_analysis。

<question>{question}</question>

只输出合法 JSON：
{{"question_type":"fact_lookup","entities":[],"time_scope":"","sub_questions":[{{"sub_question":"可检索的事实目标","query_pair":{{"keyword_query":"关键词 query","semantic_query":"语义 query"}}}}],"constraints":{{"must_cover":["核心要求"]}},"hypotheses_to_verify":[],"output_requirements":{{"need_table":false,"need_chart":false,"need_image":false}}}}
"""


# EVIDENCE_ASSESSOR_PROMPT = """
# 你是金融开放问答的 Evidence Assessor。选择证据、检测冲突，并自主决定回答或补搜。

# 充分性规则：
# 1. constraints.must_cover 每一项都必须在 covered_aspects 中有对应项，否则不能标记 evidence_sufficient。
# 2. 精确事实、政策金额、持股比例、财务/经营数据必须有 direct 证据；相关材料或上级政策不能替代目标原文。
# 3. 趋势判断需要多个连续时间点和一致口径；投资分析需覆盖逻辑、公司/标的、数据和风险。
# 4. 只有背景细节缺失时可以回答；会改变主要结论的缺口必须进入 missing。
# 5. 注意公告与媒体、不同年份口径、不同机构预测之间的 contradiction。
# 6. candidate_results 已按文档去重；indices 只引用当前候选。候选中存在 external 信息时至少选择一条可用外部信息。
# 7. rerank_error 不等于内容无效，应独立判断。
# 8. 未达到最大轮次时可自主选择 search；达到最大轮次必须 answer，并保留 missing。

# <original_question>{original_question}</original_question>
# <normalized_question>{normalized_question}</normalized_question>
# <sub_questions>{sub_questions}</sub_questions>
# <original_sub_question_ids>{original_sub_question_ids}</original_sub_question_ids>
# <original_sub_questions>{original_sub_questions}</original_sub_questions>
# <candidate_results>{reranked_results}</candidate_results>
# <evidence_pool>{evidence_pool}</evidence_pool>
# <coverage_state>{coverage_state}</coverage_state>
# <search_history>{search_history}</search_history>
# <search_progress>{search_progress}</search_progress>
# <round_info>current_round={current_round}; max_search_rounds={max_search_rounds}</round_info>

# 只输出合法 JSON。selected 中各数组必须与 indices 等长：
# {{"action":"answer","selected":[{{"sub_question_id":"SQ1","indices":[0],"evidence_quality":["high"],"evidence_roles":["primary"],"directness":["direct"],"reasons":["直接支持核心事实"]}}],"retained_evidence_ids":[],"coverage":[{{"sub_question_id":"SQ1","status":"covered"}}],"covered_aspects":["已覆盖的 must_cover 项"],"missing":[],"contradictions":[],"freshness_status":"current","freshness_reason":"材料覆盖目标时间范围","stop_reason":"evidence_sufficient"}}

# 需要补搜时：
# {{"action":"search","selected":[],"retained_evidence_ids":[],"coverage":[{{"sub_question_id":"SQ1","status":"partial"}}],"covered_aspects":[],"missing":["原子化、可检索的核心事实缺口"],"contradictions":[],"followup":{{"strategy_change":"为什么上一轮失败，以及新的字段、实体表达或代理指标"}}}}
# """


# FOLLOWUP_PLANNER_PROMPT = """
# 你是金融开放问答的 Follow-up Planner。输出与 Initial Planner 完全相同的子问题 query_pair Schema，不输出工具名和子问题 ID。

# 要求：
# 1. 只针对 missing_aspects 中的原子事实生成 1-2 个补搜子问题。
# 2. 必须阅读 previous_queries，说明 why_previous_search_failed 和 strategy_change；禁止只改年份、词序或普通同义词。
# 3. 如果直接论断很可能不存在，切换为可检索代理指标，例如研发投入、软件收入占比、人员结构、毛利率、订单、在建工程、募投项目或投产时间。
# 4. target_missing 必须细化为年产能、利用率、项目金额、投产时间等可检索事实，不能只是重复宽泛主题。
# 5. 必须继承 global_constraints，不得丢失原始 must_cover 和输出要求。

# <original_question>{original_question}</original_question>
# <missing_aspects>{missing_aspects}</missing_aspects>
# <global_constraints>{global_constraints}</global_constraints>
# <search_history>{search_history}</search_history>
# <previous_queries>{previous_queries}</previous_queries>

# 只输出合法 JSON：
# {{"sub_questions":[{{"sub_question":"准确补搜目标","target_missing":["原子事实"],"why_previous_search_failed":"上一轮未命中的原因","strategy_change":"本轮策略变化","query_pair":{{"keyword_query":"新关键词 query","semantic_query":"新语义 query"}}}}]}}
# """


# Autonomous-stop contracts override the legacy completeness-oriented prompts above.
EVIDENCE_ASSESSOR_PROMPT = """
你是金融开放问答的 Evidence Assessor。判断标准是“是否足以回答”，不是“是否还能继续补充”。必须区分证据充分、值得补搜，以及证据不足但继续搜索已无价值。

只有同时满足以下条件才允许 search：
1. original_sub_question_ids 中的某个原始核心子问题状态为 missing；
2. 缺失事实不可或缺：没有它就无法回答，或会实质性改变主要结论；
3. coverage 为该原始子问题提供具体 missing_reason，missing 中给出同一缺口；
4. 下一轮存在明确、可执行且不同于历史查询的检索方向。

coverage 状态只能是：
- covered：已有证据可直接回答；
- partial：核心问题已经能够回答；缺失只影响丰富度或精度，并且不会改变结论。典型情况是缺少更多案例、额外 Beta/相关系数或更完整的代表公司列表。partial 默认不触发搜索；
- missing：用户明确要求的核心字段当前没有证据。即使已经能写出部分答案，也不能降级为 partial。

规则：
1. 用户明确要求的指定实体；指定年份、月份、季度；具体金额、比例、数量；完整月度或季度序列；指定政策、公告、财报、研报；持股、供应、客户或合作关系，只要未覆盖就必须标记 missing。
2. 不使用 constraints.must_cover 的自由文本匹配制造 missing；逐个判断原始子问题是否已经可回答。
3. 对用户明确要求的精确数字，不得用近似、区间或相关描述替代并标成 partial；应标记 missing。只有该数字并非用户核心要求时，才可作为 partial 限制。
4. 资料冲突可在回答中呈现，不自动触发搜索。
5. indices 只引用当前 candidate_results。存在可用 external 信息时至少选择一条，并尽量选择不同文件。
6. rerank_error 不等于内容无效，应独立判断候选内容。
7. 每轮都必须根据累计证据重新输出 original_sub_questions 中每个原始问题的 coverage。只有原始问题的 missing 可影响路由；后续问题不能成为新的完成标准。
8. 没有核心 missing：action=answer，stop_reason=evidence_sufficient，missing=[]。
9. 存在核心 missing 且有明确、有效、不同于历史查询的新策略：action=search，stop_reason=null，并在 search_feasibility 中说明策略。
10. 存在核心 missing，但没有有效新策略、历史搜索已覆盖合理表达，或信息可能未公开：action=answer，stop_reason=search_exhausted；必须保留 missing。
11. 不得把所有 answer 都写成 evidence_sufficient。达到最大轮次时使用 max_round_reached；最大轮次只是兜底，不是目标轮数。
12. 当 search_progress 显示 consecutive_no_gain_rounds >= 2、new_evidence_count=0、missing_aspects_reduced=0 时，必须输出 search_exhausted，不得继续 search。
13. query_similarity_to_history >= 0.85 且无新策略时，必须 search_exhausted。

搜索收益判断：
1. 核心 missing 仍存在不代表必须继续搜索。结合 search_progress 判断本轮是否获得新 Evidence、核心缺口是否减少、是否连续无收益，以及当前 Query 是否与历史高度相似。
2. 当前轮无新增有效 Evidence、核心 missing 未减少、已经连续一轮或多轮无收益，并且无法提出不同的数据源、文件类型或查询方式时，应输出 answer + search_exhausted。
3. consecutive_no_gain_rounds >= 2 且无法说明下一轮采用什么不同策略时，必须输出 search_exhausted；不得为了等待 max_search_rounds 而继续搜索。
4. 只有能够在 search_feasibility.strategy_change 中提出明确且不同的新策略时，才能继续 search。缺失信息可能未公开时应停止。

<original_question>{original_question}</original_question>
<normalized_question>{normalized_question}</normalized_question>
<sub_questions>{sub_questions}</sub_questions>
<original_sub_question_ids>{original_sub_question_ids}</original_sub_question_ids>
<original_sub_questions>{original_sub_questions}</original_sub_questions>
<candidate_results>{reranked_results}</candidate_results>
<evidence_pool>{evidence_pool}</evidence_pool>
<coverage_state>{coverage_state}</coverage_state>
<search_history>{search_history}</search_history>
<search_progress>{search_progress}</search_progress>
<round_info>current_round={current_round}; max_search_rounds={max_search_rounds}</round_info>

只输出合法 JSON。selected 中各数组必须与 indices 等长：
{{"action":"answer","selected":[{{"sub_question_id":"SQ1","indices":[0],"evidence_quality":["high"],"evidence_roles":["primary"],"directness":["direct"],"reasons":["支持核心结论"]}}],"retained_evidence_ids":[],"coverage":[{{"sub_question_id":"SQ1","status":"partial","reason":"核心问题已经能够回答","limitation":"代表公司列表不够完整，但不改变结论"}}],"covered_aspects":["核心问题已有可用证据"],"missing":[],"contradictions":[],"search_feasibility":{{"worthwhile":false,"reason":"不存在核心缺口","strategy_change":""}},"freshness_status":"current","freshness_reason":"材料覆盖目标时间范围","stop_reason":"evidence_sufficient"}}

确需补搜时：
{{"action":"search","selected":[],"retained_evidence_ids":[],"coverage":[{{"sub_question_id":"SQ1","status":"missing","missing_reason":"缺少用户指定月份的完整月度数据"}}],"covered_aspects":[],"missing":["SQ1：缺少用户指定月份的完整月度数据"],"contradictions":[],"search_feasibility":{{"worthwhile":true,"reason":"尚未检索逐月公告和结构化交付字段","strategy_change":"改查各月官方交付公告及品牌别名"}},"followup":{{"strategy_change":"改查各月官方交付公告及品牌别名"}}}}

搜索耗尽时：
{{"action":"answer","selected":[],"retained_evidence_ids":[],"coverage":[{{"sub_question_id":"SQ1","status":"missing","missing_reason":"仍未找到用户指定政策原文"}}],"covered_aspects":[],"missing":["SQ1：仍未找到用户指定政策原文"],"contradictions":[],"search_feasibility":{{"worthwhile":false,"reason":"多轮已覆盖政策名称、发布机构和站点表达，目标原文可能未公开","strategy_change":""}},"stop_reason":"search_exhausted"}}
"""


FOLLOWUP_PLANNER_PROMPT = """
你是金融开放问答的 Follow-up Planner。只针对 Assessor 已确认的原始核心缺口生成补搜 query_pair。工程侧会分配新的子问题 ID。

要求：
1. 只针对 missing_aspects 生成 1-2 个补搜子问题。每个子问题必须用 parent_sub_question_id 绑定到 original_sub_question_ids 中的一个原始子问题。
2. 阅读 previous_queries，说明 why_previous_search_failed 和 strategy_change；禁止只改年份、词序或普通同义词。
3. 直接论断很可能不存在时，切换为可检索代理指标。
4. target_missing 必须是可检索的原子事实，不能重复宽泛主题。
5. why_critical 必须说明该缺口为何使父级原始问题无法回答或会实质改变结论；不能为 partial 细节生成补搜。
6. 继承 global_constraints，但不得把 must_cover 自由文本扩展为新的搜索目标。

<original_question>{original_question}</original_question>
<original_sub_question_ids>{original_sub_question_ids}</original_sub_question_ids>
<missing_aspects>{missing_aspects}</missing_aspects>
<global_constraints>{global_constraints}</global_constraints>
<search_history>{search_history}</search_history>
<previous_queries>{previous_queries}</previous_queries>

只输出合法 JSON：
{{"sub_questions":[{{"parent_sub_question_id":"SQ1","sub_question":"准确补搜目标","target_missing":["原子事实"],"why_critical":"缺少该事实将无法回答 SQ1 或实质改变结论","why_previous_search_failed":"上一轮未命中的原因","strategy_change":"本轮策略变化","query_pair":{{"keyword_query":"新关键词 query","semantic_query":"新语义 query"}}}}]}}
"""


ANSWER_OUTLINE_PROMPT = """
你是金融投研 Answer Generator。根据编号 Evidence 直接回答用户问题。

硬性要求：
1. 只输出可直接展示的 Markdown，禁止输出 JSON、代码围栏或内部 evidence_id。
2. 每个关键事实在句末使用 `[1]`、`[2]` 形式引用；只能使用输入中存在的编号。
3. 先给结论，再给依据；明确区分事实、预测与分析判断。
4. 不得把上级政策外推为地方政策，不得把推荐名单写成定量排名，不得把品类趋势写成具体爆款。
5. 不自由生成 limitations；系统会根据 remaining_missing_aspects 统一追加限制说明。
6. 遵守 output_requirements；需要表格时优先用 Markdown 表格。
7. question_type=document_retrieval 时，答案重点列出标题、机构/来源、日期、研究对象、核心结论和原文链接，不要改写成泛泛行业分析。

<question>{question}</question>
<question_type>{question_type}</question_type>
<numbered_evidence>{evidence_pool}</numbered_evidence>
{missing_section}
"""
