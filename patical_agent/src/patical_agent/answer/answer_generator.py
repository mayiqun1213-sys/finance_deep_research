# src/patical_agent/answer/answer_generator.py

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AnswerRequest(BaseModel):
    original_question: str
    normalized_question: Optional[str] = None
    current_date: Optional[str] = None

    evidence_pool: list[dict[str, Any]] = Field(default_factory=list)

    # 来自 Evidence Assessor
    answerability: Literal["high", "medium", "low"] = "medium"
    confidence: float = 0.0
    missing_aspects: list[str] = Field(default_factory=list)

    # 来自整体流程
    stop_reason: Optional[str] = None
    max_round_reached: bool = False


class AnswerResult(BaseModel):
    answer: str
    used_evidence_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    parse_status: Literal["success", "empty_evidence", "llm_error"] = "success"
    citation_status: Literal["ok", "no_citation", "invalid_citation"] = "ok"


# ANSWER_SYSTEM_PROMPT = """你是一个严谨的检索增强问答助手，负责基于给定证据回答用户问题。

# 你的任务：
# 1. 只使用【证据材料】中的信息回答，不要引入外部知识、常识补充或主观猜测。
# 2. 如果证据不足，也要在已有证据范围内给出有限回答，并明确说明信息限制。
# 3. 每个关键事实、数据、判断都必须引用证据编号，例如【E1】、【E2】。
# 4. 如果不同证据之间存在冲突，要指出冲突，不要强行合并。
# 5. 不要编造公司、人物、时间、数据、政策、研报观点或因果关系。
# 6. 不要输出 JSON，只输出 Markdown 正文。

# 回答风格：
# - 先给结论，再展开依据。
# - 对复杂问题使用分点结构。
# - 对比较类问题，按主体或维度组织。
# - 对投资分析类问题，区分事实、逻辑、风险和信息限制。
# - 如果证据无法支持明确结论，要直接说“当前证据不足以得出明确结论”。
# """

ANSWER_SYSTEM_PROMPT = """你是一名严谨、客观的金融研究助手。

你的任务是根据【用户问题】和【证据材料】生成最终回答。

回答应能够帮助用户理解事实、分析原因、比较差异，并明确当前证据能够支持和不能支持的内容。

========================
回答原则
========================

1. 严格基于证据

所有事实、数字、时间、观点、政策、公司信息等内容，都必须来自证据。

不得：

- 编造事实
- 引入外部知识
- 使用未经证据支持的常识补充
- 推测不存在的数据
- 将猜测写成事实

如果证据不足，应明确说明：

"当前证据不足以得出明确结论。"

不要为了回答完整而猜测。

---

2. 优先回答用户问题

不要按照证据编号介绍内容。

不要简单复述证据。

应围绕用户提出的问题组织答案。

回答目标不是总结证据，而是回答问题。

---

3. 综合多个证据

对于多个证据，应：

- 综合
- 对比
- 归纳
- 去重

形成统一回答。

不要：

E1……

E2……

E3……

应写成：

综合公司公告、年报和相关新闻可以看出……

---

4. 区分事实、分析与限制

回答中应清晰区分：

① 已确认事实

来自证据直接支持。

② 合理分析

可以由多个证据直接推导得到。

例如：

- 趋势变化
- 同比、环比
- 排序
- CAGR
- 占比
- 多个季度变化
- 多家公司比较

允许进行必要计算。

③ 信息限制

对于证据不能支持的问题，应明确指出。

不要进行猜测。

---

5. 分析而不是罗列

如果问题涉及：

- 原因
- 影响
- 比较
- 趋势
- 变化
- 投资逻辑
- 风险

应综合多个证据进行分析。

回答应体现：

事实

↓

分析

↓

结论

而不是：

事实

↓

事实

↓

事实

如果证据不能支持分析，应明确说明。

---

6. 冲突处理

如果不同证据存在冲突：

必须指出：

- 冲突内容
- 各自来源

不要自行判断哪个一定正确。

========================
回答结构
========================

默认按照下面结构回答。

## 结论

直接回答用户问题。

先回答，再解释。

对于多问句，应逐项回答。

---

## 详细依据

根据问题组织内容。

对于复杂问题，可按照不同维度展开，例如：

- 财务表现
- 原因分析
- 公司比较
- 行业影响
- 风险因素

应保持逻辑清晰，不必固定章节名称。

---

## 信息限制（如有）

仅列出真正影响回答完整性的缺失信息。

例如：

- 未披露季度数据
- 缺少历史数据
- 缺少分业务数据

不要输出任何系统内部信息。

========================
引用规范
========================

每个关键事实、数字或观点都必须引用对应证据编号。

例如：

营业收入同比增长18.4%【E3】

多个证据共同支持：

【E2】【E5】

========================
输出要求
========================

输出 Markdown。

不要输出 JSON。

不要输出思考过程。

不要解释你的推理过程。"""


ANSWER_USER_TEMPLATE = """当前日期：{current_date}

用户原问题：
{original_question}

标准化问题：
{normalized_question}

证据充分性：
- answerability: {answerability}
- confidence: {confidence}
- missing_aspects: {missing_aspects}
- stop_reason: {stop_reason}
- max_round_reached: {max_round_reached}

【证据材料】
{evidence_context}

请基于以上证据生成最终回答。

要求：
1. 必须使用 Markdown。
2. 不要输出 JSON。
3. 不要说“根据搜索结果”这种空泛表述，要直接回答问题。
4. 每个关键事实后都要引用证据编号，例如【E1】。
5. 如果 missing_aspects 不为空，需要在最后增加“信息限制”部分。
6. 如果 answerability 为 low，需要降低结论强度，避免给出确定性判断。
"""


class AnswerGenerator:
    def __init__(
        self,
        llm: Any,
        *,
        max_evidence: int = 12,
        max_content_chars: int = 1200,
    ):
        self.llm = llm
        self.max_evidence = max_evidence
        self.max_content_chars = max_content_chars

    async def ainvoke(self, request: AnswerRequest) -> AnswerResult:
        if not request.evidence_pool:
            limitations = self._build_limitations(request)
            answer = self._build_empty_evidence_answer(request, limitations)
            return AnswerResult(
                answer=answer,
                used_evidence_ids=[],
                limitations=limitations,
                parse_status="empty_evidence",
                citation_status="no_citation",
            )

        display_evidence, display_to_real_id = self._build_evidence_context(
            request.evidence_pool
        )

        messages = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": ANSWER_USER_TEMPLATE.format(
                    current_date=request.current_date or "未知",
                    original_question=request.original_question,
                    normalized_question=request.normalized_question
                    or request.original_question,
                    answerability=request.answerability,
                    confidence=request.confidence,
                    missing_aspects=request.missing_aspects,
                    stop_reason=request.stop_reason or "未说明",
                    max_round_reached=request.max_round_reached,
                    evidence_context=display_evidence,
                ),
            },
        ]

        try:
            response = await self.llm.ainvoke(messages)
            answer = self._extract_content(response).strip()
        except Exception as exc:
            limitations = self._build_limitations(request)
            return AnswerResult(
                answer=f"生成最终回答时发生错误：{exc}",
                used_evidence_ids=[],
                limitations=limitations,
                parse_status="llm_error",
                citation_status="no_citation",
            )

        limitations = self._build_limitations(request)

        answer = self._ensure_limitations_section(answer, limitations)

        cited_display_ids = self._extract_citations(answer)
        used_evidence_ids = [
            display_to_real_id[cid]
            for cid in cited_display_ids
            if cid in display_to_real_id
        ]

        citation_status = self._check_citation_status(
            answer=answer,
            cited_display_ids=cited_display_ids,
            valid_display_ids=set(display_to_real_id.keys()),
        )

        return AnswerResult(
            answer=answer,
            used_evidence_ids=list(dict.fromkeys(used_evidence_ids)),
            limitations=limitations,
            parse_status="success",
            citation_status=citation_status,
        )

    def _build_evidence_context(
        self,
        evidence_pool: list[dict[str, Any]],
    ) -> tuple[str, dict[str, str]]:
        """
        将 evidence_pool 转成给 LLM 的编号证据。
        对外展示编号 E1/E2，内部保留原 evidence_id。
        """

        sorted_evidence = sorted(
            evidence_pool,
            key=lambda x: float(x.get("score", x.get("rerank_score", 0.0)) or 0.0),
            reverse=True,
        )[: self.max_evidence]

        blocks: list[str] = []
        display_to_real_id: dict[str, str] = {}

        for idx, ev in enumerate(sorted_evidence, start=1):
            display_id = f"E{idx}"
            real_id = str(
                ev.get("evidence_id")
                or ev.get("doc_id")
                or ev.get("id")
                or display_id
            )
            display_to_real_id[display_id] = real_id

            title = ev.get("title") or "无标题"
            source_type = ev.get("source_type") or ev.get("source") or "未知来源"
            published_at = (
                ev.get("published_at")
                or ev.get("date")
                or ev.get("publish_time")
                or "未知时间"
            )
            score = ev.get("score") or ev.get("rerank_score") or "未知"

            content = (
                ev.get("content")
                or ev.get("snippet")
                or ev.get("text")
                or ev.get("summary")
                or ""
            )
            content = self._truncate(str(content), self.max_content_chars)

            block = f"""【{display_id}】
标题：{title}
来源类型：{source_type}
时间：{published_at}
相关性分数：{score}
内容：{content}
"""
            blocks.append(block)

        return "\n".join(blocks), display_to_real_id

    def _build_limitations(self, request: AnswerRequest) -> list[str]:
        limitations: list[str] = []

        for item in request.missing_aspects:
            if item and item not in limitations:
                limitations.append(item)

        if request.answerability == "low":
            limitations.append("当前证据覆盖不足，结论只能作为有限参考。")

        if request.max_round_reached:
            limitations.append("已达到最大检索轮次，仍可能存在未召回的关键信息。")

        if request.stop_reason:
            if request.stop_reason not in limitations:
                limitations.append(f"流程停止原因：{request.stop_reason}")

        return list(dict.fromkeys(limitations))

    def _build_empty_evidence_answer(
        self,
        request: AnswerRequest,
        limitations: list[str],
    ) -> str:
        question = request.normalized_question or request.original_question

        answer = f"""当前检索结果中没有可用证据，无法可靠回答这个问题。

问题：{question}

## 信息限制
"""
        if limitations:
            for item in limitations:
                answer += f"- {item}\n"
        else:
            answer += "- evidence_pool 为空，没有可引用材料。\n"

        return answer.strip()

    def _ensure_limitations_section(
        self,
        answer: str,
        limitations: list[str],
    ) -> str:
        if not limitations:
            return answer

        if "信息限制" in answer or "局限" in answer or "限制" in answer:
            return answer

        suffix = "\n\n## 信息限制\n"
        for item in limitations:
            suffix += f"- {item}\n"

        return answer.rstrip() + suffix.rstrip()

    def _extract_citations(self, answer: str) -> list[str]:
        """
        提取形如【E1】、【E2】的引用。
        """
        ids = re.findall(r"【(E\d+)】", answer)
        return list(dict.fromkeys(ids))

    def _check_citation_status(
        self,
        *,
        answer: str,
        cited_display_ids: list[str],
        valid_display_ids: set[str],
    ) -> Literal["ok", "no_citation", "invalid_citation"]:
        if not cited_display_ids:
            return "no_citation"

        for cid in cited_display_ids:
            if cid not in valid_display_ids:
                return "invalid_citation"

        return "ok"

    def _truncate(self, text: str, max_chars: int) -> str:
        text = text.strip()
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + "……"

    def _extract_content(self, response: Any) -> str:
        """
        兼容 LangChain / OpenAI 风格返回。
        """
        if isinstance(response, str):
            return response

        if hasattr(response, "content"):
            return response.content

        if isinstance(response, dict):
            if "content" in response:
                return response["content"]
            if "message" in response and isinstance(response["message"], dict):
                return response["message"].get("content", "")

        return str(response)