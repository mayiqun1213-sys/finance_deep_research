"""Tests for the Initial Planner node."""

import json
import pytest
from unittest.mock import MagicMock, patch

from patical_agent.planner.models import InitialPlannerOutput, SubQuestion
from patical_agent.planner.initial_planner import (
    InitialPlanner,
    InitialPlannerConfig,
    build_fallback_output,
    build_initial_planner_node,
    parse_json_with_fallback,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_client():
    """Create a mock OpenAI-compatible client."""
    client = MagicMock()
    return client


@pytest.fixture
def planner(mock_client):
    """Create an InitialPlanner with a mock client."""
    config = InitialPlannerConfig(
        model="deepseek-v4-flash",
        max_tokens=4000,
        temperature=0.1,
        max_retries=1,
    )
    return InitialPlanner(client=mock_client, config=config)


def _set_mock_response(mock_client, content: str):
    """Set the mock client to return a specific response."""
    mock_client.chat.completions.create.return_value.choices = [
        MagicMock(message=MagicMock(content=content))
    ]


def _set_mock_error(mock_client, exception: Exception):
    """Set the mock client to raise an exception."""
    mock_client.chat.completions.create.side_effect = exception


# ---------------------------------------------------------------------------
# JSON parsing tests
# ---------------------------------------------------------------------------

class TestParseJsonWithFallback:
    """Test JSON parsing with fallback."""

    def test_valid_json(self):
        result = parse_json_with_fallback('{"sub_questions": []}')
        assert result == {"sub_questions": []}

    def test_json_with_markdown_fence(self):
        text = '''```json
{"sub_questions": [{"sub_question_id": "SQ1", "question": "test"}]}
```'''
        result = parse_json_with_fallback(text)
        assert len(result["sub_questions"]) == 1

    def test_json_with_plain_fence(self):
        text = '''```
{"sub_questions": [{"sub_question_id": "SQ1", "question": "test"}]}
```'''
        result = parse_json_with_fallback(text)
        assert len(result["sub_questions"]) == 1

    def test_invalid_json_with_fallback(self):
        result = parse_json_with_fallback(
            "not json at all",
            fallback={"sub_questions": []}
        )
        assert result == {"sub_questions": []}

    def test_invalid_json_no_fallback(self):
        result = parse_json_with_fallback("not json at all")
        assert result == {"sub_questions": []}


# ---------------------------------------------------------------------------
# Fallback tests
# ---------------------------------------------------------------------------

class TestBuildFallbackOutput:
    """Test fallback output generation."""

    def test_fallback_wraps_original_question(self):
        output = build_fallback_output("什么是钨矿配额？")
        assert len(output.sub_questions) == 1
        sq = output.sub_questions[0]
        assert sq.sub_question_id == "SQ1"
        assert sq.question == "什么是钨矿配额？"
        assert sq.keyword_query == "什么是钨矿配额？"
        assert sq.semantic_query == "什么是钨矿配额？"

    def test_fallback_validates(self):
        output = build_fallback_output("test")
        assert output.validate_continuity()
        assert output.validate_non_empty_queries()


# ---------------------------------------------------------------------------
# Acceptance criteria tests
# ---------------------------------------------------------------------------

class TestSingleEntitySingleFact:
    """AC1: 单主体、单事实问题，只生成一个子问题"""

    def test_simple_fact_question(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "贵州茅台2025年的营业收入是多少？",
                    "keyword_query": "贵州茅台 2025年 营业收入",
                    "semantic_query": "贵州茅台2025年实现的营业收入是多少？"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("贵州茅台2025年的营业收入是多少？")
        assert len(result.sub_questions) == 1
        assert result.sub_questions[0].sub_question_id == "SQ1"
        assert "贵州茅台" in result.sub_questions[0].question
        assert "2025" in result.sub_questions[0].keyword_query


class TestSingleEntityMultiDimension:
    """AC2: 单主体、多维度问题，进行最小必要拆解"""

    def test_multi_dimension_decomposition(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "宁德时代在欧洲有哪些产能布局和主要项目？",
                    "keyword_query": "宁德时代 欧洲 产能 项目 布局",
                    "semantic_query": "宁德时代在欧洲市场有哪些产能布局和主要项目？"
                },
                {
                    "sub_question_id": "SQ2",
                    "question": "宁德时代在欧洲市场有哪些主要客户和合作伙伴？",
                    "keyword_query": "宁德时代 欧洲 客户 合作伙伴",
                    "semantic_query": "宁德时代在欧洲市场有哪些主要客户和合作伙伴？"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("宁德时代在欧洲的产能布局和客户情况如何？")
        assert len(result.sub_questions) == 2
        assert result.validate_continuity()
        # Each sub-question should be independently searchable
        for sq in result.sub_questions:
            assert "宁德时代" in sq.question
            assert "宁德时代" in sq.semantic_query


class TestMultiEntityComparison:
    """AC3: 多主体比较问题，分别拆解主体信息和对比任务"""

    def test_comparison_decomposition(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "宁德时代在欧洲市场的产能、产品和客户布局是什么？",
                    "keyword_query": "宁德时代 欧洲市场 产能 产品 客户",
                    "semantic_query": "宁德时代在欧洲市场有哪些产能项目、主要产品和核心客户布局？"
                },
                {
                    "sub_question_id": "SQ2",
                    "question": "比亚迪在欧洲市场的产能、产品和渠道布局是什么？",
                    "keyword_query": "比亚迪 欧洲市场 产能 产品 渠道",
                    "semantic_query": "比亚迪在欧洲市场有哪些产能项目、主要车型产品和销售渠道布局？"
                },
                {
                    "sub_question_id": "SQ3",
                    "question": "宁德时代和比亚迪在欧洲市场的竞争差异是什么？",
                    "keyword_query": "宁德时代 比亚迪 欧洲 竞争 对比",
                    "semantic_query": "宁德时代和比亚迪在欧洲市场的业务重合点、竞争关系和差异化优势分别是什么？"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("分析宁德时代和比亚迪在欧洲市场的竞争格局")
        assert len(result.sub_questions) == 3
        assert result.validate_continuity()


class TestRelativeTime:
    """AC4: 带相对时间的问题"""

    def test_relative_time_handling(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "2026年钨矿开采总量控制指标是多少？",
                    "keyword_query": "钨矿 2026年 开采总量 控制指标",
                    "semantic_query": "2026年钨矿的开采总量控制指标是多少？"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("今年钨矿的配额是多少？", current_date="2026-06-25")
        assert len(result.sub_questions) == 1
        # Should understand "今年" means 2026
        sq = result.sub_questions[0]
        assert "2026" in sq.question or "今年" in sq.question


class TestSearchScopeTerms:
    """AC5: 带研报、公告、新闻等搜索范围的问题"""

    def test_scope_not_in_queries(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "新能源汽车行业近期的发展情况和市场观点是什么？",
                    "keyword_query": "新能源汽车 行业发展 市场观点",
                    "semantic_query": "新能源汽车行业近期的发展趋势、市场变化和机构观点是什么？"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("搜索新能源汽车相关的研报和会议纪要")
        assert len(result.sub_questions) == 1
        sq = result.sub_questions[0]
        # keyword_query should NOT contain "研报" or "会议纪要"
        assert "研报" not in sq.keyword_query
        assert "会议纪要" not in sq.keyword_query
        assert "研报" not in sq.semantic_query
        assert "会议纪要" not in sq.semantic_query


class TestCompoundActions:
    """AC6: 带"查询并总结""搜索后分析"等复合动作的问题"""

    def test_extract_searchable_facts(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "宁德时代在欧洲有哪些产能布局和主要项目？",
                    "keyword_query": "宁德时代 欧洲 产能 项目 布局",
                    "semantic_query": "宁德时代在欧洲市场有哪些产能布局和主要项目？"
                },
                {
                    "sub_question_id": "SQ2",
                    "question": "宁德时代在欧洲市场的竞争优势有哪些？",
                    "keyword_query": "宁德时代 欧洲 竞争优势 技术 客户",
                    "semantic_query": "宁德时代在欧洲市场相比竞争对手有哪些技术和客户优势？"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("查询宁德时代在欧洲的产能布局，然后分析其竞争优势")
        assert len(result.sub_questions) >= 1
        # Should have extracted searchable facts, not "分析竞争优势" as a vague task
        for sq in result.sub_questions:
            assert "查询" not in sq.question.lower()
            assert "分析" not in sq.keyword_query


class TestProfessionalAbbreviations:
    """AC7: 专业缩写问题"""

    def test_abbreviation_expansion(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "贵州茅台2025年的净资产收益率ROE是多少？",
                    "keyword_query": "贵州茅台 2025年 净资产收益率 ROE",
                    "semantic_query": "贵州茅台2025年的净资产收益率ROE是多少？"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("贵州茅台2025年的ROE是多少？")
        assert len(result.sub_questions) == 1
        sq = result.sub_questions[0]
        # Should expand ROE to 净资产收益率
        assert "净资产收益率" in sq.question or "ROE" in sq.question


class TestInvalidJsonRetry:
    """AC8: 模型输出非法 JSON 时的重试"""

    def test_retry_on_invalid_json(self, planner, mock_client):
        # First call: invalid JSON
        # Second call: valid JSON
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(
                content="这不是合法的 JSON 输出"
            ))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "测试问题",
                            "keyword_query": "测试 关键词",
                            "semantic_query": "这是一个测试问题？"
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]

        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        # Should have been called twice (first failed, second succeeded)
        assert mock_client.chat.completions.create.call_count == 2

    def test_retry_on_missing_key(self, planner, mock_client):
        # First call: JSON without sub_questions key
        # Second call: valid JSON
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(
                content='{"wrong_key": []}'
            ))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "测试问题",
                            "keyword_query": "测试 关键词",
                            "semantic_query": "这是一个测试问题？"
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]

        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert mock_client.chat.completions.create.call_count == 2


class TestModelCallFailure:
    """AC9: 模型调用失败时的兜底"""

    def test_fallback_on_network_error(self, planner, mock_client):
        _set_mock_error(mock_client, ConnectionError("Network timeout"))

        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        sq = result.sub_questions[0]
        assert sq.sub_question_id == "SQ1"
        assert sq.question == "测试问题"

    def test_fallback_after_all_retries(self, planner, mock_client):
        # All retries fail
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(
                content="garbage"
            ))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content="still garbage"
            ))]),
        ]

        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert mock_client.chat.completions.create.call_count == 2


class TestNoLeakedContent:
    """AC10: 确保输出中不存在回答、证据或思维链内容"""

    def test_no_answer_in_output(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "宁德时代2025年的营业收入是多少？",
                    "keyword_query": "宁德时代 2025年 营业收入",
                    "semantic_query": "宁德时代2025年的营业收入是多少？"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("宁德时代2025年的营业收入是多少？")
        output_dict = result.model_dump()

        # The output should not contain answer-like fields
        assert "answer" not in output_dict
        assert "reasoning" not in output_dict
        assert "evidence" not in output_dict
        assert "analysis" not in output_dict

        # Each sub_question should not contain these fields
        for sq in result.sub_questions:
            sq_dict = sq.model_dump()
            assert "answer" not in sq_dict
            assert "agent" not in sq_dict
            assert "tool_name" not in sq_dict
            assert "reasoning" not in sq_dict


# ---------------------------------------------------------------------------
# Additional model validation tests
# ---------------------------------------------------------------------------

class TestModels:
    """Test Pydantic model validation."""

    def test_sub_question_required_fields(self):
        with pytest.raises(Exception):
            SubQuestion()  # Missing all required fields

    def test_initial_planner_output_min_length(self):
        with pytest.raises(Exception):
            InitialPlannerOutput(sub_questions=[])  # Empty list

    def test_validate_continuity(self):
        output = InitialPlannerOutput(sub_questions=[
            SubQuestion(
                sub_question_id="SQ1",
                question="q1",
                keyword_query="k1",
                semantic_query="s1"
            ),
            SubQuestion(
                sub_question_id="SQ2",
                question="q2",
                keyword_query="k2",
                semantic_query="s2"
            ),
        ])
        assert output.validate_continuity()

    def test_validate_continuity_gap(self):
        output = InitialPlannerOutput(sub_questions=[
            SubQuestion(
                sub_question_id="SQ1",
                question="q1",
                keyword_query="k1",
                semantic_query="s1"
            ),
            SubQuestion(
                sub_question_id="SQ3",  # Skip SQ2
                question="q3",
                keyword_query="k3",
                semantic_query="s3"
            ),
        ])
        assert not output.validate_continuity()

    def test_validate_non_empty_queries(self):
        output = InitialPlannerOutput(sub_questions=[
            SubQuestion(
                sub_question_id="SQ1",
                question="test",
                keyword_query="test",
                semantic_query="test"
            ),
        ])
        assert output.validate_non_empty_queries()

    def test_validate_empty_queries(self):
        # min_length=1 prevents empty strings, but whitespace-only strings pass
        # Pydantic validation. validate_non_empty_queries catches these.
        output = InitialPlannerOutput(sub_questions=[
            SubQuestion(
                sub_question_id="SQ1",
                question="   ",  # whitespace-only
                keyword_query="test",
                semantic_query="test"
            ),
        ])
        assert not output.validate_non_empty_queries()


# ---------------------------------------------------------------------------
# Auto-fix / continuity repair tests
# ---------------------------------------------------------------------------

class TestAutoFix:
    """Test automatic repair of sub_question_id continuity."""

    def test_auto_renumber_on_gap(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "q1",
                    "keyword_query": "k1",
                    "semantic_query": "s1"
                },
                {
                    "sub_question_id": "SQ5",  # Gap!
                    "question": "q2",
                    "keyword_query": "k2",
                    "semantic_query": "s2"
                }
            ]
        }, ensure_ascii=False))

        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 2
        assert result.validate_continuity()
        assert result.sub_questions[0].sub_question_id == "SQ1"
        assert result.sub_questions[1].sub_question_id == "SQ2"


# ---------------------------------------------------------------------------
# Empty input validation
# ---------------------------------------------------------------------------

class TestEmptyInput:
    """Test handling of empty input."""

    def test_empty_question_raises(self, planner, mock_client):
        with pytest.raises(ValueError, match="must not be empty"):
            planner.plan("")

    def test_whitespace_question_raises(self, planner, mock_client):
        with pytest.raises(ValueError, match="must not be empty"):
            planner.plan("   ")


# ---------------------------------------------------------------------------
# LangGraph node function tests
# ---------------------------------------------------------------------------

class TestLangGraphNode:
    """Test the LangGraph node function builder."""

    @pytest.mark.asyncio
    async def test_node_function(self, planner, mock_client):
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "测试问题",
                    "keyword_query": "测试 关键词",
                    "semantic_query": "这是一个测试问题？"
                }
            ]
        }, ensure_ascii=False))

        node_fn = build_initial_planner_node(planner)
        state = {
            "original_question": "测试问题",
            "current_date": "2026-06-25",
        }

        result = await node_fn(state)
        assert "sub_questions" in result
        assert len(result["sub_questions"]) == 1
        assert result["sub_questions"][0]["sub_question_id"] == "SQ1"

    @pytest.mark.asyncio
    async def test_node_function_missing_question(self, planner, mock_client):
        node_fn = build_initial_planner_node(planner)
        state = {}

        with pytest.raises(ValueError, match="original_question"):
            await node_fn(state)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig:
    """Test InitialPlannerConfig."""

    def test_default_config(self):
        config = InitialPlannerConfig()
        # Defaults are read from env vars or fallback values
        assert config.max_tokens == 4000
        assert config.temperature == 0.1
        assert config.max_retries == 1
        assert config.response_format == {"type": "json_object"}

    def test_custom_config(self):
        config = InitialPlannerConfig(
            model="gpt-4",
            temperature=0.2,
            max_retries=3,
            response_format=None,  # Disable response_format
        )
        assert config.model == "gpt-4"
        assert config.temperature == 0.2
        assert config.max_retries == 3
        assert config.response_format is None

    def test_response_format_default(self):
        config = InitialPlannerConfig()
        assert config.response_format == {"type": "json_object"}


# ---------------------------------------------------------------------------
# Scenario 8: Invalid structured output edge cases
# ---------------------------------------------------------------------------

class TestInvalidStructuredOutput:
    """AC8: 模型返回非法结构化输出时的处理"""

    def test_empty_sub_questions_retry_then_fallback(self, planner, mock_client):
        """Empty sub_questions list triggers retry, then fallback."""
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(
                content='{"sub_questions": []}'
            ))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content='{"sub_questions": []}'
            ))]),
        ]
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert result.sub_questions[0].sub_question_id == "SQ1"
        assert mock_client.chat.completions.create.call_count == 2

    def test_missing_fields_retry(self, planner, mock_client):
        """Missing required fields triggers retry."""
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "test",
                            # missing keyword_query and semantic_query
                        }
                    ]
                })
            ))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "test",
                            "keyword_query": "test kw",
                            "semantic_query": "test semantic?",
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert mock_client.chat.completions.create.call_count == 2

    def test_whitespace_only_strings_fails(self, planner, mock_client):
        """Whitespace-only query strings fail validation."""
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "   ",
                            "keyword_query": "   ",
                            "semantic_query": "   ",
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "valid question",
                            "keyword_query": "valid kw",
                            "semantic_query": "valid semantic?",
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]
        # First call fails validate_non_empty_queries, retry succeeds
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert mock_client.chat.completions.create.call_count == 2

    def test_extra_fields_silently_ignored(self, planner, mock_client):
        """Extra fields in LLM output are silently ignored."""
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "test",
                    "keyword_query": "test kw",
                    "semantic_query": "test semantic?",
                    "reasoning": "This should be ignored",
                    "agent": "planner",
                }
            ],
            "analysis": "This top-level field should be ignored",
            "answer": "This should not appear",
        }, ensure_ascii=False))

        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        sq_dict = result.sub_questions[0].model_dump()
        assert "reasoning" not in sq_dict
        assert "agent" not in sq_dict
        output_dict = result.model_dump()
        assert "analysis" not in output_dict
        assert "answer" not in output_dict

    def test_duplicate_sub_questions_not_rejected(self, planner, mock_client):
        """Duplicate sub_questions are not rejected by validation (only IDs matter)."""
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "same question",
                    "keyword_query": "same kw",
                    "semantic_query": "same semantic?",
                },
                {
                    "sub_question_id": "SQ2",
                    "question": "same question",
                    "keyword_query": "same kw",
                    "semantic_query": "same semantic?",
                },
            ]
        }, ensure_ascii=False))

        result = planner.plan("测试问题")
        # Duplicate content is not rejected — that's a prompt-level concern
        assert len(result.sub_questions) == 2
        assert result.validate_continuity()

    def test_non_list_sub_questions_retry(self, planner, mock_client):
        """sub_questions that is not a list triggers retry."""
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(
                content='{"sub_questions": "not a list"}'
            ))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "test",
                            "keyword_query": "test kw",
                            "semantic_query": "test semantic?",
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert mock_client.chat.completions.create.call_count == 2

    def test_non_dict_sub_question_item_retry(self, planner, mock_client):
        """Non-dict sub_question item triggers retry."""
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(
                content='{"sub_questions": ["not a dict"]}'
            ))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "test",
                            "keyword_query": "test kw",
                            "semantic_query": "test semantic?",
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert mock_client.chat.completions.create.call_count == 2


# ---------------------------------------------------------------------------
# Scenario 9: Model request exceptions
# ---------------------------------------------------------------------------

class TestModelRequestExceptions:
    """AC9: 模型请求异常时的处理"""

    def test_timeout_error_triggers_fallback(self, planner, mock_client):
        """Timeout error triggers fallback."""
        import requests
        _set_mock_error(mock_client, requests.exceptions.Timeout("Request timed out"))

        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert result.sub_questions[0].sub_question_id == "SQ1"
        assert result.sub_questions[0].question == "测试问题"

    def test_api_500_error_triggers_fallback(self, planner, mock_client):
        """API 500 error triggers fallback."""
        mock_client.chat.completions.create.side_effect = Exception("API returned 500 Internal Server Error")

        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert result.sub_questions[0].sub_question_id == "SQ1"

    def test_none_content_retry(self, planner, mock_client):
        """None content from LLM triggers retry (empty string fails JSON parse)."""
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content=None))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "test",
                            "keyword_query": "test kw",
                            "semantic_query": "test semantic?",
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert mock_client.chat.completions.create.call_count == 2

    def test_empty_string_content_retry(self, planner, mock_client):
        """Empty string content triggers retry."""
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content=""))]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "test",
                            "keyword_query": "test kw",
                            "semantic_query": "test semantic?",
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert mock_client.chat.completions.create.call_count == 2

    def test_no_choices_retry(self, planner, mock_client):
        """Empty choices list triggers retry."""
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[]),
            MagicMock(choices=[MagicMock(message=MagicMock(
                content=json.dumps({
                    "sub_questions": [
                        {
                            "sub_question_id": "SQ1",
                            "question": "test",
                            "keyword_query": "test kw",
                            "semantic_query": "test semantic?",
                        }
                    ]
                }, ensure_ascii=False)
            ))]),
        ]
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1

    def test_max_retries_all_fail_then_fallback(self, planner, mock_client):
        """All retries fail -> fallback output."""
        _set_mock_error(mock_client, ConnectionError("Network unreachable"))
        result = planner.plan("测试问题")
        assert len(result.sub_questions) == 1
        assert result.sub_questions[0].question == "测试问题"


# ---------------------------------------------------------------------------
# response_format tests
# ---------------------------------------------------------------------------

class TestResponseFormat:
    """Test that response_format is properly passed to the LLM API."""

    def test_response_format_passed_to_api(self, planner, mock_client):
        """response_format is passed to the LLM API call."""
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "test",
                    "keyword_query": "test kw",
                    "semantic_query": "test semantic?",
                }
            ]
        }, ensure_ascii=False))

        planner.plan("测试问题")
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "response_format" in call_kwargs
        assert call_kwargs["response_format"] == {"type": "json_object"}

    def test_response_format_none_not_passed(self, planner, mock_client):
        """When response_format is None, it is not passed to the API."""
        planner.config.response_format = None
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "test",
                    "keyword_query": "test kw",
                    "semantic_query": "test semantic?",
                }
            ]
        }, ensure_ascii=False))

        planner.plan("测试问题")
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "response_format" not in call_kwargs


# ---------------------------------------------------------------------------
# ID renumbering edge cases
# ---------------------------------------------------------------------------

class TestIdRenumbering:
    """Test sub_question_id renumbering edge cases."""

    def test_non_standard_ids_renumbered(self, planner, mock_client):
        """Non-standard IDs like 'q1', 'q2' are renumbered to SQ1, SQ2."""
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "q1",
                    "question": "q1",
                    "keyword_query": "k1",
                    "semantic_query": "s1",
                },
                {
                    "sub_question_id": "q2",
                    "question": "q2",
                    "keyword_query": "k2",
                    "semantic_query": "s2",
                },
            ]
        }, ensure_ascii=False))

        result = planner.plan("测试问题")
        assert result.sub_questions[0].sub_question_id == "SQ1"
        assert result.sub_questions[1].sub_question_id == "SQ2"
        assert result.validate_continuity()

    def test_reverse_order_ids_renumbered(self, planner, mock_client):
        """Reverse order IDs are renumbered to sequential."""
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ3",
                    "question": "q1",
                    "keyword_query": "k1",
                    "semantic_query": "s1",
                },
                {
                    "sub_question_id": "SQ1",
                    "question": "q2",
                    "keyword_query": "k2",
                    "semantic_query": "s2",
                },
            ]
        }, ensure_ascii=False))

        result = planner.plan("测试问题")
        assert result.sub_questions[0].sub_question_id == "SQ1"
        assert result.sub_questions[1].sub_question_id == "SQ2"
        assert result.validate_continuity()

    def test_duplicate_ids_renumbered(self, planner, mock_client):
        """Duplicate IDs are renumbered."""
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "q1",
                    "keyword_query": "k1",
                    "semantic_query": "s1",
                },
                {
                    "sub_question_id": "SQ1",
                    "question": "q2",
                    "keyword_query": "k2",
                    "semantic_query": "s2",
                },
            ]
        }, ensure_ascii=False))

        result = planner.plan("测试问题")
        assert result.sub_questions[0].sub_question_id == "SQ1"
        assert result.sub_questions[1].sub_question_id == "SQ2"
        assert result.validate_continuity()


# ---------------------------------------------------------------------------
# Async aplan tests
# ---------------------------------------------------------------------------

class TestAsyncPlan:
    """Test async plan() method."""

    @pytest.mark.asyncio
    async def test_aplan_basic(self, planner, mock_client):
        """Async plan works correctly."""
        _set_mock_response(mock_client, json.dumps({
            "sub_questions": [
                {
                    "sub_question_id": "SQ1",
                    "question": "test",
                    "keyword_query": "test kw",
                    "semantic_query": "test semantic?",
                }
            ]
        }, ensure_ascii=False))

        result = await planner.aplan("测试问题")
        assert len(result.sub_questions) == 1
        assert result.sub_questions[0].sub_question_id == "SQ1"

    @pytest.mark.asyncio
    async def test_aplan_fallback(self, planner, mock_client):
        """Async plan falls back on error."""
        _set_mock_error(mock_client, ConnectionError("Network error"))

        result = await planner.aplan("测试问题")
        assert len(result.sub_questions) == 1
        assert result.sub_questions[0].question == "测试问题"

    @pytest.mark.asyncio
    async def test_aplan_empty_question_raises(self, planner, mock_client):
        """Async plan raises on empty input."""
        with pytest.raises(ValueError, match="must not be empty"):
            await planner.aplan("")