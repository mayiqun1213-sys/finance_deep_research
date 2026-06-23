#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal tests for Evidence Assessor decision normalization.

Place this file in the project root or tests directory after replacing the
patched finance_deep_research files, then run:

    python test_answerability_logic.py
"""

import sys
from pathlib import Path

# 当前文件：
# open_deep_research/src/finance_deep_research/test_answerability_logic.py
# parents[1] 对应 open_deep_research/src
SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finance_deep_research.finance_graph import finalize_evidence_assessment


def run_case(name, assessment, coverage, round_id, max_rounds, expected_action, expected_stop):
    result = finalize_evidence_assessment(
        assessment=assessment,
        current_coverage=coverage,
        sub_questions=[],
        current_round=round_id,
        max_search_rounds=max_rounds,
        force_answer_on_max_round=True,
    )
    assert result["action"] == expected_action, (name, result)
    assert result["stop_reason"] == expected_stop, (name, result)
    print(f"PASS: {name}: action={result['action']}, stop_reason={result['stop_reason']}")


def main():
    run_case(
        "all covered but model says search",
        {"action": "search", "decision_reason": "继续搜索", "coverage_update": {"missing_aspects": []}},
        [{"sub_question_id": "SQ1", "status": "covered", "reason": "covered"}],
        1,
        3,
        "answer",
        "evidence_sufficient",
    )

    run_case(
        "answer with exhausted unresolved core gap",
        {
            "action": "answer",
            "decision_reason": "继续搜索无价值",
            "coverage_update": {"missing_aspects": ["核心缺口"]},
            "search_feasibility": {"worthwhile": False, "reason": "信息可能未公开"},
        },
        [{"sub_question_id": "SQ1", "status": "uncovered", "reason": "核心缺口"}],
        1,
        3,
        "answer",
        "search_exhausted",
    )

    run_case(
        "search at max round",
        {
            "action": "search",
            "decision_reason": "仍需搜索",
            "coverage_update": {"missing_aspects": ["核心缺口"]},
            "search_feasibility": {"worthwhile": True, "strategy_change": "改查官方结构化字段"},
        },
        [{"sub_question_id": "SQ1", "status": "uncovered", "reason": "核心缺口"}],
        3,
        3,
        "answer",
        "max_round_reached",
    )

    run_case(
        "normal evidence sufficient answer",
        {"action": "answer", "decision_reason": "核心证据充分", "coverage_update": {"missing_aspects": []}},
        [{"sub_question_id": "SQ1", "status": "covered", "reason": "covered"}],
        2,
        3,
        "answer",
        "evidence_sufficient",
    )


if __name__ == "__main__":
    main()
