"""统一时间统计模块 for Finance Deep Research Agent.

按照技术文档要求，建立完整的时间账本，包括：
1. 使用 ContextVar 避免并发串账
2. 每个 stage 统一 node_start/node_end (使用 perf_counter)
3. internal_breakdown 不参与双计数
4. transition_gaps 组件间缺口统计
5. timing_summary 最终汇总
6. 大 gap 告警规则
7. 不自动关闭上一个 stage
"""

import time
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Dict, List, Optional


class TimingLedger:
    """统一时间账本，记录整个 pipeline 的耗时.

    使用 ContextVar 确保并发安全。

    结构：
    - wall_clock: 问题开始到结束的总耗时
    - pipeline: pipeline 内部耗时
    - stages: 各阶段详细耗时
    - transition_gaps: 阶段间缺口
    - timing_summary: 最终汇总
    - timing_warnings: 告警信息
    """

    def __init__(self):
        # Wall clock 时间 (使用 perf_counter)
        self.wall_start_perf: float = 0.0
        self.wall_end_perf: float = 0.0
        self.wall_start_time: str = ""
        self.wall_end_time: str = ""

        # Pipeline 时间
        self.pipeline_start_perf: Optional[float] = None
        self.pipeline_end_perf: Optional[float] = None
        self.pipeline_start_time: Optional[str] = None
        self.pipeline_end_time: Optional[str] = None

        # Stages 列表
        self.stages: List[Dict[str, Any]] = []

        # 当前正在记录的阶段
        self._current_stage: Optional[Dict[str, Any]] = None

        # 内部耗时收集器 (不包含双计数的字段)
        self._internal_breakdown: Dict[str, float] = {}

        # 并发统计信息 (不参与 internal_breakdown 求和)
        self._parallel_stats: Dict[str, Any] = {}

        # 告警列表
        self._warnings: List[Dict[str, Any]] = []

        # 告警阈值
        self.WARNING_THRESHOLDS = {
            "gap_ratio": 0.3,
            "single_transition_gap": 5.0,
            "planner_time": 30.0,
            "evidence_selector_time": 30.0,
            "negative_gap": -1.0,
            "node_other_time": 3.0,
        }

    def start_question(self):
        """开始问题计时."""
        self.wall_start_perf = time.perf_counter()
        self.wall_start_time = datetime.now().isoformat()

    def end_question(self):
        """结束问题计时."""
        self.wall_end_perf = time.perf_counter()
        self.wall_end_time = datetime.now().isoformat()

    def start_pipeline(self):
        """开始 pipeline 计时."""
        self.pipeline_start_perf = time.perf_counter()
        self.pipeline_start_time = datetime.now().isoformat()

    def end_pipeline(self):
        """结束 pipeline 计时."""
        self.pipeline_end_perf = time.perf_counter()
        self.pipeline_end_time = datetime.now().isoformat()

    def start_stage(self, stage: str, round_id: int):
        """开始阶段计时.

        注意：不会自动关闭上一个 stage。如果上一个 stage 未关闭，会添加 warning。
        """
        # 检查上一个 stage 是否已关闭
        if self._current_stage is not None:
            # 添加 warning，不自动关闭
            self._warnings.append({
                "type": "stage_not_closed",
                "message": f"Previous stage {self._current_stage['stage']} was not closed before starting {stage}",
                "previous_stage": self._current_stage["stage"],
                "next_stage": stage,
                "round_id": round_id,
            })
            # 选择：调试阶段可以 raise，生产环境只 warning
            # raise RuntimeError(f"Previous stage {self._current_stage['stage']} not closed")

        self._current_stage = {
            "stage": stage,
            "round_id": round_id,
            "node_start_perf": time.perf_counter(),
            "node_start_time": datetime.now().isoformat(),
            "node_end_perf": 0.0,
            "node_end_time": "",
            "node_total_time": 0.0,
            "api_total_time": 0.0,
            "internal_breakdown": {},
            "parallel_stats": {},
            "input_summary": {},
            "output_summary": {},
            "status": "running",
        }
        self._internal_breakdown = {}
        self._parallel_stats = {}

    def end_stage(self, status: str = "success"):
        """结束阶段计时."""
        if self._current_stage is None:
            self._warnings.append({
                "type": "end_stage_without_start",
                "message": "end_stage called without matching start_stage",
            })
            return

        self._current_stage["node_end_perf"] = time.perf_counter()
        self._current_stage["node_end_time"] = datetime.now().isoformat()
        self._current_stage["node_total_time"] = (
            self._current_stage["node_end_perf"] - self._current_stage["node_start_perf"]
        )
        self._current_stage["status"] = status

        # 计算 other_time，检查是否双计数
        breakdown_sum = sum(self._internal_breakdown.values())
        other_time_raw = self._current_stage["node_total_time"] - breakdown_sum

        # 如果 other_time_raw 为负，说明有双计数
        if other_time_raw < -0.1:
            self._warnings.append({
                "type": "internal_breakdown_exceeds_node_total",
                "stage": self._current_stage["stage"],
                "round_id": self._current_stage["round_id"],
                "node_total_time": self._current_stage["node_total_time"],
                "known_internal_sum": breakdown_sum,
                "other_time_raw": other_time_raw,
                "message": f"internal_breakdown exceeds node_total_time by {-other_time_raw:.2f}s",
            })

        # other_time 设为 max(0, other_time_raw)
        self._internal_breakdown["other_time"] = max(0.0, other_time_raw)

        self._current_stage["internal_breakdown"] = dict(self._internal_breakdown)
        self._current_stage["parallel_stats"] = dict(self._parallel_stats)

        self.stages.append(self._current_stage)
        self._current_stage = None
        self._internal_breakdown = {}
        self._parallel_stats = {}

    @contextmanager
    def timing_block(self, name: str):
        """时间块 context manager，用于记录内部操作耗时.

        注意：只用于真正参与 node_total_time 的操作。
        并发统计信息 (如 llm_total_time) 不应使用此方法。
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            self._internal_breakdown[name] = self._internal_breakdown.get(name, 0.0) + (end - start)

    def add_time(self, name: str, duration: float):
        """手动添加耗时到 internal_breakdown.

        注意：只用于真正参与 node_total_time 的操作。
        """
        self._internal_breakdown[name] = self._internal_breakdown.get(name, 0.0) + duration

    def set_parallel_stats(self, key: str, value: Any):
        """设置并发统计信息.

        注意：这些信息不参与 internal_breakdown 求和，避免双计数。
        例如：llm_total_time, max_subq_llm_time, sub_question_count
        """
        self._parallel_stats[key] = value

    def set_api_time(self, api_time: float):
        """设置 API 总耗时."""
        if self._current_stage is not None:
            self._current_stage["api_total_time"] = api_time

    def set_input_summary(self, summary: Dict[str, Any]):
        """设置输入摘要."""
        if self._current_stage is not None:
            self._current_stage["input_summary"] = summary

    def set_output_summary(self, summary: Dict[str, Any]):
        """设置输出摘要."""
        if self._current_stage is not None:
            self._current_stage["output_summary"] = summary

    def compute_transition_gaps(self) -> List[Dict[str, Any]]:
        """计算阶段间缺口."""
        if len(self.stages) < 2:
            return []

        # 按 node_start_perf 排序
        sorted_stages = sorted(self.stages, key=lambda x: x["node_start_perf"])

        gaps = []
        for i in range(len(sorted_stages) - 1):
            prev = sorted_stages[i]
            curr = sorted_stages[i + 1]

            gap_time = curr["node_start_perf"] - prev["node_end_perf"]

            gap_record = {
                "from": prev["stage"],
                "to": curr["stage"],
                "round_id_from": prev["round_id"],
                "round_id_to": curr["round_id"],
                "gap_time": gap_time,
                "warning": None,
            }

            if gap_time < self.WARNING_THRESHOLDS["negative_gap"]:
                gap_record["warning"] = "negative_gap_detected"

            gaps.append(gap_record)

        return gaps

    def compute_timing_summary(self) -> Dict[str, Any]:
        """计算最终耗时汇总."""
        wall_clock_time = self.wall_end_perf - self.wall_start_perf

        # Pipeline 时间
        if self.pipeline_start_perf is not None and self.pipeline_end_perf is not None:
            pipeline_total_time = self.pipeline_end_perf - self.pipeline_start_perf
            pre_pipeline_gap = self.pipeline_start_perf - self.wall_start_perf
            post_pipeline_gap = self.wall_end_perf - self.pipeline_end_perf
        else:
            # 使用 stages 的最早和最晚时间
            if self.stages:
                pipeline_start_perf = min(s["node_start_perf"] for s in self.stages)
                pipeline_end_perf = max(s["node_end_perf"] for s in self.stages)
                pipeline_total_time = pipeline_end_perf - pipeline_start_perf
                pre_pipeline_gap = pipeline_start_perf - self.wall_start_perf
                post_pipeline_gap = self.wall_end_perf - pipeline_end_perf
            else:
                pipeline_total_time = 0.0
                pre_pipeline_gap = 0.0
                post_pipeline_gap = wall_clock_time

        # Stage 统计 (只使用 node_total_time)
        stage_stats_sum = sum(s["node_total_time"] for s in self.stages)

        # Transition gaps
        transition_gaps = self.compute_transition_gaps()
        transition_gap_sum = sum(max(0.0, g["gap_time"]) for g in transition_gaps)

        # 未归因缺口
        unattributed_pipeline_gap = pipeline_total_time - stage_stats_sum - transition_gap_sum

        # Gap 比率
        gap_ratio = (wall_clock_time - stage_stats_sum) / wall_clock_time if wall_clock_time > 0 else 0.0

        # Top stage
        top_stage = max(self.stages, key=lambda x: x["node_total_time"]) if self.stages else None

        # Top transition gap
        positive_gaps = [g for g in transition_gaps if g["gap_time"] > 0]
        top_gap = max(positive_gaps, key=lambda x: x["gap_time"]) if positive_gaps else None

        # 检查是否有负 gap
        has_negative_gap = any(g["gap_time"] < 0 for g in transition_gaps)

        # 检查是否有大未归因缺口
        has_large_unattributed_gap = abs(unattributed_pipeline_gap) > 5.0

        return {
            "wall_clock_time": wall_clock_time,
            "pipeline_total_time": pipeline_total_time,
            "stage_stats_sum": stage_stats_sum,
            "pre_pipeline_gap": pre_pipeline_gap,
            "post_pipeline_gap": post_pipeline_gap,
            "transition_gap_sum": transition_gap_sum,
            "unattributed_pipeline_gap": unattributed_pipeline_gap,
            "gap_ratio": gap_ratio,
            "top_stage_by_time": top_stage["stage"] if top_stage else None,
            "top_stage_time": top_stage["node_total_time"] if top_stage else 0.0,
            "top_transition_gap": f"{top_gap['from']} -> {top_gap['to']}" if top_gap else None,
            "top_transition_gap_time": top_gap["gap_time"] if top_gap else 0.0,
            "has_negative_gap": has_negative_gap,
            "has_large_unattributed_gap": has_large_unattributed_gap,
        }

    def generate_warnings(self) -> List[Dict[str, Any]]:
        """生成告警信息."""
        warnings_list = list(self._warnings)  # 复制已有的 warnings
        summary = self.compute_timing_summary()
        transition_gaps = self.compute_transition_gaps()

        # Gap ratio 过大
        if summary["gap_ratio"] > self.WARNING_THRESHOLDS["gap_ratio"]:
            warnings_list.append({
                "type": "large_total_gap",
                "message": f"Only {(1 - summary['gap_ratio']) * 100:.1f}% wall time is explained by stage stats.",
                "gap_time": summary["wall_clock_time"] - summary["stage_stats_sum"],
            })

        # 单个 transition gap 过大
        for gap in transition_gaps:
            if gap["gap_time"] > self.WARNING_THRESHOLDS["single_transition_gap"]:
                warnings_list.append({
                    "type": "large_transition_gap",
                    "message": f"Large gap between {gap['from']} -> {gap['to']}: {gap['gap_time']:.2f}s",
                    "from": gap["from"],
                    "to": gap["to"],
                    "gap_time": gap["gap_time"],
                })

        # Planner 过慢
        planner_stages = [s for s in self.stages if s["stage"] == "planner"]
        for stage in planner_stages:
            if stage["node_total_time"] > self.WARNING_THRESHOLDS["planner_time"]:
                warnings_list.append({
                    "type": "planner_slow",
                    "message": f"Planner took {stage['node_total_time']:.2f}s",
                    "stage": "planner",
                    "duration": stage["node_total_time"],
                })

        # Evidence Selector 过慢
        selector_stages = [s for s in self.stages if s["stage"] == "evidence_selector"]
        for stage in selector_stages:
            if stage["node_total_time"] > self.WARNING_THRESHOLDS["evidence_selector_time"]:
                warnings_list.append({
                    "type": "evidence_selector_slow",
                    "message": f"Evidence Selector took {stage['node_total_time']:.2f}s (round {stage['round_id']})",
                    "stage": "evidence_selector",
                    "round_id": stage["round_id"],
                    "duration": stage["node_total_time"],
                })

        # Node other_time 过大
        for stage in self.stages:
            other_time = stage["internal_breakdown"].get("other_time", 0.0)
            if other_time > self.WARNING_THRESHOLDS["node_other_time"]:
                warnings_list.append({
                    "type": "large_node_other_time",
                    "message": f"{stage['stage']} has unexplained {other_time:.2f}s other_time",
                    "stage": stage["stage"],
                    "round_id": stage["round_id"],
                    "other_time": other_time,
                })

        # Rerank 统计不合理 (node_total_time 远大于 api_total_time)
        rerank_stages = [s for s in self.stages if s["stage"] == "rerank"]
        for stage in rerank_stages:
            api_time = stage.get("api_total_time", 0.0)
            node_time = stage["node_total_time"]
            if node_time > api_time + 2.0:  # 允许少量 overhead
                warnings_list.append({
                    "type": "rerank_timing_anomaly",
                    "message": f"Rerank node_total_time ({node_time:.2f}s) much larger than api_total_time ({api_time:.2f}s)",
                    "stage": "rerank",
                    "round_id": stage["round_id"],
                    "node_total_time": node_time,
                    "api_total_time": api_time,
                })

        # Negative gap
        for gap in transition_gaps:
            if gap.get("warning") == "negative_gap_detected":
                warnings_list.append({
                    "type": "negative_stage_gap",
                    "message": f"Negative gap detected: {gap['from']} -> {gap['to']}: {gap['gap_time']:.2f}s",
                    "from": gap["from"],
                    "to": gap["to"],
                    "gap_time": gap["gap_time"],
                })

        return warnings_list

    def build_full_report(self) -> Dict[str, Any]:
        """构建完整的时间报告."""
        return {
            "wall_clock": {
                "start_time": self.wall_start_time,
                "end_time": self.wall_end_time,
                "total_time": self.wall_end_perf - self.wall_start_perf,
            },
            "pipeline": {
                "start_time": self.pipeline_start_time,
                "end_time": self.pipeline_end_time,
                "total_time": (
                    self.pipeline_end_perf - self.pipeline_start_perf
                    if self.pipeline_start_perf and self.pipeline_end_perf
                    else None
                ),
            },
            "stage_stats": self._build_stage_stats(),
            "stage_details": self.stages,
            "transition_gaps": self.compute_transition_gaps(),
            "timing_summary": self.compute_timing_summary(),
            "timing_warnings": self.generate_warnings(),
        }

    def _build_stage_stats(self) -> Dict[str, Dict[str, Any]]:
        """构建阶段统计 (只使用 node_total_time)."""
        stats = {}
        for stage in self.stages:
            stage_name = stage["stage"]
            if stage_name not in stats:
                stats[stage_name] = {
                    "count": 0,
                    "total_time": 0.0,
                    "times": [],
                }
            stats[stage_name]["count"] += 1
            stats[stage_name]["total_time"] += stage["node_total_time"]
            stats[stage_name]["times"].append(stage["node_total_time"])

        # 计算平均值
        for stage_name, info in stats.items():
            if info["count"] > 0:
                info["avg_time"] = info["total_time"] / info["count"]
                info["min_time"] = min(info["times"])
                info["max_time"] = max(info["times"])

        return stats


# 使用 ContextVar 确保并发安全
_timing_ledger_var: ContextVar[Optional[TimingLedger]] = ContextVar("timing_ledger", default=None)


def get_timing_ledger() -> TimingLedger:
    """获取当前上下文的 TimingLedger.

    使用 ContextVar 确保并发安全，不同问题不会串账。
    """
    ledger = _timing_ledger_var.get()
    if ledger is None:
        ledger = TimingLedger()
        _timing_ledger_var.set(ledger)
    return ledger


def reset_timing_ledger() -> TimingLedger:
    """重置 TimingLedger，开始新的计时周期.

    每个问题开始时调用此函数。
    返回新的 ledger，可以直接使用。
    """
    ledger = TimingLedger()
    _timing_ledger_var.set(ledger)
    return ledger


def format_timing_report(report: Dict[str, Any]) -> str:
    """格式化时间报告为可读字符串."""
    lines = []
    lines.append("=" * 70)
    lines.append("📊 Complete Timing Report (No Gap)")
    lines.append("=" * 70)

    summary = report["timing_summary"]
    lines.append(f"\nWall Clock Time: {summary['wall_clock_time']:.2f}s")
    lines.append(f"Pipeline Time: {summary['pipeline_total_time']:.2f}s")
    lines.append(f"Stage Stats Sum: {summary['stage_stats_sum']:.2f}s")
    lines.append(f"Gap Ratio: {summary['gap_ratio']:.1%}")

    # 验证公式
    lines.append("\n--- Gap Breakdown (验证公式) ---")
    lines.append(f"Pre-pipeline Gap: {summary['pre_pipeline_gap']:.2f}s")
    lines.append(f"Transition Gap Sum: {summary['transition_gap_sum']:.2f}s")
    lines.append(f"Unattributed Pipeline Gap: {summary['unattributed_pipeline_gap']:.2f}s")
    lines.append(f"Post-pipeline Gap: {summary['post_pipeline_gap']:.2f}s")

    # 验证端到端闭合
    calc_wall = summary['pre_pipeline_gap'] + summary['pipeline_total_time'] + summary['post_pipeline_gap']
    diff = abs(summary['wall_clock_time'] - calc_wall)
    lines.append(f"\n验证: wall_clock ≈ pre + pipeline + post")
    lines.append(f"  计算值: {calc_wall:.2f}s, 实际值: {summary['wall_clock_time']:.2f}s, 差值: {diff:.2f}s")
    if diff < 0.2:
        lines.append("  ✅ 端到端账本闭合")
    else:
        lines.append("  ⚠️ 端到端账本未闭合")

    # 验证 pipeline 闭合
    calc_pipeline = summary['stage_stats_sum'] + summary['transition_gap_sum'] + summary['unattributed_pipeline_gap']
    diff_pipeline = abs(summary['pipeline_total_time'] - calc_pipeline)
    lines.append(f"\n验证: pipeline ≈ stage_stats + transition_gaps + unattributed")
    lines.append(f"  计算值: {calc_pipeline:.2f}s, 实际值: {summary['pipeline_total_time']:.2f}s, 差值: {diff_pipeline:.2f}s")
    if diff_pipeline < 0.2:
        lines.append("  ✅ Pipeline 账本闭合")
    else:
        lines.append("  ⚠️ Pipeline 账本未闭合")

    lines.append("\n--- Top Bottleneck ---")
    lines.append(f"Top Stage: {summary['top_stage_by_time']} ({summary['top_stage_time']:.2f}s)")
    if summary['top_transition_gap']:
        lines.append(f"Top Transition Gap: {summary['top_transition_gap']} ({summary['top_transition_gap_time']:.2f}s)")

    # Warnings
    if report["timing_warnings"]:
        lines.append("\n⚠️ Timing Warnings:")
        for warning in report["timing_warnings"]:
            lines.append(f"  - [{warning['type']}] {warning['message']}")

    # Stage breakdown
    lines.append("\n--- Stage Breakdown (node_total_time) ---")
    stage_stats = report["stage_stats"]
    for stage_name, info in sorted(stage_stats.items(), key=lambda x: x[1]["total_time"], reverse=True):
        pct = (info["total_time"] / summary["stage_stats_sum"] * 100) if summary["stage_stats_sum"] > 0 else 0
        lines.append(f"  {stage_name}: total={info['total_time']:.2f}s, avg={info['avg_time']:.2f}s, count={info['count']}, pct={pct:.1f}%")

    # Transition gaps
    lines.append("\n--- Transition Gaps ---")
    for gap in report["transition_gaps"]:
        warning_marker = "⚠️ " if gap.get("warning") else ""
        lines.append(f"  {warning_marker}{gap['from']} -> {gap['to']}: {gap['gap_time']:.2f}s")

    lines.append("=" * 70)
    return "\n".join(lines)