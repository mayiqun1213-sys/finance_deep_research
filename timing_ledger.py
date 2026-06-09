"""统一时间统计模块 for Finance Deep Research Agent.

按照技术文档要求，建立完整的时间账本，包括：
1. 每个 stage 的 node_start/node_end
2. 组件内部细粒度耗时（internal_breakdown）
3. transition_gaps 组件间缺口统计
4. timing_summary 最终汇总
5. 大 gap 告警规则
"""

import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional


class TimingBlock:
    """时间块统计器，用于记录单个操作的耗时."""

    def __init__(self):
        self.start_perf: float = 0.0
        self.end_perf: float = 0.0
        self.start_wall: str = ""
        self.end_wall: str = ""
        self.duration: float = 0.0
        self._started: bool = False

    def start(self):
        """开始计时."""
        self.start_perf = time.perf_counter()
        self.start_wall = datetime.now().isoformat()
        self._started = True

    def end(self):
        """结束计时."""
        self.end_perf = time.perf_counter()
        self.end_wall = datetime.now().isoformat()
        self.duration = self.end_perf - self.start_perf

    @property
    def is_valid(self) -> bool:
        return self._started and self.end_perf > self.start_perf


class TimingLedger:
    """统一时间账本，记录整个 pipeline 的耗时.

    结构：
    - wall_clock: 问题开始到结束的总耗时
    - pipeline: pipeline 内部耗时
    - stages: 各阶段详细耗时
    - transition_gaps: 阶段间缺口
    - timing_summary: 最终汇总
    - timing_warnings: 告警信息
    """

    def __init__(self):
        # Wall clock 时间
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

        # 内部耗时收集器
        self._internal_breakdown: Dict[str, float] = {}

        # API 耗时（LLM/HTTP）
        self._api_time: float = 0.0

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

    def set_api_time(self, api_time: float):
        """设置 API 总耗时."""
        self._api_time = api_time

    def start_stage(self, stage: str, round_id: int):
        """开始阶段计时."""
        # 先结束上一个阶段（如果有）
        if self._current_stage is not None:
            self.end_stage()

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
            "input_summary": {},
            "output_summary": {},
            "status": "running",
        }
        self._internal_breakdown = {}

    def end_stage(self, status: str = "success"):
        """结束阶段计时."""
        if self._current_stage is None:
            return

        self._current_stage["node_end_perf"] = time.perf_counter()
        self._current_stage["node_end_time"] = datetime.now().isoformat()
        self._current_stage["node_total_time"] = (
            self._current_stage["node_end_perf"] - self._current_stage["node_start_perf"]
        )
        self._current_stage["status"] = status

        # 计算 other_time
        breakdown_sum = sum(self._internal_breakdown.values())
        other_time = self._current_stage["node_total_time"] - breakdown_sum
        self._internal_breakdown["other_time"] = max(0.0, other_time)

        self._current_stage["internal_breakdown"] = dict(self._internal_breakdown)

        self.stages.append(self._current_stage)
        self._current_stage = None
        self._internal_breakdown = {}

    @contextmanager
    def timing_block(self, name: str):
        """时间块 context manager，用于记录内部操作耗时."""
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            self._internal_breakdown[name] = self._internal_breakdown.get(name, 0.0) + (end - start)

    def add_time(self, name: str, duration: float):
        """手动添加耗时."""
        self._internal_breakdown[name] = self._internal_breakdown.get(name, 0.0) + duration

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

        # Stage 统计
        stage_stats_sum = sum(s["node_total_time"] for s in self.stages)

        # Transition gaps
        transition_gaps = self.compute_transition_gaps()
        transition_gap_sum = sum(max(0.0, g["gap_time"]) for g in transition_gaps)

        # 未归因缺口
        unattributed_pipeline_gap = max(
            0.0, pipeline_total_time - stage_stats_sum - transition_gap_sum
        )

        # Gap 比率
        gap_ratio = (wall_clock_time - stage_stats_sum) / wall_clock_time if wall_clock_time > 0 else 0.0

        # Top stage
        top_stage = max(self.stages, key=lambda x: x["node_total_time"]) if self.stages else None

        # Top transition gap
        positive_gaps = [g for g in transition_gaps if g["gap_time"] > 0]
        top_gap = max(positive_gaps, key=lambda x: x["gap_time"]) if positive_gaps else None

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
            "has_negative_gap": any(g["gap_time"] < 0 for g in transition_gaps),
            "has_large_unattributed_gap": unattributed_pipeline_gap > 5.0,
        }

    def generate_warnings(self) -> List[Dict[str, Any]]:
        """生成告警信息."""
        warnings = []
        summary = self.compute_timing_summary()
        transition_gaps = self.compute_transition_gaps()

        # Gap ratio 过大
        if summary["gap_ratio"] > self.WARNING_THRESHOLDS["gap_ratio"]:
            warnings.append({
                "type": "large_total_gap",
                "message": f"Only {(1 - summary['gap_ratio']) * 100:.1f}% wall time is explained by stage stats.",
                "gap_time": summary["wall_clock_time"] - summary["stage_stats_sum"],
            })

        # 单个 transition gap 过大
        for gap in transition_gaps:
            if gap["gap_time"] > self.WARNING_THRESHOLDS["single_transition_gap"]:
                warnings.append({
                    "type": "large_transition_gap",
                    "message": f"Large gap between {gap['from']} -> {gap['to']}",
                    "from": gap["from"],
                    "to": gap["to"],
                    "gap_time": gap["gap_time"],
                })

        # Planner 过慢
        planner_stages = [s for s in self.stages if s["stage"] == "planner"]
        for stage in planner_stages:
            if stage["node_total_time"] > self.WARNING_THRESHOLDS["planner_time"]:
                warnings.append({
                    "type": "planner_slow",
                    "message": f"Planner took {stage['node_total_time']:.2f}s",
                    "stage": "planner",
                    "duration": stage["node_total_time"],
                })

        # Evidence Selector 过慢
        selector_stages = [s for s in self.stages if s["stage"] == "evidence_selector"]
        for stage in selector_stages:
            if stage["node_total_time"] > self.WARNING_THRESHOLDS["evidence_selector_time"]:
                warnings.append({
                    "type": "evidence_selector_slow",
                    "message": f"Evidence Selector took {stage['node_total_time']:.2f}s",
                    "stage": "evidence_selector",
                    "round_id": stage["round_id"],
                    "duration": stage["node_total_time"],
                })

        # Node other_time 过大
        for stage in self.stages:
            other_time = stage["internal_breakdown"].get("other_time", 0.0)
            if other_time > self.WARNING_THRESHOLDS["node_other_time"]:
                warnings.append({
                    "type": "large_node_other_time",
                    "message": f"{stage['stage']} has unexplained {other_time:.2f}s",
                    "stage": stage["stage"],
                    "round_id": stage["round_id"],
                    "other_time": other_time,
                })

        # Negative gap
        for gap in transition_gaps:
            if gap.get("warning") == "negative_gap_detected":
                warnings.append({
                    "type": "negative_stage_gap",
                    "message": f"Negative gap detected: {gap['from']} -> {gap['to']}",
                    "from": gap["from"],
                    "to": gap["to"],
                    "gap_time": gap["gap_time"],
                })

        return warnings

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
        """构建阶段统计."""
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


def format_timing_report(report: Dict[str, Any]) -> str:
    """格式化时间报告为可读字符串."""
    lines = []
    lines.append("=" * 70)
    lines.append("📊 Complete Timing Report")
    lines.append("=" * 70)

    summary = report["timing_summary"]
    lines.append(f"\nWall Clock Time: {summary['wall_clock_time']:.2f}s")
    lines.append(f"Pipeline Time: {summary['pipeline_total_time']:.2f}s")
    lines.append(f"Stage Stats Sum: {summary['stage_stats_sum']:.2f}s")
    lines.append(f"Gap Ratio: {summary['gap_ratio']:.1%}")

    lines.append("\n--- Gap Breakdown ---")
    lines.append(f"Pre-pipeline Gap: {summary['pre_pipeline_gap']:.2f}s")
    lines.append(f"Transition Gap Sum: {summary['transition_gap_sum']:.2f}s")
    lines.append(f"Unattributed Pipeline Gap: {summary['unattributed_pipeline_gap']:.2f}s")
    lines.append(f"Post-pipeline Gap: {summary['post_pipeline_gap']:.2f}s")

    lines.append("\n--- Top Bottleneck ---")
    lines.append(f"Top Stage: {summary['top_stage_by_time']} ({summary['top_stage_time']:.2f}s)")
    if summary['top_transition_gap']:
        lines.append(f"Top Transition Gap: {summary['top_transition_gap']} ({summary['top_transition_gap_time']:.2f}s)")

    # Warnings
    if report["timing_warnings"]:
        lines.append("\n⚠️  Timing Warnings:")
        for warning in report["timing_warnings"]:
            lines.append(f"  - [{warning['type']}] {warning['message']}")

    # Stage breakdown
    lines.append("\n--- Stage Breakdown ---")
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