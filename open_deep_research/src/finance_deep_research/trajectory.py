"""Trajectory management for Finance Deep Research Agent."""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrajectoryManager:
    """Manager for saving and loading agent trajectories."""

    def __init__(self, trajectory_dir: str = "outputs/finance_trajectories"):
        """Initialize trajectory manager.

        Args:
            trajectory_dir: Directory to save trajectory files
        """
        self.trajectory_dir = Path(trajectory_dir)
        self.trajectory_dir.mkdir(parents=True, exist_ok=True)

    def save_trajectory(
        self,
        question: str,
        normalized_question: Optional[str],
        trajectory_records: List[Dict[str, Any]],
        final_answer: Dict[str, Any],
        evidence_pool: List[Dict[str, Any]],
        search_history: List[Dict[str, Any]],
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> Path:
        """Save complete trajectory to JSON file.

        Args:
            question: Original user question
            normalized_question: Normalized question
            trajectory_records: List of trajectory stage records
            final_answer: Final answer dictionary
            evidence_pool: Collected evidence
            search_history: Search history across rounds
            additional_metadata: Optional additional metadata

        Returns:
            Path to saved trajectory file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        question_hash = uuid.uuid4().hex[:8]
        filename = f"{timestamp}_{question_hash}.json"
        filepath = self.trajectory_dir / filename

        trajectory_data = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "question_hash": question_hash,
                "trajectory_version": "1.0",
                **(additional_metadata or {})
            },
            "question": question,
            "normalized_question": normalized_question,
            "rounds": self._organize_rounds(trajectory_records),
            "final_answer": final_answer,
            "evidence_pool": evidence_pool,
            "search_history": search_history
        }

        filepath.write_text(json.dumps(trajectory_data, ensure_ascii=False, indent=2))
        return filepath

    def _organize_rounds(self, trajectory_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Organize trajectory records by round.

        Args:
            trajectory_records: List of trajectory stage records

        Returns:
            List of round dictionaries with organized stages
        """
        rounds = {}
        for record in trajectory_records:
            round_id = record.get("round_id", 1)
            if round_id not in rounds:
                rounds[round_id] = {
                    "round_id": round_id,
                    "stages": []
                }
            rounds[round_id]["stages"].append(record)

        return list(rounds.values())

    def load_trajectory(self, filepath: str) -> Dict[str, Any]:
        """Load trajectory from JSON file.

        Args:
            filepath: Path to trajectory file

        Returns:
            Trajectory data dictionary
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Trajectory file not found: {filepath}")

        return json.loads(path.read_text(encoding="utf-8"))

    def list_trajectories(self) -> List[Path]:
        """List all trajectory files in the directory.

        Returns:
            List of trajectory file paths
        """
        return list(self.trajectory_dir.glob("*.json"))

    def export_for_sft(
        self,
        trajectory: Dict[str, Any],
        format_type: str = "alpaca"
    ) -> List[Dict[str, Any]]:
        """Export trajectory for SFT training.

        Args:
            trajectory: Loaded trajectory data
            format_type: Export format type

        Returns:
            List of training samples
        """
        samples = []

        # Extract planner examples
        for round_data in trajectory.get("rounds", []):
            for stage in round_data.get("stages", []):
                if stage.get("stage") == "planner":
                    action = stage.get("action", {})
                    query_plan = action.get("query_plan", {})

                    if query_plan:
                        sample = {
                            "instruction": trajectory.get("question"),
                            "input": "",
                            "output": json.dumps(query_plan, ensure_ascii=False)
                        }
                        samples.append(sample)

        return samples

    def export_for_rl_state_action_pairs(
        self,
        trajectory: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Export trajectory as state-action pairs for RL.

        Args:
            trajectory: Loaded trajectory data

        Returns:
            List of state-action pairs with observations
        """
        pairs = []

        for round_data in trajectory.get("rounds", []):
            round_id = round_data.get("round_id")

            # Build state snapshot
            state = {
                "question": trajectory.get("question"),
                "normalized_question": trajectory.get("normalized_question"),
                "round_id": round_id,
                "evidence_pool_before_round": trajectory.get("evidence_pool", [])[:round_id],
                "search_history": trajectory.get("search_history", [])[:round_id]
            }

            # Extract actions and observations
            for stage in round_data.get("stages", []):
                pair = {
                    "state_t": state,
                    "stage": stage.get("stage"),
                    "action_t": stage.get("action", {}),
                    "observation_t": stage.get("observation", {}),
                    "timestamp": stage.get("timestamp")
                }
                pairs.append(pair)

        return pairs


def create_trajectory_record(
    stage: str,
    round_id: int,
    action: Optional[Dict[str, Any]] = None,
    observation: Optional[Dict[str, Any]] = None,
    state_snapshot: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Create a single trajectory record.

    Args:
        stage: Stage name (planner, search, rerank, etc.)
        round_id: Current round ID
        action: Action taken in this stage
        observation: Observation/result from the action
        state_snapshot: Optional state snapshot

    Returns:
        Trajectory record dictionary
    """
    return {
        "stage": stage,
        "round_id": round_id,
        "timestamp": datetime.now().isoformat(),
        "state_snapshot": state_snapshot,
        "action": action,
        "observation": observation
    }