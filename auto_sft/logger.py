"""Result logging for Auto-SFT experiments."""

import json
import os
from datetime import datetime
from dataclasses import dataclass, asdict, field
from typing import Optional, List
from pathlib import Path


@dataclass
class EvalSample:
    """A single evaluation sample with before/after comparison."""
    prompt: str
    base_response: str  # Before training
    tuned_response: str  # After training
    score: float
    judge_raw: str  # Raw judge response


@dataclass
class RunResult:
    """Result of a single training run."""
    run_id: int
    config_hash: str
    config: dict
    score: float
    score_details: list[tuple[float, str]]
    samples: List[EvalSample] = field(default_factory=list)
    training_time_seconds: float = 0.0
    timestamp: str = ""
    is_best: bool = False
    error: Optional[str] = None
    judge_model: str = ""

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "config_hash": self.config_hash,
            "config": self.config,
            "score": self.score,
            "score_details": self.score_details,
            "samples": [
                {
                    "prompt": s.prompt,
                    "base_response": s.base_response,
                    "tuned_response": s.tuned_response,
                    "score": s.score,
                    "judge_raw": s.judge_raw,
                }
                for s in self.samples
            ],
            "training_time_seconds": self.training_time_seconds,
            "timestamp": self.timestamp,
            "is_best": self.is_best,
            "error": self.error,
            "judge_model": self.judge_model,
        }


class RunLogger:
    """Log experiment results to file."""

    def __init__(self, log_dir: str = "runs", session_id: Optional[str] = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Create session directory
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.log_dir / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

        # Initialize log file
        self.log_file = self.session_dir / "runs.jsonl"
        self.best_file = self.session_dir / "best.json"
        self.state_file = self.session_dir / "state.json"

        self.run_count = 0
        self.best_score = 0.0
        self.best_result: Optional[RunResult] = None
        self.adaptive_criterion: Optional[str] = None
        self.criterion_source: Optional[str] = None       # "adaptive" | "custom"
        self.criterion_category: Optional[str] = None     # what the rubric header claims
        self.configured_category: Optional[str] = None    # what settings asked for

        # Progress tracking
        self.max_runs = 0
        self.max_hours = 0.0
        self.start_time = datetime.now()
        self.current_run_id = 0

    def set_limits(self, max_runs: int, max_hours: float) -> None:
        """Set progress limits for UI."""
        self.max_runs = max_runs
        self.max_hours = max_hours
        self._write_state()

    def start_run(self, run_id: int) -> None:
        """Mark a run as started (for live progress)."""
        self.current_run_id = run_id
        self._write_state()
        print(f"[log] Run {run_id} started")

    def _write_state(self) -> None:
        """Write current state for web UI."""
        elapsed = (datetime.now() - self.start_time).total_seconds() / 3600
        state = {
            "session_id": self.session_id,
            "run_count": self.run_count,
            "current_run": self.current_run_id,
            "max_runs": self.max_runs,
            "elapsed_hours": elapsed,
            "elapsed_minutes": elapsed * 60,
            "max_hours": self.max_hours,
            "best_score": self.best_score,
            "status": "running",
            "updated_at": datetime.now().isoformat(),
            "adaptive_criterion": self.adaptive_criterion,
            "criterion_source": self.criterion_source,
            "criterion_category": self.criterion_category,
            "configured_category": self.configured_category,
        }
        with open(self.state_file, "w") as f:
            json.dump(state, f, indent=2)

    @staticmethod
    def _min_sample_score(result: RunResult) -> float:
        """Worst-case individual sample score for a run (0.0 if none)."""
        scores = [s for s, _ in result.score_details] if result.score_details else []
        return min(scores) if scores else 0.0

    @staticmethod
    def _config_cost(result: RunResult) -> float:
        """Rough compute cost of a config — lower is cheaper/preferred on a tie.

        Proportional to LoRA rank times the number of adapted modules, i.e. the
        size of the trainable adapter.
        """
        lora = (result.config or {}).get("lora", {})
        r = lora.get("r", 0) or 0
        n_modules = len(lora.get("target_modules", []) or [])
        return r * max(1, n_modules)

    def _is_new_best(self, result: RunResult) -> bool:
        """Decide whether `result` should take the session's 'best' title.

        Primary key is the average judge score. Ties are broken deterministically
        (no extra API cost) so a config that merely *equals* the leader can still
        win on a more meaningful signal:
          1. average score — higher wins
          2. worst-case sample score — higher wins (rewards consistency over a
             single lucky sample)
          3. config parsimony — cheaper adapter wins (equal quality for less
             compute generalises better and trains faster)
          4. otherwise the incumbent keeps the title (first to reach the score)
        """
        # A zero average means every judge call failed — never a winner.
        if result.score <= 0.0:
            return False
        current = self.best_result
        if current is None:
            return True
        if result.score != current.score:
            return result.score > current.score
        # Tie on average — break it.
        new_min, cur_min = self._min_sample_score(result), self._min_sample_score(current)
        if new_min != cur_min:
            return new_min > cur_min
        new_cost, cur_cost = self._config_cost(result), self._config_cost(current)
        if new_cost != cur_cost:
            return new_cost < cur_cost
        return False  # fully tied — incumbent keeps the title

    def log_run(self, result: RunResult) -> None:
        """Log a run result."""
        self.run_count += 1

        # Check if this is the new best (with deterministic tie-breaking)
        if self._is_new_best(result):
            tie = result.score == self.best_score and self.best_result is not None
            result.is_best = True
            self.best_score = result.score
            self.best_result = result
            if tie:
                print(f"[log] Run {result.run_id} took the lead on a tie-break (score {result.score:.2f})")

            # Update best file
            with open(self.best_file, "w") as f:
                json.dump(result.to_dict(), f, indent=2)

        # Append to log
        with open(self.log_file, "a") as f:
            f.write(json.dumps(result.to_dict()) + "\n")

        # Update state
        self._write_state()

        print(f"[log] Run {result.run_id}: score={result.score:.2f}, best={self.best_score:.2f}")

    def get_summary(self) -> dict:
        """Get session summary."""
        return {
            "session_id": self.session_id,
            "run_count": self.run_count,
            "best_score": self.best_score,
            "best_config": self.best_result.config if self.best_result else None,
            "session_dir": str(self.session_dir),
        }

    def get_all_runs(self) -> List[dict]:
        """Load all runs for web UI."""
        runs = []
        if self.log_file.exists():
            with open(self.log_file, "r") as f:
                for line in f:
                    if line.strip():
                        runs.append(json.loads(line))
        return runs

    def export_best_config(self, output_path: str) -> None:
        """Export best config for full training."""
        if not self.best_result:
            print("[log] No best result to export")
            return

        export = {
            "config": self.best_result.config,
            "score": self.best_result.score,
            "run_id": self.best_result.run_id,
            "session_id": self.session_id,
            "exported_at": datetime.now().isoformat(),
        }

        with open(output_path, "w") as f:
            json.dump(export, f, indent=2)

        print(f"[log] Exported best config to {output_path}")

    def mark_complete(self) -> None:
        """Mark session as naturally complete (all runs finished or limits reached)."""
        state = {}
        if self.state_file.exists():
            with open(self.state_file, "r") as f:
                state = json.load(f)
        state["status"] = "complete"
        state["completed_at"] = datetime.now().isoformat()
        with open(self.state_file, "w") as f:
            json.dump(state, f, indent=2)

    def mark_stopped(self) -> None:
        """Mark session as manually stopped by the user."""
        state = {}
        if self.state_file.exists():
            with open(self.state_file, "r") as f:
                state = json.load(f)
        state["status"] = "stopped"
        state["completed_at"] = datetime.now().isoformat()
        with open(self.state_file, "w") as f:
            json.dump(state, f, indent=2)

    def set_adaptive_criterion(
        self,
        text: str,
        source: str = "adaptive",
        category: Optional[str] = None,
        configured_category: Optional[str] = None,
    ) -> None:
        """Store the active criterion in state.json for UI display.

        `source` is "adaptive" (generated this session) or "custom" (supplied
        by the user). `category` is the criteria key the rubric's own header
        claims; `configured_category` is what settings asked for. The UI
        compares the two so a mismatched rubric is visible rather than silent.
        """
        self.adaptive_criterion = text
        self.criterion_source = source
        self.criterion_category = category
        self.configured_category = configured_category
        self._write_state()

    def set_analysis(self, text: str) -> None:
        """Write LLM analysis text into state.json."""
        state = {}
        if self.state_file.exists():
            with open(self.state_file, "r") as f:
                state = json.load(f)
        state["analysis"] = text
        with open(self.state_file, "w") as f:
            json.dump(state, f, indent=2)


def print_run_summary(result: RunResult) -> None:
    """Print a human-readable summary of a run."""
    print(f"\n{'='*60}")
    print(f"Run {result.run_id} | {result.config_hash}")
    print(f"{'='*60}")
    print(f"Score: {result.score:.2f}/10")
    print(f"Training time: {result.training_time_seconds:.1f}s")

    config = result.config
    lora = config.get("lora", {})
    training = config.get("training", {})

    print(f"\nLoRA: r={lora.get('r')}, alpha={lora.get('alpha')}, dropout={lora.get('dropout')}")
    print(f"Training: lr={training.get('learning_rate')}, bs={training.get('batch_size')}, "
          f"grad_accum={training.get('gradient_accumulation_steps')}")

    # Print sample outputs
    if result.samples:
        print(f"\n--- Sample Outputs ({len(result.samples)} samples) ---")
        for i, sample in enumerate(result.samples[:2]):  # First 2
            print(f"\n[{i+1}] Prompt: {sample.prompt[:100]}...")
            print(f"    Base: {sample.base_response[:100]}...")
            print(f"    Tuned: {sample.tuned_response[:100]}...")
            print(f"    Score: {sample.score}")

    if result.is_best:
        print("\n*** NEW BEST ***")

    print(f"{'='*60}\n")
