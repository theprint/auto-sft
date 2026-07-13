"""lm-eval benchmark runner with vLLM backend for VRAM-efficient evaluation."""

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class BenchmarkResult:
    """Structured result from a single lm-eval run."""
    model_path: str
    task_name: str
    score: float  # primary metric (usually accuracy)
    sample_count: int = 0
    stderr_excerpt: str = ""
    raw_output: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_path": self.model_path,
            "task_name": self.task_name,
            "score": self.score,
            "sample_count": self.sample_count,
            "stderr_excerpt": self.stderr_excerpt[:500],
        }


@dataclass
class BenchmarkComparison:
    """Delta between two benchmark runs (e.g., base vs fine-tuned)."""
    task: str
    baseline_score: float
    tuned_score: float
    delta: float

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "baseline_score": round(self.baseline_score, 4),
            "tuned_score": round(self.tuned_score, 4),
            "delta": round(self.delta, 4),
        }


DEFAULT_BENCHMARKS = [
    "mmlu",
    "gsm8k",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
]

# Safe default for RTX 5090 — PagedAttention keeps footprint well under 32GB
DEFAULT_GPU_MEMORY_UTILIZATION = 0.85


class BenchmarkEvaluator:
    """Wraps lm_eval CLI with vLLM backend for VRAM-efficient benchmarking."""

    def __init__(
        self,
        tasks: Optional[List[str]] = None,
        gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
        timeout_minutes: int = 30,
        cache_dir: str = "Q:\\datasets\\lm-eval-cache",
    ):
        self.tasks = tasks or list(DEFAULT_BENCHMARKS)
        self.gpu_memory_utilization = gpu_memory_utilization
        self.timeout_seconds = timeout_minutes * 60
        self.cache_dir = Path(cache_dir)

        # Verify lm_eval is installed at init time — fail fast with clear message
        if not self._check_installed():
            raise ImportError(
                "lm_eval is not installed. Install it with:\n"
                "    pip install lm_eval[vllm]\n"
                "Then ensure CUDA toolkit matches your PyTorch build."
            )

    def _check_installed(self) -> bool:
        """Check if lm_eval CLI is available."""
        return shutil.which("lm_eval") is not None

    def run(
        self,
        model_path: str,
        tasks: Optional[List[str]] = None,
        limit: int = 0,
    ) -> Dict[str, BenchmarkResult]:
        """Run benchmarks against a model. Returns dict of task_name → result."""
        eval_tasks = tasks or self.tasks

        # Build lm_eval command — vLLM backend with PagedAttention for VRAM safety
        cmd = [
            "lm_eval",
            "--model", "vllm",
            "--model_args", f"pretrained={model_path},dtype=bfloat16,gpu_memory_utilization={self.gpu_memory_utilization}",
            "--tasks", ",".join(eval_tasks),
            "--output_path", str(self.cache_dir),
            "--batch_size", "auto",
            "--log_level", "warning",
        ]

        if limit > 0:
            cmd.extend(["--limit", str(limit)])

        print(f"[eval] Running benchmarks on {model_path} via vLLM backend...")
        print(f"[eval] Tasks: {', '.join(eval_tasks)} | VRAM budget: {self.gpu_memory_utilization:.0%}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"lm_eval timed out after {self.timeout_seconds // 60} minutes on {model_path}. "
                f"This can happen with large models or slow storage. Try reducing tasks or increasing timeout."
            ) from exc

        # Parse JSON output from lm_eval (written to stdout as a JSON blob at the end)
        results = self._parse_output(result.stdout, model_path)

        if result.stderr:
            stderr_lines = result.stderr.strip().split("\n")[-10:]  # last 10 lines for debugging
            print(f"[eval] lm_eval warnings/errors (last 10 lines):\n" + "\n".join(stderr_lines))

        return results

    def compare(
        self,
        base_model_path: str,
        tuned_model_path: str,
        tasks: Optional[List[str]] = None,
        limit: int = 0,
    ) -> List[BenchmarkComparison]:
        """Run benchmarks on both models and return per-task delta."""
        baseline_results = self.run(base_model_path, tasks=tasks, limit=limit)
        tuned_results = self.run(tuned_model_path, tasks=tasks, limit=limit)

        comparisons: List[BenchmarkComparison] = []
        for task in tasks or self.tasks:
            base_score = baseline_results.get(task)
            tuned_score = tuned_results.get(task)
            if base_score and tuned_score:
                delta = tuned_score.score - base_score.score
                comparisons.append(BenchmarkComparison(
                    task=task,
                    baseline_score=base_score.score,
                    tuned_score=tuned_score.score,
                    delta=delta,
                ))

        return comparisons

    def _parse_output(self, stdout: str, model_path: str) -> Dict[str, BenchmarkResult]:
        """Parse lm_eval JSON output into structured results."""
        results: Dict[str, BenchmarkResult] = {}

        # lm_eval outputs a JSON object to stdout with structure like:
        # {"results": {...}, "versions": {...}, "config": {...}}
        try:
            json_start = stdout.find("{")
            if json_start < 0:
                print(f"[eval] No JSON found in lm_eval output. Raw stdout:\n{stdout[:1000]}")
                return results

            data = json.loads(stdout[json_start:])
        except json.JSONDecodeError as e:
            print(f"[eval] Failed to parse lm_eval JSON: {e}")
            return results

        task_results = data.get("results", {})

        for task_name, metrics in task_results.items():
            # Primary metric is usually "acc" or "acc_norm" depending on the task
            score = (
                metrics.get("acc", 0.0)
                or metrics.get("acc_norm", 0.0)
                or metrics.get("acc_mutual_info", 0.0)
                or 0.0
            )

            # Convert percentage to decimal if lm_eval returned percentage (some tasks do)
            if isinstance(score, dict):
                score = score.get("value", 0.0)
            elif score > 1.0:
                score = score / 100.0  # normalize percentages

            results[task_name] = BenchmarkResult(
                model_path=model_path,
                task_name=task_name,
                score=float(score),
                sample_count=int(metrics.get("samples", 0)),
                raw_output={k: v for k, v in metrics.items() if not k.startswith("_")},
            )

        return results
