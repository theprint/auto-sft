"""AutoSFT Orchestrator — thin coordinator from prompt to fine-tuned model.

Chains together:
  1. Intent parsing (LLM judge) → ParsedIntent
  2. DatasetBuilder (HF search + gap analysis + data generation)
  3. AutoSFTLoop (training with hybrid search strategy)
  4. Model export (merge adapter into base weights)

Usage:
    python -m auto_sft.orchestrator "Summarize long conversations without losing details" \
        --model Qwen/Qwen2.5-3B
"""

import os
import sys
import json
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

from auto_sft.eval import DEFAULT_JUDGE_MODEL


@dataclass
class PipelineConfig:
    """Configuration for the full orchestrator pipeline."""
    user_prompt: str = ""

    # Model & training
    base_model: str = "Qwen/Qwen2.5-1.5B"
    max_runs: int = 20
    run_time_minutes: float = 5.0
    max_steps: int = 0  # Fixed steps per run (0 = use run_time_minutes wall-clock budget)
    eval_mode: str = "lm-judge"
    search_strategy: str = "hybrid"

    # Judge model, shared by intent parsing, the dataset builder and the search
    # loop so one pipeline run doesn't score against three different judges.
    eval_model: str = DEFAULT_JUDGE_MODEL

    # Data / dataset builder
    hf_search_limit: int = 20
    data_gen_enabled: bool = True
    data_gen_api_url: str = "http://10.0.0.150:8910"

    # Output
    output_dir: str = "runs/orchestrated"


@dataclass
class ParsedIntent:
    """Structured fine-tuning request."""
    task_description: str = ""
    domain_keywords: List[str] = field(default_factory=list)
    target_capabilities: List[str] = field(default_factory=list)
    model_size_preference: Optional[int] = None


@dataclass
class PipelineResult:
    """Outcome of a full pipeline run."""
    session_dir: str = ""
    dataset_path: str = ""
    training_runs: int = 0
    best_score: float = 0.0
    exported_model: Optional[str] = None
    error: Optional[str] = None


class Orchestrator:
    """Thin coordinator — delegates to DatasetBuilder + AutoSFTLoop."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.session_dir = Path(config.output_dir) / ts
        self.session_dir.mkdir(parents=True, exist_ok=True)

        # Persist pipeline config for reproducibility
        with open(self.session_dir / "pipeline_config.json", "w") as f:
            json.dump({k: str(v) if isinstance(v, (Path,)) else v
                       for k, v in vars(config).items()}, f, indent=2)

    # ── public entry point ────────────────────────────────────────

    def run(self) -> PipelineResult:
        print("=" * 60)
        print("AutoSFT Orchestrator")
        print(f"Session : {self.session_dir}")
        print(f"Prompt  : {self.config.user_prompt[:80]}…")
        print(f"Model   : {self.config.base_model}")
        print("=" * 60)

        result = PipelineResult(session_dir=str(self.session_dir))

        try:
            # Phase 1 — parse intent
            intent = self._parse_intent()

            # Phase 2-4 — delegate to DatasetBuilder
            build_result = self._build_dataset(intent)
            result.dataset_path = build_result.dataset_path

            if not Path(result.dataset_path).exists():
                raise RuntimeError("Dataset builder produced no output")

            # Phase 5 — training loop
            train_stats = self._run_training_loop(result.dataset_path)
            result.training_runs = train_stats.get("runs", 0)
            result.best_score = train_stats.get("best_score", 0.0)

            # Phase 6 — export merged model
            exported = self._export_model()
            if exported:
                print(f"\n[Export] Final model → {exported}")
                result.exported_model = exported

        except Exception as e:
            import traceback
            traceback.print_exc()
            result.error = str(e)

        # Summary
        elapsed_s = (time.time() - self._start_time) if hasattr(self, "_start_time") else 0
        summary = {
            "prompt": self.config.user_prompt[:200],
            "dataset_path": result.dataset_path,
            "training_runs": result.training_runs,
            "best_score": round(result.best_score, 3),
            "exported_model": result.exported_model or "(none)",
            "error": result.error or "(none)",
        }
        with open(self.session_dir / "pipeline_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'='*60}")
        print("Pipeline complete" if not result.error else "Pipeline FAILED — see error above")
        print(f"Time    : {elapsed_s:.0f}s")
        print(f"Session : {result.session_dir}/pipeline_summary.json")
        print("=" * 60)

        return result

    # ── phase helpers ─────────────────────────────────────────────

    def _parse_intent(self) -> ParsedIntent:
        """Use LLM judge to extract structured intent from user prompt."""
        try:
            from auto_sft.eval import Evaluator, EvalConfig

            api_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            api_key = os.environ.get("OPENAI_API_KEY") or ""

            evaluator = Evaluator(EvalConfig(
                base_url=api_base, api_key=api_key, model=self.config.eval_model))

            prompt_text = (
                f"Analyze this fine-tuning request. Respond with ONLY valid JSON "
                f"(no markdown):\n\n{self.config.user_prompt}\n\n{{\n"
                f'  "task_description": "...",\n'
                f'  "domain_keywords": ["k1","k2"],\n'
                f'  "target_capabilities": ["c1","c2"],\n'
                f'  "model_size_preference": null\n}}')

            resp = evaluator.client.chat.completions.create(
                model=evaluator.config.model,
                messages=[{"role": "user", "content": prompt_text}],
                temperature=0.1, max_tokens=300)

            text = resp.choices[0].message.content.strip()
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]

            parsed = json.loads(text)
            intent = ParsedIntent(
                task_description=parsed.get("task_description", self.config.user_prompt),
                domain_keywords=parsed.get("domain_keywords", []),
                target_capabilities=parsed.get("target_capabilities", []),
                model_size_preference=parsed.get("model_size_preference"),
            )

        except Exception as e:
            print(f"[Intent] LLM parse failed ({e}) — using raw prompt")
            intent = ParsedIntent(
                task_description=self.config.user_prompt,
                domain_keywords=[], target_capabilities=[])

        with open(self.session_dir / "parsed_intent.json", "w") as f:
            json.dump(vars(intent), f, indent=2)

        return intent

    def _build_dataset(self, intent: ParsedIntent) -> object:
        """Delegate HF search + gap analysis + data generation to DatasetBuilder."""
        from auto_sft.dataset_builder import DatasetBuilder, BuilderConfig

        builder_cfg = BuilderConfig(
            task_description=intent.task_description,
            domain_keywords=intent.domain_keywords or [],
            output_dir=str(self.session_dir / "data_build"),
            hf_search_limit=self.config.hf_search_limit,
            data_gen_enabled=self.config.data_gen_enabled,
            data_gen_api_url=self.config.data_gen_api_url,
            eval_model=self.config.eval_model,
        )

        builder = DatasetBuilder(builder_cfg)
        build_result = builder.build()  # returns BuildResult with dataset_path

        return build_result

    def _run_training_loop(self, train_data: str) -> dict:
        """Configure and run the AutoSFT training loop."""
        from auto_sft.loop import LoopConfig, AutoSFTLoop
        from auto_sft.params import generate_hybrid_config, generate_random_config

        lc = LoopConfig(
            base_model=self.config.base_model,
            train_data=train_data,
            run_time_minutes=self.config.run_time_minutes,
            max_steps=self.config.max_steps,
            max_runs=self.config.max_runs,
            eval_mode=self.config.eval_mode,
            eval_model=self.config.eval_model,
            output_dir=str(self.session_dir / "training"),
        )

        loop = AutoSFTLoop(lc)

        # Track best config for exploitation phase
        best_config = None  # type: ignore[var-annotated]

        def make_generator():
            def generator():
                nonlocal best_config
                run_num = loop.logger.run_count + 1
                if self.config.search_strategy == "hybrid":
                    return generate_hybrid_config(
                        run_number=run_num,
                        best_config=best_config,
                        threshold=3,
                    )
                return generate_random_config(seed=42)
            return generator

        # Hook into logger for best-config tracking
        orig_log = loop.logger.log_run
        def track_best(result):
            nonlocal best_config
            orig_log(result)
            if result.is_best:
                try:
                    from auto_sft.params import ExperimentConfig
                    best_config = ExperimentConfig.from_dict(result.config)
                except Exception as e:
                    print(f"[Track] {e}")

        loop.logger.log_run = track_best  # type: ignore[attr-defined]

        # Run
        self._start_time = time.time()
        try:
            loop.run(make_generator())
        except KeyboardInterrupt:
            print("\n[Training] Interrupted by user")

        summary = loop.logger.get_summary()
        return {
            "runs": summary["run_count"],
            "best_score": summary["best_score"],
        }

    def _export_model(self) -> Optional[str]:
        """Merge best adapter into base model and save."""
        training_dir = self.session_dir / "training"
        if not training_dir.exists():
            return None

        # Find session sub-dir (auto-generated timestamped dir inside training/)
        session_dirs = sorted(training_dir.iterdir())
        if not session_dirs:
            print("[Export] No training sessions found")
            return None

        state_file = session_dirs[-1] / "state.json"
        if not state_file.exists():
            print("[Export] state.json missing — cannot identify best run")
            return None

        with open(state_file) as f:
            state = json.load(f)

        best_run_id = state.get("best_run_id")
        if not best_run_id:
            print("[Export] No best_run_id recorded")
            return None

        adapter_dir = session_dirs[-1] / f"run_{best_run_id}"
        if not (adapter_dir / "adapter_model.bin").exists():
            print(f"[Export] Adapter missing at {adapter_dir}")
            return None

        # Merge & save
        output_path = self.session_dir / "final_model_merged"

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel

            print("[Export] Loading base model…")
            tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)
            model = AutoModelForCausalLM.from_pretrained(
                self.config.base_model, torch_dtype="auto", device_map="auto"
            )

            print(f"[Export] Merging adapter from run {best_run_id}…")
            peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
            merged = peft_model.merge_and_unload()

            merged.save_pretrained(str(output_path))
            tokenizer.save_pretrained(str(output_path))

        except Exception as e:
            print(f"[Export] Merge failed ({e})")
            return None

        return str(output_path)


# ── CLI entry point ───────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="AutoSFT Orchestrator")
    parser.add_argument("prompt", help="Description of desired model capabilities")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--max-runs", type=int, default=20)
    parser.add_argument("--run-time", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Fixed optimizer steps per run (0 = use --run-time wall-clock budget)")
    parser.add_argument("--eval-mode", choices=["lm-judge", "lm-eval"], default="lm-judge")
    parser.add_argument("--eval-model", default=DEFAULT_JUDGE_MODEL,
                        help="Judge model for intent parsing, gap analysis and scoring")
    parser.add_argument("--search", choices=["random", "hybrid"], default="hybrid")
    parser.add_argument("--no-data-gen", action="store_true")
    parser.add_argument("--output-dir", default="runs/orchestrated")

    args = parser.parse_args()

    config = PipelineConfig(
        user_prompt=args.prompt,
        base_model=args.model,
        max_runs=args.max_runs,
        run_time_minutes=args.run_time,
        max_steps=args.max_steps,
        eval_mode=args.eval_mode,
        eval_model=args.eval_model,
        search_strategy=args.search,
        data_gen_enabled=not args.no_data_gen,
        output_dir=args.output_dir,
    )

    result = Orchestrator(config).run()
    sys.exit(1 if result.error else 0)


if __name__ == "__main__":
    main()
