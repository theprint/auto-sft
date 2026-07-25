"""Main training loop for Auto-SFT."""

import os
import sys
import time
import signal
from dataclasses import dataclass
from typing import Optional, Callable
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

from .params import ExperimentConfig, config_hash
from .eval import (
    Evaluator, EvalConfig, load_eval_samples, generate_adaptive_criterion,
    criterion_category, criterion_matches, CRITERIA_DISPLAY_NAMES,
)
from .logger import RunLogger, RunResult, EvalSample, print_run_summary
from .data.loader import load_training_data


@dataclass
class LoopConfig:
    """Configuration for the training loop."""
    # Model
    base_model: str = "Qwen/Qwen2.5-0.5B"

    # Data
    train_data: str = "data/train.jsonl"
    eval_data: str = ""

    # Training engine: 'peft' (default, vanilla PEFT) or 'unsloth' (Unsloth-accelerated)
    engine: str = "peft"

    # Training
    # Per-run budget. If max_steps > 0, each run trains for exactly that many
    # optimizer steps (fast, deterministic — recommended for quick iteration).
    # Otherwise run_time_minutes acts as a real wall-clock budget enforced by a
    # callback that stops training once the time elapses.
    run_time_minutes: float = 5.0  # Wall-clock budget per run (used when max_steps <= 0)
    max_steps: int = 0             # Fixed optimizer steps per run (0 = use time budget)
    max_runs: int = 100
    max_total_hours: float = 8.0

    # Early stopping
    early_stop_runs: int = 12  # Stop if no improvement after X runs
    early_stop_minutes: float = 60.0  # Or after Y minutes

    # Evaluation
    eval_config: Optional[EvalConfig] = None
    eval_samples: int = 5
    eval_criteria: str = "conversational"  # Evaluation criteria template
    eval_model: str = "gpt-4o-mini"  # Model for evaluation
    eval_api_base: Optional[str] = None  # API base URL (defaults to env var)
    eval_api_key: Optional[str] = None  # API key (defaults to env var)

    # Output
    output_dir: str = "runs"
    seed: int = 42
    session_id: Optional[str] = None  # Optional session ID for web-initiated runs

    # Web UI
    web_port: int = 8765
    web_host: str = "0.0.0.0"  # Bind to all interfaces for LAN access

    # Custom criterion (skip adaptive generation when non-empty)
    custom_criterion: str = ""

    # Eval mode: "lm-judge" (default LLM-as-judge) or "lm-eval" (standardized benchmarks)
    eval_mode: str = "lm-judge"
    lm_eval_tasks: str = "arc_easy,arc_challenge,hellaswag,gsm8k,mmlu"

    # Trade speed for VRAM headroom. Off by default: on a 32GB card with small
    # models it only slows training (~25%). Enable for large models / long seqs.
    gradient_checkpointing: bool = False


class TimeBudgetCallback(TrainerCallback):
    """Stops training once a wall-clock budget elapses.

    Unlike a fixed max_steps, this measures real elapsed time so a configured
    "5 minutes" actually means 5 minutes regardless of per-step duration.
    """

    def __init__(self, max_seconds: float):
        self.max_seconds = max_seconds
        self.start = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self.start is not None and (time.time() - self.start) >= self.max_seconds:
            control.should_training_stop = True
        return control


class AutoSFTLoop:
    """Main training loop for automated LoRA SFT."""

    def __init__(self, config: LoopConfig):
        self.config = config
        self.logger = RunLogger(config.output_dir, config.session_id)
        self.logger.set_limits(config.max_runs, config.max_total_hours)

        # Initialize evaluator
        if config.eval_config:
            self.evaluator = Evaluator(config.eval_config)
        else:
            # Build eval config from LoopConfig fields
            api_base = config.eval_api_base or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            api_key = config.eval_api_key or os.environ.get("OPENAI_API_KEY")
            
            self.evaluator = Evaluator(EvalConfig(
                base_url=api_base,
                api_key=api_key,
                model=config.eval_model,
                criteria=config.eval_criteria,
                num_samples=config.eval_samples,
            ))

        # Criterion: use custom override if provided, otherwise auto-generate
        if config.custom_criterion:
            self.evaluator.criteria_prompt = config.custom_criterion
            claimed = criterion_category(config.custom_criterion)
            self.logger.set_adaptive_criterion(
                config.custom_criterion,
                source="custom",
                category=claimed,
                configured_category=config.eval_criteria,
            )
            print("[loop] Using user-provided custom criterion")
            # A custom criterion overrides --eval-criteria entirely. When the two
            # disagree the search silently optimises for the wrong objective, so
            # say so loudly rather than burying it.
            if not criterion_matches(config.custom_criterion, config.eval_criteria):
                want = CRITERIA_DISPLAY_NAMES.get(config.eval_criteria, config.eval_criteria)
                got  = CRITERIA_DISPLAY_NAMES.get(claimed, claimed)
                print("[loop] " + "!" * 60)
                print(f"[loop] WARNING: criterion mismatch — scoring on '{got}', "
                      f"but --eval-criteria is '{want}'.")
                print(f"[loop] The custom criterion wins. Every run this session will be "
                      f"judged on '{got}'.")
                print("[loop] " + "!" * 60)
        else:
            print(f"[loop] Generating dataset-adapted criterion for '{config.eval_criteria}'...")
            try:
                import itertools
                raw = load_training_data(config.train_data)
                # Cap at 200 entries to avoid loading huge datasets into memory
                entries = list(itertools.islice(raw, 200))
                adaptive = generate_adaptive_criterion(
                    client=self.evaluator.client,
                    model=config.eval_model,
                    dataset_entries=entries,
                    criteria_name=config.eval_criteria,
                )
                self.evaluator.criteria_prompt = adaptive
                self.logger.set_adaptive_criterion(
                    adaptive,
                    source="adaptive",
                    category=criterion_category(adaptive),
                    configured_category=config.eval_criteria,
                )
                print("[loop] Adaptive criterion active")
            except Exception as e:
                print(f"[loop] Adaptive criterion generation failed, using default: {e}")

        # State
        self.should_stop = False
        self.user_stopped = False   # True only when user explicitly requests stop
        self.runs_without_improvement = 0
        self.start_time: Optional[float] = None
        self.last_improvement_time: Optional[float] = None

        # Session-level caches — this data is identical for every run in a session,
        # so paying to recompute it per run just slows the search down.
        self._dataset_cache: dict = {}            # max_seq_length -> tokenized Dataset
        self._eval_prompts: Optional[list] = None  # [(input, expected), ...]
        self._base_responses: Optional[list] = None  # base model outputs for eval prompts

        # TF32 gives a free matmul speedup on Ampere+ GPUs with negligible
        # precision impact for training.
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Handle Ctrl+C gracefully
        signal.signal(signal.SIGINT, self._handle_interrupt)

    def _handle_interrupt(self, signum, frame):
        """Handle Ctrl+C / SIGTERM to finish current run and stop."""
        print("\n[interrupt] Finishing current run and stopping...")
        self.should_stop = True
        self.user_stopped = True

    def run(self, config_generator: Callable[[], ExperimentConfig]) -> None:
        """Run the optimization loop."""
        print(f"\n{'#'*60}")
        print(f"Auto-SFT Loop")
        print(f"{'#'*60}")
        print(f"Base model: {self.config.base_model}")
        if self.config.max_steps and self.config.max_steps > 0:
            print(f"Budget: {self.config.max_steps} steps/run")
        else:
            print(f"Budget: {self.config.run_time_minutes} min/run (wall-clock)")
        print(f"Max runs: {self.config.max_runs}")
        print(f"Max total time: {self.config.max_total_hours} hours")
        print(f"Early stop: {self.config.early_stop_runs} runs or {self.config.early_stop_minutes} min without improvement")
        print(f"Web UI: http://<your-ip>:{self.config.web_port}")
        print(f"{'#'*60}\n")

        self.start_time = time.time()
        self.last_improvement_time = self.start_time

        run_id = 0
        while not self.should_stop:
            run_id += 1

            # Check stop flag file (created by web UI)
            stop_flag = Path(self.config.output_dir) / self.logger.session_id / "stop.flag"
            if stop_flag.exists():
                print(f"[loop] Stop flag detected, finishing after current run")
                self.should_stop = True
                self.user_stopped = True

            # Check max runs
            if run_id > self.config.max_runs:
                print(f"[loop] Max runs ({self.config.max_runs}) reached")
                break

            # Check max total time
            elapsed_hours = (time.time() - self.start_time) / 3600
            if elapsed_hours >= self.config.max_total_hours:
                print(f"[loop] Max time ({self.config.max_total_hours}h) reached")
                break

            # Check early stopping
            time_since_improvement = time.time() - self.last_improvement_time
            if self.runs_without_improvement >= self.config.early_stop_runs:
                print(f"[loop] Early stop: {self.config.early_stop_runs} runs without improvement")
                break
            if time_since_improvement / 60 >= self.config.early_stop_minutes:
                print(f"[loop] Early stop: {self.config.early_stop_minutes} min without improvement")
                break

            # Generate config
            exp_config = config_generator()
            config_str = config_hash(exp_config)

            print(f"\n[loop] Starting run {run_id} (config: {config_str})")
            
            # Mark run as started for web UI
            self.logger.start_run(run_id)

            # Run training
            try:
                result = self._run_single(run_id, exp_config)
                self.logger.log_run(result)
                print_run_summary(result)

                # Track improvement
                if result.is_best:
                    self.runs_without_improvement = 0
                    self.last_improvement_time = time.time()
                else:
                    self.runs_without_improvement += 1

                # Feature 5: stop if perfect score
                if self.logger.best_score >= 10.0:
                    print(f"[loop] Perfect score (10/10) achieved — stopping early.")
                    self.should_stop = True
                    break

            except Exception as e:
                print(f"[loop] Run {run_id} failed: {e}")
                import traceback
                traceback.print_exc()

                # Log failed run
                self.logger.log_run(RunResult(
                    run_id=run_id,
                    config_hash=config_str,
                    config=exp_config.to_dict(),
                    score=0.0,
                    score_details=[],
                    samples=[],
                    judge_model=self.config.eval_model,
                    training_time_seconds=0.0,
                    timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                    error=str(e),
                ))

        # Done
        self._finish()

    def _run_single(self, run_id: int, config: ExperimentConfig) -> RunResult:
        """Run a single training + evaluation cycle."""
        start = time.time()

        # Detect device and set appropriate dtype
        if torch.backends.mps.is_available():
            device = "mps"
            dtype = torch.float16  # Try fp16 with gradient checkpointing
        elif torch.cuda.is_available():
            device = "cuda"
            # bf16 is preferred on GPUs that support it (Ampere and newer):
            # same speed as fp16 but wider dynamic range, no loss-scaling issues.
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            device = "cpu"
            dtype = torch.float32
            print("=" * 70)
            print("[WARN] No GPU detected — training will run on CPU (10-100x slower).")
            print("[WARN] If this machine has an NVIDIA GPU, your torch build is likely")
            print("[WARN] CPU-only (check: python -c \"import torch; print(torch.__version__)\").")
            print("[WARN] Install a CUDA build, e.g.:")
            print("[WARN]   pip install torch --index-url https://download.pytorch.org/whl/cu128")
            print("=" * 70)

        # Load eval samples — auto-split from training data if no eval file given.
        # Cached: identical for every run in the session.
        if self._eval_prompts is None:
            if self.config.eval_data:
                print(f"[eval] Loading eval samples from {self.config.eval_data}...")
                self._eval_prompts = load_eval_samples(self.config.eval_data, self.config.eval_samples)
            else:
                print(f"[eval] No eval data configured — sampling last examples from training data...")
                from .data.loader import load_training_data as _load_all
                all_data = _load_all(self.config.train_data)
                first = max(0, len(all_data) - self.config.eval_samples)
                self._eval_prompts = []
                for i in range(first, len(all_data)):
                    entry = all_data[i]
                    instruction = entry.get("instruction", "")
                    inp = entry.get("input", "")
                    full_input = f"{instruction}\n{inp}".strip() if inp else instruction
                    self._eval_prompts.append((full_input, entry.get("output", "")))
        eval_prompts = self._eval_prompts

        # Load base model for before-training responses
        print(f"[base] Loading base model for comparison...")
        use_unsloth = self.config.engine == "unsloth"

        if use_unsloth:
            from unsloth import FastLanguageModel
            print("[loop] Using Unsloth training engine")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.config.base_model,
                max_seq_length=config.training.max_seq_length,
                dtype=None,  # None = Unsloth picks best dtype for hardware
                load_in_4bit=config.training.load_in_4bit,
            )
            # Unsloth may return a multimodal Processor whose patched __call__
            # tries to decode long base64-ish strings as images. Use the inner
            # text tokenizer for encoding; keep the outer one for chat templates.
            encode_tok = getattr(tokenizer, "tokenizer", tokenizer)
        else:
            tokenizer = AutoTokenizer.from_pretrained(self.config.base_model, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id
            model = AutoModelForCausalLM.from_pretrained(
                self.config.base_model,
                dtype=dtype,
                device_map=device,
                trust_remote_code=True,
            )
            encode_tok = tokenizer

        # Generate base model responses (before training).
        # Cached: the base model and eval prompts never change within a session,
        # so generating these once instead of every run saves minutes per run.
        if self._base_responses is None:
            print(f"[base] Generating base model responses (once per session)...")
            if use_unsloth:
                FastLanguageModel.for_inference(model)  # fast generation mode
            base_responses = []
            model.eval()
            with torch.no_grad():
                for prompt, expected in eval_prompts:
                    if tokenizer.chat_template is not None:
                        formatted = tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=False, add_generation_prompt=True,
                        )
                    else:
                        formatted = prompt
                    inputs = encode_tok(formatted, return_tensors="pt").to(device)
                    prompt_len = inputs["input_ids"].shape[1]
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=256,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        repetition_penalty=1.1,
                    )
                    new_tokens = outputs[0][prompt_len:]
                    base_responses.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
            self._base_responses = base_responses
        base_responses = self._base_responses

        # Apply LoRA — different path per engine
        if use_unsloth:
            # Undo inference mode BEFORE the PEFT wrap: for_training deletes the
            # generation flags set by for_inference, and once the model is
            # wrapped it can no longer find them (AttributeError). Symmetric
            # calls on the same object; safe no-op if inference mode never set.
            try:
                FastLanguageModel.for_training(model)
            except AttributeError:
                pass
            model = FastLanguageModel.get_peft_model(
                model,
                r=config.lora.r,
                target_modules=config.lora.target_modules,
                lora_alpha=config.lora.alpha if config.lora.alpha else config.lora.r * 2,
                lora_dropout=config.lora.dropout,
                bias="none",
                use_gradient_checkpointing=(
                    "unsloth" if self.config.gradient_checkpointing else False
                ),
                random_state=config.seed,
            )
            print("[train] Unsloth LoRA applied")
        else:
            if self.config.gradient_checkpointing:
                # Trades ~25% training speed for VRAM headroom
                model.gradient_checkpointing_enable()

            # Apply LoRA via PEFT
            lora_config = LoraConfig(**config.lora.to_peft_config())
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

        # Load training data
        print(f"[train] Loading data from {self.config.train_data}")
        train_dataset = self._load_dataset(self.config.train_data, tokenizer, config.training.max_seq_length)

        # Decide the per-run budget: a fixed step count (deterministic, preferred
        # for fast iteration) or a real wall-clock time budget enforced by a callback.
        training_kwargs = config.training.to_training_args()
        callbacks = []
        if self.config.max_steps and self.config.max_steps > 0:
            # Fixed step count. warmup_ratio resolves against this finite horizon.
            step_arg = self.config.max_steps
            budget_desc = f"{step_arg} steps (fixed max_steps)"
        else:
            # Time-budgeted. HF needs a finite step horizon for the LR scheduler,
            # but we don't know how many steps fit in the time window — so give it a
            # large horizon and let the wall-clock callback be the real limiter.
            # With a huge horizon, warmup_ratio would stretch past the whole run and
            # the LR would never ramp up, so pin warmup to a small explicit count.
            step_arg = 1_000_000
            training_kwargs.pop("warmup_ratio", None)
            training_kwargs["warmup_steps"] = 10
            callbacks.append(TimeBudgetCallback(self.config.run_time_minutes * 60))
            budget_desc = f"up to {self.config.run_time_minutes} min (wall-clock budget)"

        # Training arguments
        output_dir = Path(self.config.output_dir) / self.logger.session_id / f"run_{run_id}"
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            **training_kwargs,
            max_steps=step_arg,
            logging_steps=10,
            save_strategy="no",
            fp16=(device == "cuda" and dtype == torch.float16),
            bf16=(device == "cuda" and dtype == torch.bfloat16),
            report_to="none",
            seed=config.seed,
        )

        # Train
        print(f"[train] Training for {budget_desc}...")
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=DataCollatorForLanguageModeling(encode_tok, mlm=False),
            callbacks=callbacks,
        )
        trainer.train()

        training_time = time.time() - start

        # Generate tuned model responses (after training)
        print(f"[eval] Generating tuned model responses...")
        if use_unsloth:
            try:
                FastLanguageModel.for_inference(model)
            except AttributeError:
                pass  # generation still works without fast-inference mode
        tuned_responses = []
        model.eval()
        with torch.no_grad():
            for prompt, expected in eval_prompts:
                if tokenizer.chat_template is not None:
                    formatted = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False, add_generation_prompt=True,
                    )
                else:
                    formatted = prompt
                inputs = encode_tok(formatted, return_tensors="pt").to(device)
                prompt_len = inputs["input_ids"].shape[1]
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                )
                new_tokens = outputs[0][prompt_len:]
                tuned_responses.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())

        # Build samples with before/after
        samples_with_responses = []
        for i, ((prompt, expected), base_resp, tuned_resp) in enumerate(zip(eval_prompts, base_responses, tuned_responses)):
            samples_with_responses.append((prompt, tuned_resp))

        # Score — dispatch based on eval mode
        if self.config.eval_mode == "lm-eval":
            score, details, eval_samples = self._score_lm_eval(
                model, tokenizer, device, config.training.max_seq_length, run_id, str(output_dir)
            )
            del model
        else:
            # Free the trained model BEFORE calling the judge. On a single-GPU
            # box the judge is often a large local model (e.g. LM Studio on the
            # same machine): if we sit on ~13GB of VRAM while it loads, it
            # spills into shared memory and every score takes minutes instead
            # of seconds. All we need from this run is already in
            # samples_with_responses.
            del model, trainer
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Default: LLM-as-judge (existing path)
            score, details = self.evaluator.score_batch(samples_with_responses)

            # Build EvalSample objects
            eval_samples = []
            for i, ((prompt, expected), base_resp, tuned_resp) in enumerate(zip(eval_prompts, base_responses, tuned_responses)):
                sample_score = details[i][0] if i < len(details) else 0.0
                judge_raw = details[i][1] if i < len(details) else ""
                eval_samples.append(EvalSample(
                    prompt=prompt,
                    base_response=base_resp,
                    tuned_response=tuned_resp,
                    score=sample_score,
                    judge_raw=judge_raw,
                ))

        # Clean up (model already deleted in both scoring branches above)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return RunResult(
            run_id=run_id,
            config_hash=config_hash(config),
            config=config.to_dict(),
            score=score,
            score_details=details,
            samples=eval_samples,
            training_time_seconds=training_time,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            judge_model=self.config.eval_model,
        )

    def _load_dataset(self, path: str, tokenizer, max_length: int) -> Dataset:
        """Load and tokenize dataset using the data loader module.

        Cached per max_seq_length: the tokenized result is identical for every
        run using the same sequence length, and there are only a few possible
        lengths in the search space.
        """
        if max_length in self._dataset_cache:
            print(f"[train] Using cached tokenized dataset (max_length={max_length})")
            return self._dataset_cache[max_length]

        # Load normalized dataset
        dataset = load_training_data(path, max_length=max_length)
        
        if len(dataset) == 0:
            raise ValueError(
                f"Training dataset is empty: {path}\n"
                f"The file exists but contains no valid examples.\n"
                f"Check that the dataset has instruction/output fields."
            )
        
        # Validate required columns exist
        required = {"instruction", "output"}
        missing = required - set(dataset.column_names)
        if missing:
            raise ValueError(
                f"Dataset at {path} is missing required columns: {missing}\n"
                f"Found columns: {dataset.column_names}\n"
                f"Expected format: {{instruction, input (optional), output}}"
            )
        
        # Format as conversation text using the model's chat template when available
        def format_text(example):
            instruction = example.get("instruction", "")
            inp = example.get("input", "")
            output = example.get("output", "")
            user_content = f"{instruction}\n{inp}".strip() if inp else instruction

            if tokenizer.chat_template is not None:
                text = tokenizer.apply_chat_template(
                    [
                        {"role": "user",      "content": user_content},
                        {"role": "assistant", "content": output},
                    ],
                    tokenize=False, add_generation_prompt=False,
                )
            else:
                if inp:
                    text = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{output}"
                else:
                    text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"

            return {"text": text}
        
        dataset = dataset.map(format_text, remove_columns=["instruction", "input", "output"])

        # Bypass unsloth's multimodal Processor wrapper for plain-text encoding
        # (its patched __call__ tries to parse chat-templated text as images)
        enc = getattr(tokenizer, "tokenizer", tokenizer)

        def tokenize(examples):
            # No fixed padding here: the data collator pads each batch to its
            # longest member. Padding everything to max_length made the model
            # attend over walls of pad tokens — for short examples at
            # max_length=2048 that's most of the compute wasted.
            return enc(
                examples["text"],
                truncation=True,
                max_length=max_length,
            )

        tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
        self._dataset_cache[max_length] = tokenized
        return tokenized

    def _score_lm_eval(
        self, model, tokenizer, device: str, max_seq_length: int, run_id: int, output_dir: str,
    ) -> tuple[float, list, list]:
        """Score using lm-eval benchmarks with vLLM backend.

        Merges the LoRA adapter into base weights for evaluation, then runs
        standardized benchmarks via benchmark_eval.py.

        Returns (score, details, eval_samples) compatible with RunResult.
        """
        try:
            from .benchmark_eval import BenchmarkEvaluator
        except ImportError as e:
            print(f"[eval] Fallback to LM-judge (reason: {e}) — no eval_samples available in lm-eval context")
            score, details = self.evaluator.score_batch([])
            return score, details, []

        import tempfile
        merged_path = Path(output_dir) / "merged_for_eval"

        # Merge LoRA adapter into base weights for lm-eval compatibility
        print(f"[eval] Merging LoRA adapter for lm-eval...")
        try:
            from peft import PeftModel
            if isinstance(model, PeftModel):
                merged_model = model.merge_and_unload()
            else:
                merged_model = model  # Already merged or not PEFT
            merged_model.save_pretrained(str(merged_path))
            tokenizer.save_pretrained(str(merged_path))
        except Exception as e:
            print(f"[eval] Fallback to LM-judge (reason: {e}) — no eval_samples available in lm-eval context")
            score, details = self.evaluator.score_batch([])
            return score, details, []

        # Run lm-eval benchmarks
        evaluator = BenchmarkEvaluator(
            tasks=self.config.lm_eval_tasks.split(","),
            timeout_minutes=30,
        )

        print(f"[eval] Running lm-eval benchmarks: {self.config.lm_eval_tasks}")
        results = evaluator.run(model_path=str(merged_path))

        # Clean up merged weights
        import shutil
        if merged_path.exists():
            shutil.rmtree(str(merged_path), ignore_errors=True)

        if not results or len(results) == 0:
            print("[eval] Fallback to LM-judge (reason: no benchmark scores returned) — no eval_samples available in lm-eval context")
            score, details = self.evaluator.score_batch([])
            return score, details, []

        # Convert lm-eval results (0-1 scale per task) to 0-10 composite score
        scores_list = [r.score for r in results.values()]
        avg_score_1_10 = sum(scores_list) / len(scores_list) * 10 if scores_list else 0.0

        # Build details and eval samples from benchmark results
        details = [[round(r.score * 10, 2), f"{r.task_name}: {r.score:.4f}"] for r in results.values()]
        eval_samples_out = [
            EvalSample(
                prompt=f"lm-eval: {r.task_name}",
                base_response="",
                tuned_response=f"Score: {r.score:.4f}, Stderr: {r.stderr_excerpt or 'N/A'}",
                score=round(r.score * 10, 2),
                judge_raw=r.raw_output if hasattr(r, 'raw_output') else "",
            )
            for r in results.values()
        ]

        print(f"[eval] lm-eval composite score: {avg_score_1_10:.2f}/10 "
              f"(mean of {len(scores_list)} tasks)")

        return avg_score_1_10, details, eval_samples_out

    def _finish(self) -> None:
        """Finish the loop and export results."""
        print(f"\n{'#'*60}")
        print(f"Auto-SFT Complete")
        print(f"{'#'*60}")

        summary = self.logger.get_summary()
        print(f"Total runs: {summary['run_count']}")
        print(f"Best score: {summary['best_score']:.2f}")
        print(f"Session dir: {summary['session_dir']}")

        if summary['best_config']:
            # Export best config
            export_path = Path(self.config.output_dir) / "best_config.json"
            self.logger.export_best_config(str(export_path))

        # Feature 6: generate end-of-session analysis if we have completed runs
        all_runs = self.logger.get_all_runs()
        completed_runs = [r for r in all_runs if not r.get("error")]
        if completed_runs:
            try:
                self._generate_analysis(completed_runs)
            except Exception as e:
                print(f"[loop] Analysis generation failed: {e}")

        if self.user_stopped:
            self.logger.mark_stopped()
        else:
            self.logger.mark_complete()

        print(f"{'#'*60}\n")

    def _generate_analysis(self, completed_runs: list) -> None:
        """Generate an LLM-written end-of-session analysis and save it."""
        print(f"[loop] Generating end-of-session analysis...")

        # Find best and worst runs
        best_run = max(completed_runs, key=lambda r: r.get("score", 0.0))
        worst_run = min(completed_runs, key=lambda r: r.get("score", 0.0))

        # Collect baseline (base model) scores from best run's score_details
        # score_details is a list of [score, raw] pairs stored as JSON lists
        baseline_info = ""
        if best_run.get("samples"):
            base_scores = [s.get("score", 0.0) for s in best_run["samples"]]
            baseline_info = (
                f"The best run's per-sample scores were: {base_scores}. "
                f"(Note: base model responses were recorded per sample but aggregated scores are not separately stored.)"
            )

        criteria = self.config.eval_criteria
        best_config = best_run.get("config", {})
        worst_config = worst_run.get("config", {})

        prompt = (
            f"You are analyzing the results of an automated LoRA fine-tuning experiment.\n\n"
            f"Evaluation criterion: '{criteria}'\n"
            f"Total completed runs: {len(completed_runs)}\n\n"
            f"Best run: score={best_run.get('score', 0.0):.2f}/10, "
            f"config={best_config}\n"
            f"Worst run: score={worst_run.get('score', 0.0):.2f}/10, "
            f"config={worst_config}\n"
            f"{baseline_info}\n\n"
            f"Write a single concise paragraph (4-6 sentences) that:\n"
            f"1. Compares the best fine-tuned result to the worst to summarise the range of improvement.\n"
            f"2. Assesses how well the '{criteria}' evaluation criterion appeared to work for this dataset.\n"
            f"3. Recommends whether to continue fine-tuning with more runs, adjust hyperparameters, "
            f"or try a different evaluation criterion.\n"
            f"Be specific and practical."
        )

        response = self.evaluator.client.chat.completions.create(
            model=self.evaluator.config.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
        )

        analysis_text = response.choices[0].message.content.strip()
        print(f"[loop] Analysis:\n{analysis_text}\n")

        # Save to analysis.txt
        analysis_path = self.logger.session_dir / "analysis.txt"
        with open(analysis_path, "w", encoding="utf-8") as f:
            f.write(analysis_text)
        print(f"[loop] Analysis saved to {analysis_path}")

        # Save to state.json via RunLogger
        self.logger.set_analysis(analysis_text)


def main():
    """CLI entry point."""
    import argparse
    import threading
    from pathlib import Path
    from dotenv import load_dotenv
    from .params import generate_random_config
    from .web import run_server

    # Load .env file from project root
    env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(env_path)

    parser = argparse.ArgumentParser(description="Auto-SFT: Automated LoRA SFT")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Base model")
    parser.add_argument("--train-data", default="data/train.jsonl", help="Training data path")
    parser.add_argument("--eval-data", default="", help="Evaluation data path (leave blank to auto-sample from training data)")
    parser.add_argument("--run-time", type=float, default=5.0,
                        help="Wall-clock minutes per run (used when --max-steps is 0)")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Fixed optimizer steps per run (0 = use --run-time wall-clock budget)")
    parser.add_argument("--max-runs", type=int, default=100, help="Maximum runs")
    parser.add_argument("--max-hours", type=float, default=8.0, help="Maximum total hours")
    parser.add_argument("--output", default="runs", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--web-port", type=int, default=8765, help="Web UI port")
    parser.add_argument("--web-host", default="0.0.0.0", help="Web UI host")
    parser.add_argument("--no-web", action="store_true", help="Disable web UI")
    parser.add_argument("--session-id", default=None, help="Session ID (auto-generated if not specified)")
    
    # Evaluation args
    parser.add_argument("--eval-criteria", default="conversational",
                       help="Evaluation criteria: conversational, helpful, anti_sycophantic, persona, task_accuracy, coherence, or custom prompt")
    parser.add_argument("--eval-model", default="gpt-4o-mini", help="Model for evaluation")
    parser.add_argument("--eval-api-base", default=None, help="Evaluation API base URL (defaults to OPENAI_BASE_URL env var)")
    parser.add_argument("--eval-api-key", default=None, help="Evaluation API key (defaults to OPENAI_API_KEY env var)")
    parser.add_argument("--eval-samples", type=int, default=5, help="Number of samples to evaluate per run")

    # Eval mode selection: LLM-as-judge or lm-eval benchmarks
    parser.add_argument("--eval-mode", choices=["lm-judge", "lm-eval"], default="lm-judge",
                       help="Evaluation backend: 'lm-judge' (OpenRouter LLM scoring) or 'lm-eval' (standardized benchmarks)")
    parser.add_argument("--lm-eval-tasks", default="arc_easy,arc_challenge,hellaswag,gsm8k,mmlu",
                       help="Comma-separated lm-eval tasks to run (only used with --eval-mode lm-eval)")

    # Training engine selection
    parser.add_argument("--early-stop-runs", type=int, default=12,
                        help="Stop if no improvement after N runs (0 = disabled)")
    parser.add_argument("--early-stop-hours", type=float, default=1.0,
                        help="Stop if no improvement after N hours (0 = disabled)")
    parser.add_argument("--custom-criterion", default="",
                        help="Path to a file containing a custom scoring criterion; "
                             "if provided, skips adaptive criterion generation")

    # Training engine selection
    parser.add_argument("--engine", choices=["peft", "unsloth"], default="peft",
                        help="Training engine: 'peft' (vanilla PEFT) or 'unsloth' (Unsloth-accelerated)")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Trade ~25%% training speed for VRAM headroom (for large models/long seqs)")

    # Search strategy
    parser.add_argument("--search", choices=["random", "hybrid"], default="random",
                        help="Search strategy: 'random' (pure random) or 'hybrid' (random→exploitation)")
    parser.add_argument("--exploit-threshold", type=int, default=3,
                        help="Number of random runs before switching to exploitation (hybrid mode only)")

    # VRAM routing
    parser.add_argument("--force-local", action="store_true",
                        help="Force training on local GPU regardless of model size")

    args = parser.parse_args()

    # Load custom criterion text from file if path provided
    custom_criterion_text = ""
    if args.custom_criterion:
        try:
            custom_criterion_text = Path(args.custom_criterion).read_text().strip()
        except Exception as e:
            print(f"[loop] Warning: could not read custom criterion file '{args.custom_criterion}': {e}")

    config = LoopConfig(
        base_model=args.model,
        train_data=args.train_data,
        eval_data=args.eval_data,
        engine=args.engine,
        run_time_minutes=args.run_time,
        max_steps=args.max_steps,
        max_runs=args.max_runs,
        max_total_hours=args.max_hours,
        output_dir=args.output,
        seed=args.seed,
        session_id=args.session_id,
        eval_criteria=args.eval_criteria,
        eval_model=args.eval_model,
        eval_api_base=args.eval_api_base,
        eval_api_key=args.eval_api_key,
        eval_samples=args.eval_samples,
        early_stop_runs=args.early_stop_runs if args.early_stop_runs > 0 else 10**9,
        early_stop_minutes=args.early_stop_hours * 60 if args.early_stop_hours > 0 else 10**9,
        web_port=args.web_port,
        web_host=args.web_host,
        custom_criterion=custom_criterion_text,
        eval_mode=args.eval_mode,
        lm_eval_tasks=args.lm_eval_tasks,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    print(f"[loop] Eval mode: {args.eval_mode}")

    # VRAM routing check — warn if model is too large for local GPU
    if not args.force_local:
        try:
            from .routing import get_model_param_count, should_route_remote, RoutingConfig
            rc = RoutingConfig(force_local=args.force_local)
            params_b = get_model_param_count(args.model)
            if should_route_remote(rc, params_b):
                print(f"[routing] Model {args.model} ({params_b}B params) exceeds local threshold "
                      f"({rc.local_threshold_billion}B). Remote Docker training not yet wired — "
                      f"consider --force-local or a smaller model.")
        except Exception as e:
            print(f"[routing] Routing check skipped: {e}")

    # Validate engine availability
    if args.engine == "unsloth":
        try:
            import unsloth  # noqa: F401
            print("[loop] Unsloth training engine loaded")
        except ImportError:
            raise RuntimeError(
                "Unsloth is not installed. Install with:\n"
                "    pip install unsloth\n"
                "Or use --engine peft for vanilla PEFT."
            )

    # Start web server in background thread
    if not args.no_web:
        web_thread = threading.Thread(
            target=run_server,
            args=(args.output, "config", args.web_host, args.web_port),
            daemon=True,
        )
        web_thread.start()
        print(f"[web] UI available at http://<your-ip>:{args.web_port}")

    loop = AutoSFTLoop(config)

    # Config generator — choose strategy based on --search flag
    import random
    from .params import generate_random_config, generate_hybrid_config
    effective_seed = random.randint(0, 2**31 - 1) if args.seed < 0 else args.seed
    print(f"[loop] Seed: {effective_seed}{' (randomly generated)' if args.seed < 0 else ''}")
    random.seed(effective_seed)

    # State for hybrid strategy — tracks best config across runs
    class HybridState:
        def __init__(self):
            self.best_config = None
            self.run_counter = 0

    hybrid_state = HybridState()

    if args.search == "hybrid":
        print(f"[loop] Search strategy: HYBRID (random → exploitation after {args.exploit_threshold} runs)")

        def config_generator():
            hybrid_state.run_counter += 1
            cfg = generate_hybrid_config(
                run_number=hybrid_state.run_counter,
                best_config=hybrid_state.best_config,
                threshold=args.exploit_threshold,
            )
            return cfg

    else:
        print(f"[loop] Search strategy: RANDOM")

        def config_generator():
            hybrid_state.run_counter += 1
            return generate_random_config()

    # Hook into loop to track best config for hybrid strategy
    original_log_run = loop.logger.log_run

    def tracking_log_run(result):
        original_log_run(result)
        if args.search == "hybrid":
            if result.is_best and not result.error:
                # Reconstruct ExperimentConfig from run result config dict
                from .params import ExperimentConfig, LoRAParams, TrainingParams
                d = result.config
                hybrid_state.best_config = ExperimentConfig(
                    lora=LoRAParams(**d["lora"]),
                    training=TrainingParams(**{k: v for k, v in d["training"].items() if not k.startswith("_")}),
                    seed=d.get("seed", 0),
                )
                print(f"[hybrid] New best config found (run {result.run_id}, score={result.score:.2f}) — exploitation will follow this region")

    loop.logger.log_run = tracking_log_run

    loop.run(config_generator)


if __name__ == "__main__":
    main()
