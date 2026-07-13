"""Full fine-tuning using the winning hyperparameter configuration from Auto-SFT search."""

import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


@dataclass
class FinetuneConfig:
    base_model: str
    train_data: str
    best_config: dict
    epochs: int
    output_dir: str = "finetuned"
    hf_token: str = ""
    eval_data: str = ""
    eval_samples: int = 5
    gguf_export: bool = False
    gguf_quant_levels: list = None  # e.g. ["Q4_K_M", "Q8_0"]
    hf_username: str = ""
    hf_model_name: str = ""
    hf_upload: bool = True  # upload merged model (and GGUF) to HuggingFace
    engine: str = "peft"    # 'peft' (vanilla PEFT) or 'unsloth' — must match the search engine
    gradient_checkpointing: bool = False  # same speed/VRAM tradeoff flag as the search


# ── Helpers ────────────────────────────────────────────────────────────────────

def _load_eval_prompts(eval_data: str, train_data: str, n: int) -> list:
    """Load eval prompts; falls back to last N rows of training data."""
    from .data.loader import load_training_data

    if eval_data:
        from .eval import load_eval_samples
        return load_eval_samples(eval_data, n)

    all_data = list(load_training_data(train_data))
    start = max(0, len(all_data) - n)
    result = []
    for entry in all_data[start:]:
        instruction = entry.get("instruction", "")
        inp = entry.get("input", "")
        full_input = f"{instruction}\n{inp}".strip() if inp else instruction
        result.append((full_input, entry.get("output", "")))
    return result


def _run_inference(model, tokenizer, prompts: list, max_new_tokens: int = 256) -> list:
    """Generate responses for a list of prompts."""
    model_device = next(model.parameters()).device
    # Bypass unsloth's multimodal Processor wrapper for plain-text encoding
    enc = getattr(tokenizer, "tokenizer", tokenizer)
    responses = []
    model.eval()
    with torch.no_grad():
        for prompt in prompts:
            if tokenizer.chat_template is not None:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True,
                )
            else:
                formatted = prompt
            inputs = enc(formatted, return_tensors="pt").to(model_device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            responses.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    return responses


# ── GGUF conversion ─────────────────────────────────────────────────────────────

LLAMA_CONVERT = Path("/opt/llama.cpp/convert_hf_to_gguf.py")
LLAMA_QUANTIZE_PATHS = [
    Path("/opt/llama.cpp/build/bin/llama-quantize"),
    Path("/opt/llama.cpp/build/bin/quantize"),
]


def _find_quantize_bin() -> Optional[Path]:
    for p in LLAMA_QUANTIZE_PATHS:
        if p.exists():
            return p
    return None


def _inject_mtp_tensors(merged_path: Path, base_model: str, write_state_fn=None) -> int:
    """Restore Multi-Token-Prediction (mtp.*) weights into the merged model.

    Qwen3.5-style models ship an MTP layer used for self-speculative decoding —
    a real inference-time speedup that llama.cpp/GGUF supports. But
    AutoModelForCausalLM doesn't load that layer (its weights are 'unexpected
    keys'), so a LoRA merge silently drops it. The config still declares
    `mtp_num_hidden_layers`, so llama.cpp expects the extra block and every GGUF
    fails to load with `missing tensor 'blk.N.attn_norm.weight'`.

    LoRA never adapts the MTP layer, so its weights are identical to the base
    checkpoint — we copy them in verbatim. Returns the number of tensors
    injected (0 if the model has no MTP layer or the copy could not be done).
    """
    import json
    import glob

    def _report(m: str):
        print(f"[finetune] {m}")
        if write_state_fn:
            write_state_fn({"gguf_status": m})

    cfg_path = merged_path / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception:
        return 0
    if not cfg.get("mtp_num_hidden_layers"):
        return 0  # not an MTP model — nothing to restore

    st_path = merged_path / "model.safetensors"
    if not st_path.exists():
        # Sharded save — updating the shard index is out of scope; skip rather
        # than risk a corrupt model. (Small models this tool targets are single-file.)
        _report("MTP restore skipped: model is sharded (expected single model.safetensors)")
        return 0

    try:
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from safetensors.torch import save_file, load_file
    except Exception as e:
        _report(f"MTP restore skipped: {e}")
        return 0

    _report("Restoring MTP layer from base model (preserves GGUF speculative decoding)…")
    try:
        base_dir = snapshot_download(base_model, allow_patterns=["*.safetensors"])
    except Exception as e:
        _report(f"MTP restore skipped: could not fetch base weights ({e})")
        return 0

    tensors = load_file(str(st_path))
    added = 0
    for shard in glob.glob(str(Path(base_dir) / "*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            for k in f.keys():
                if k.startswith("mtp.") and k not in tensors:
                    tensors[k] = f.get_tensor(k)
                    added += 1
    if added:
        save_file(tensors, str(st_path), metadata={"format": "pt"})
        _report(f"MTP layer restored ({added} tensors) — GGUFs keep speculative decoding")
    else:
        _report("MTP restore: no mtp.* tensors found in base (leaving model as-is)")
    return added


def _convert_to_gguf(merged_path: Path, gguf_dir: Path, quant_levels: list, write_state_fn,
                     base_model: str = "", model_name: str = "model") -> dict:
    """Convert a merged HF model to GGUF with the requested quantisation levels.

    Output files are named `<model_name>-GGUF-<level>.gguf` so they carry the
    model's identity (not a generic 'model-...') once downloaded.

    Returns a dict mapping quant level name → path string for successful outputs.
    Failures are logged but do not raise so the rest of the pipeline continues.
    """
    import subprocess

    gguf_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    if not LLAMA_CONVERT.exists():
        msg = f"llama.cpp convert script not found at {LLAMA_CONVERT} — skipping GGUF"
        print(f"[finetune] {msg}")
        write_state_fn({"gguf_status": f"ERROR: {msg}", "gguf_error": msg})
        return results

    # Restore MTP weights (Qwen3.5 etc.) so the GGUF is complete and loadable.
    if base_model:
        _inject_mtp_tensors(merged_path, base_model, write_state_fn)

    prefix = f"{model_name}-GGUF"

    # Step 1: F16 base conversion (required for quantisation)
    f16_path = gguf_dir / f"{prefix}-F16.gguf"
    write_state_fn({"phase": "gguf_conversion", "gguf_status": "Converting to F16 GGUF…"})
    print(f"[finetune] Converting to F16 GGUF: {f16_path}")
    try:
        proc = subprocess.run(
            ["python3", str(LLAMA_CONVERT), str(merged_path),
             "--outfile", str(f16_path), "--outtype", "f16"],
            capture_output=True, text=True, check=True,
        )
    except subprocess.CalledProcessError as e:
        err = (e.stderr or e.stdout or "no output")[-3000:]
        msg = f"F16 conversion failed: {err}"
        print(f"[finetune] GGUF {msg}")
        write_state_fn({"gguf_status": f"ERROR: {msg}", "gguf_error": msg})
        return results

    if "F16" in quant_levels:
        results["F16"] = str(f16_path)

    # Step 2: Quantise to each requested level
    quantize_bin = _find_quantize_bin()
    need_quant = [q for q in quant_levels if q != "F16"]
    if need_quant and quantize_bin is None:
        msg = "llama-quantize binary not found — only F16 GGUF produced"
        print(f"[finetune] {msg}")
        write_state_fn({"gguf_status": f"WARNING: {msg}", "gguf_error": msg})
    elif need_quant:
        for level in need_quant:
            out_path = gguf_dir / f"{prefix}-{level}.gguf"
            write_state_fn({"gguf_status": f"Quantising {level}…"})
            print(f"[finetune] Quantising {level}: {out_path}")
            try:
                subprocess.run(
                    [str(quantize_bin), str(f16_path), str(out_path), level],
                    capture_output=True, text=True, check=True,
                )
                results[level] = str(out_path)
            except subprocess.CalledProcessError as e:
                err = (e.stderr or e.stdout or "no output")[-1000:]
                print(f"[finetune] GGUF {level} quantisation failed: {err}")
                write_state_fn({"gguf_error": f"{level} failed: {err}"})

    # Remove the intermediate F16 file if the user didn't ask for it
    if "F16" not in quant_levels and f16_path.exists():
        f16_path.unlink()

    return results


# ── HuggingFace upload ──────────────────────────────────────────────────────────

def _fmt_bytes(n: int) -> str:
    if n >= 1_000_000_000: return f"{n/1e9:.1f} GB"
    if n >= 1_000_000:     return f"{n/1e6:.1f} MB"
    if n >= 1_000:         return f"{n/1e3:.1f} KB"
    return f"{n} B"


def _upload_to_hf(
    local_dir: Path,
    hf_token: str,
    repo_id: str,
    write_state_fn=None,
    retries: int = 3,
    base_delay: float = 30.0,
) -> bool:
    """Upload a directory to HuggingFace Hub one file at a time.

    Uploads metadata/config files first so the repo is immediately valid on HF,
    then large model/GGUF files last.  Progress is written to state after each
    file so the UI (and the HF repo) reflect real-time progress.

    Retries each individual file up to `retries` times before giving up and
    returning False.  Never raises.
    """
    import time
    from huggingface_hub import HfApi

    def _report(msg: str):
        print(f"[finetune] {msg}")
        if write_state_fn:
            write_state_fn({"hf_upload_status": msg})

    api = HfApi(token=hf_token)
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    except Exception as exc:
        _report(f"HF repo creation failed for '{repo_id}': {exc}")
        return False

    # Collect all files, sort so small metadata uploads first, large blobs last
    all_files = sorted(local_dir.rglob("*"), key=lambda p: p.stat().st_size if p.is_file() else 0)
    files = [p for p in all_files if p.is_file()]
    total = len(files)
    total_bytes = sum(p.stat().st_size for p in files)

    _report(f"Uploading {total} file(s) ({_fmt_bytes(total_bytes)}) to {repo_id}…")

    uploaded_bytes = 0
    for idx, file_path in enumerate(files, 1):
        size      = file_path.stat().st_size
        rel_path  = file_path.relative_to(local_dir).as_posix()
        pct       = int(uploaded_bytes / total_bytes * 100) if total_bytes else 0
        _report(f"Uploading {repo_id} — file {idx}/{total}: {rel_path} "
                f"({_fmt_bytes(size)})  [{pct}% of total]")

        for attempt in range(retries):
            try:
                api.upload_file(
                    path_or_fileobj=str(file_path),
                    path_in_repo=rel_path,
                    repo_id=repo_id,
                    repo_type="model",
                )
                break
            except Exception as exc:
                wait = base_delay * (2 ** attempt)
                if attempt < retries - 1:
                    _report(f"Upload of {rel_path} failed (attempt {attempt+1}/{retries}): {exc} "
                            f"— retrying in {wait:.0f}s…")
                    time.sleep(wait)
                else:
                    _report(f"Upload of {rel_path} failed after {retries} attempts: {exc}")
                    return False

        uploaded_bytes += size

    _report(f"Upload complete → {repo_id}  ({_fmt_bytes(total_bytes)})")
    return True


# ── Model card (README.md) ──────────────────────────────────────────────────────

def _write_model_card(output_dir: Path, config: "FinetuneConfig", is_gguf: bool = False) -> None:
    """Write a HuggingFace model card README.md into output_dir before upload."""
    import re

    # ── Derive a readable dataset label ────────────────────────────────────────
    train_data = config.train_data
    data_path  = Path(train_data)
    if data_path.suffix in (".json", ".jsonl", ".csv", ".tsv", ".parquet"):
        # Local file — use the filename stem, prettified
        data_label  = re.sub(r"[_\-]+", " ", data_path.stem).strip()
        datasets_tag = None          # local file, no HF dataset tag
    else:
        # Looks like a HF dataset ID (e.g. "tatsu-lab/alpaca")
        data_label  = re.sub(r"[_\-/]+", " ", train_data).strip()
        datasets_tag = train_data

    lora_cfg  = config.best_config.get("lora",     {})
    train_cfg = config.best_config.get("training", {})
    repo_id   = (f"{config.hf_username}/{config.hf_model_name}"
                 if config.hf_username else config.hf_model_name)
    model_title = config.hf_model_name or data_path.stem

    # ── YAML front-matter ──────────────────────────────────────────────────────
    fm = ["---", f"base_model: {config.base_model}"]
    if datasets_tag:
        fm += ["datasets:", f"- {datasets_tag}"]
    fm += [
        "tags:",
        "- fine-tuned",
        "- lora",
        "- sft",
        "- auto-sft",
        "language:",
        "- en",
        "library_name: transformers",
        "---",
    ]

    # ── Body ───────────────────────────────────────────────────────────────────
    gguf_note = " (GGUF)" if is_gguf else ""
    body = [
        "",
        f"# {model_title}{gguf_note}",
        "",
        (f"A fine-tuned version of [`{config.base_model}`](https://huggingface.co/{config.base_model}) "
         f"trained on **{data_label}** data using Auto-SFT "
         f"— an automated hyperparameter search and supervised fine-tuning pipeline."),
        "",
        (f"The base model was adapted to follow the style and content of the `{data_label}` dataset. "
         f"Expect improved performance on tasks similar to those represented in the training data."),
        "",
        "## Model Details",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Base model | `{config.base_model}` |",
        f"| Training data | `{train_data}` |",
        f"| Fine-tuning epochs | {config.epochs} |",
        f"| Fine-tuning date | {datetime.now().strftime('%Y-%m-%d')} |",
        f"| Fine-tuning method | LoRA (merged to full 16-bit) |",
        "",
        "## Training Hyperparameters",
        "",
        "### LoRA",
        "",
        "| Parameter | Value |",
        "|---|---|",
    ]
    for k, v in lora_cfg.items():
        body.append(f"| `{k}` | `{v}` |")

    body += [
        "",
        "### Training",
        "",
        "| Parameter | Value |",
        "|---|---|",
    ]
    for k, v in train_cfg.items():
        body.append(f"| `{k}` | `{v}` |")

    if is_gguf:
        quant_desc = {
            "Q2_K":   "2-bit — smallest size, lowest quality",
            "Q4_K_M": "4-bit medium — recommended for most use cases",
            "Q5_K_M": "5-bit medium — good quality/size balance",
            "Q6_K":   "6-bit — high quality",
            "Q8_0":   "8-bit — near-lossless, larger file",
            "F16":    "16-bit float — full precision",
        }
        body += [
            "",
            "## GGUF Files",
            "",
            ("These quantized GGUF files can be used directly with "
             "[llama.cpp](https://github.com/ggerganov/llama.cpp), "
             "[Ollama](https://ollama.com/), [LM Studio](https://lmstudio.ai/), "
             "and other compatible runtimes."),
            "",
            "| File | Description |",
            "|---|---|",
        ]
        for quant in (config.gguf_quant_levels or []):
            desc = quant_desc.get(quant, quant)
            body.append(f"| `{model_title}-GGUF-{quant}.gguf` | {desc} |")
    else:
        body += [
            "",
            "## Usage",
            "",
            "```python",
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            "",
            f'model     = AutoModelForCausalLM.from_pretrained("{repo_id}")',
            f'tokenizer = AutoTokenizer.from_pretrained("{repo_id}")',
            "```",
        ]

    body += [
        "",
        "---",
        "*Generated by Auto-SFT*",
    ]

    readme = "\n".join(fm + body) + "\n"
    readme_path = output_dir / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    print(f"[finetune] Model card written: {readme_path}")


# ── Progress callback ───────────────────────────────────────────────────────────

class ProgressCallback(TrainerCallback):
    """Writes live progress + loss history to state.json during training."""

    def __init__(self, state_file: Path, total_steps: int, epochs: int, base_state: dict):
        self.state_file = state_file
        self.total_steps = max(total_steps, 1)
        self.epochs = epochs
        self.loss: Optional[float] = None
        self.loss_history: list = []
        self._base = base_state  # carries samples/phase data set before training

    def _write(self, step: int, epoch: float, phase: str = "training"):
        state = {
            **self._base,
            "status": "running",
            "phase": phase,
            "current_step": step,
            "total_steps": self.total_steps,
            "current_epoch": round(epoch, 3),
            "total_epochs": self.epochs,
            "loss": self.loss,
            "loss_history": self.loss_history,
            "updated_at": datetime.now().isoformat(),
        }
        self.state_file.write_text(json.dumps(state, indent=2))

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.loss = logs["loss"]
            self.loss_history.append([state.global_step, round(self.loss, 5)])
        self._write(state.global_step, state.epoch or 0.0)

    def on_step_end(self, args, state, control, **kwargs):
        if (self.state_file.parent / "stop.flag").exists():
            control.should_training_stop = True

    def on_train_end(self, args, state, control, **kwargs):
        self._write(state.global_step, self.epochs, phase="merging")


# ── Main ───────────────────────────────────────────────────────────────────────

def run_finetune(config: FinetuneConfig) -> str:
    """Run full fine-tuning. Returns path to the saved merged model."""
    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    state_file = output_path / "state.json"

    if config.hf_token:
        os.environ["HF_TOKEN"] = config.hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = config.hf_token

    lora_cfg  = config.best_config.get("lora", {})
    train_cfg = config.best_config.get("training", {})
    max_seq_length = train_cfg.get("max_seq_length", 512)

    def write_state(patch: dict):
        current = json.loads(state_file.read_text()) if state_file.exists() else {}
        current.update(patch)
        current["updated_at"] = datetime.now().isoformat()
        state_file.write_text(json.dumps(current, indent=2))

    # GPU is mandatory — refuse to silently degrade to a CPU run that would
    # take days and produce a model trained under different numerics.
    if not torch.cuda.is_available():
        msg = (
            f"CUDA GPU required but not available in this environment "
            f"(torch {torch.__version__}, python {sys.executable}). "
            f"No CPU fallback. Launch from a CUDA-enabled torch install."
        )
        write_state({"status": "error", "phase": "setup", "error": msg})
        raise RuntimeError(msg)
    dtype = torch.bfloat16

    # Determine which optional phases are active
    gguf_quant_levels = config.gguf_quant_levels or []
    if config.gguf_export and not gguf_quant_levels:
        print("[finetune] GGUF export requested but no quantisation levels selected — skipping GGUF")
    if config.gguf_export and gguf_quant_levels and not LLAMA_CONVERT.exists():
        print(f"[finetune] GGUF export requested but llama.cpp not found at {LLAMA_CONVERT} — skipping GGUF")
        print("[finetune] Install llama.cpp and build convert_hf_to_gguf.py to enable GGUF export")
    do_gguf   = config.gguf_export and bool(gguf_quant_levels) and LLAMA_CONVERT.exists()
    do_upload = config.hf_upload and bool(config.hf_token and config.hf_username and config.hf_model_name)

    enabled_phases = ["setup", "base_inference", "training", "tuned_inference", "merging"]
    if do_gguf:
        enabled_phases.append("gguf_conversion")
    if do_upload:
        enabled_phases.append("hf_upload")
    enabled_phases.append("complete")

    # ── Phase 1: Setup ─────────────────────────────────────────────────────────
    write_state({
        "status": "running", "phase": "setup",
        "loss_history": [], "samples": [],
        "enabled_phases": enabled_phases,
    })

    use_unsloth = config.engine == "unsloth"

    if use_unsloth:
        from unsloth import FastLanguageModel
        print(f"[finetune] Using Unsloth training engine (same as search)")
        print(f"[finetune] Loading base model: {config.base_model}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config.base_model,
            max_seq_length=max_seq_length,
            dtype=None,  # None = Unsloth picks best dtype for hardware
            load_in_4bit=train_cfg.get("load_in_4bit", False),
        )
    else:
        print(f"[finetune] Loading tokenizer: {config.base_model}")
        tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True)
        print(f"[finetune] Loading base model: {config.base_model}")
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            dtype=dtype,
            device_map={"": 0},  # whole model on GPU 0 — no Accelerate offload
            trust_remote_code=True,
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ── Phase 2: Base model inference (before training) ────────────────────────
    write_state({"phase": "base_inference"})
    if use_unsloth:
        FastLanguageModel.for_inference(model)  # fast generation mode
    print(f"[finetune] Base inference ({config.eval_samples} samples)...")
    eval_prompts = _load_eval_prompts(config.eval_data, config.train_data, config.eval_samples)
    prompts_only = [p for p, _ in eval_prompts]
    base_responses = _run_inference(model, tokenizer, prompts_only)

    samples_partial = [
        {"prompt": p, "base_response": b, "tuned_response": ""}
        for p, b in zip(prompts_only, base_responses)
    ]

    # ── Phase 3: Apply LoRA and train ──────────────────────────────────────────
    write_state({"phase": "training", "samples": samples_partial})

    if use_unsloth:
        # Undo inference mode BEFORE the PEFT wrap: for_training deletes the
        # generation flags set by for_inference, and once the model is wrapped
        # it can no longer find them (AttributeError). Same sequence as loop.py.
        try:
            FastLanguageModel.for_training(model)
        except AttributeError:
            pass
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_cfg.get("r", 16),
            target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
            lora_alpha=lora_cfg.get("alpha", 32),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            bias="none",
            use_gradient_checkpointing="unsloth" if config.gradient_checkpointing else False,
        )
        print("[finetune] Unsloth LoRA applied")
    else:
        if config.gradient_checkpointing:
            # Trades ~25% training speed for VRAM headroom
            model.gradient_checkpointing_enable()
        model = get_peft_model(model, LoraConfig(
            r=lora_cfg.get("r", 16),
            lora_alpha=lora_cfg.get("alpha", 32),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
            bias="none",
            task_type="CAUSAL_LM",
        ))

    print(f"[finetune] Loading training data: {config.train_data}")
    from .data.loader import load_training_data
    raw = list(load_training_data(config.train_data))

    # Bypass unsloth's multimodal Processor wrapper for plain-text encoding
    # (its patched __call__ tries to parse chat-templated text as images)
    enc = getattr(tokenizer, "tokenizer", tokenizer)

    def tokenize(entry):
        instruction = entry.get("instruction", "")
        inp    = entry.get("input", "")
        output = entry.get("output", "")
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
            text = f"{user_content}\n\n{output}"

        # No fixed padding: the collator pads each batch to its longest member.
        # padding="max_length" made every example cost max_seq_length tokens of
        # compute regardless of its real length.
        return enc(text, truncation=True, max_length=max_seq_length)

    dataset = Dataset.from_list(raw)
    dataset = dataset.map(tokenize, remove_columns=dataset.column_names)
    print(f"[finetune] Dataset: {len(dataset)} samples")

    batch_size      = train_cfg.get("batch_size", 1)
    grad_accum      = train_cfg.get("gradient_accumulation_steps", 4)
    steps_per_epoch = max(1, len(dataset) // (batch_size * grad_accum))
    total_steps     = steps_per_epoch * config.epochs
    logging_steps   = max(1, total_steps // 200)   # ~200 chart points max

    base_state = json.loads(state_file.read_text())
    callback   = ProgressCallback(state_file, total_steps, config.epochs, base_state)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_path / "checkpoints"),
            num_train_epochs=config.epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=train_cfg.get("learning_rate", 2e-4),
            warmup_ratio=train_cfg.get("warmup_ratio", 0.05),
            bf16=(dtype == torch.bfloat16),
            fp16=False,
            logging_steps=logging_steps,
            save_strategy="no",
            report_to="none",
            dataloader_pin_memory=False,
        ),
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(enc, mlm=False),
        callbacks=[callback],
    )

    print(f"[finetune] Training: {config.epochs} epoch(s), ~{total_steps} steps")
    trainer.train()

    # ── Phase 4: Tuned inference (PEFT model, before merge) ────────────────────
    # Run inference now while the trained model is still on GPU.
    # PEFT inference is mathematically identical to merged-model inference.
    write_state({"phase": "tuned_inference",
                 "loss_history": callback.loss_history, "loss": callback.loss})
    print(f"[finetune] Tuned inference ({config.eval_samples} samples)...")
    if use_unsloth:
        try:
            FastLanguageModel.for_inference(model)
        except AttributeError:
            pass  # generation still works without fast-inference mode
    tuned_responses = _run_inference(model, tokenizer, prompts_only)

    samples_complete = [
        {"prompt": p, "base_response": b, "tuned_response": t}
        for p, b, t in zip(prompts_only, base_responses, tuned_responses)
    ]

    # ── Phase 5: Save adapter + clean merge into full 16-bit model ─────────────
    # We save the adapter first, then delete the training model and reload the
    # base cleanly with a single explicit device (no "auto" dispatch table).
    # merge_and_unload() on a model with device_map="auto" leaves PEFT metadata
    # in the saved files, causing HF to treat the output as an adapter repo
    # rather than a full model — which also breaks GGUF conversion downstream.
    write_state({"phase": "merging", "samples": samples_complete})

    adapter_path = output_path / "adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"[finetune] Adapter saved: {adapter_path}")

    del model
    torch.cuda.empty_cache()

    print(f"[finetune] Loading base model for clean merge...")
    merge_device_map = {"": 0}
    base_for_merge = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        torch_dtype=dtype,
        device_map=merge_device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    peft_for_merge = PeftModel.from_pretrained(base_for_merge, str(adapter_path))
    print(f"[finetune] Merging LoRA weights into base model...")
    merged_model = peft_for_merge.merge_and_unload()
    merged_path  = output_path / "merged"
    merged_model.save_pretrained(str(merged_path), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_path))
    print(f"[finetune] Merged model saved: {merged_path}")
    del base_for_merge, peft_for_merge, merged_model
    torch.cuda.empty_cache()

    # ── Phase 6: GGUF conversion (optional) ───────────────────────────────────
    gguf_paths: dict = {}
    if do_gguf:
        write_state({"phase": "gguf_conversion", "samples": samples_complete})
        gguf_dir = output_path / "gguf"
        gguf_model_name = config.hf_model_name or Path(config.train_data).stem or "model"
        gguf_paths = _convert_to_gguf(merged_path, gguf_dir, gguf_quant_levels, write_state,
                                      base_model=config.base_model, model_name=gguf_model_name)
        # Copy tokenizer/config to GGUF dir so it's a self-contained HF repo
        tokenizer.save_pretrained(str(gguf_dir))
        print(f"[finetune] GGUF exports: {list(gguf_paths.keys())}")

    # ── Phase 7: HuggingFace upload (optional) ────────────────────────────────
    hf_upload_status: dict = {}
    if do_upload:
        write_state({"phase": "hf_upload", "hf_upload_status": "Uploading full model…"})
        repo_full = f"{config.hf_username}/{config.hf_model_name}"
        _write_model_card(merged_path, config, is_gguf=False)
        ok_model = _upload_to_hf(merged_path, config.hf_token, repo_full, write_state_fn=write_state)
        hf_upload_status["model"] = {"repo": repo_full, "ok": ok_model}

        if do_gguf and gguf_paths:
            repo_gguf = f"{config.hf_username}/{config.hf_model_name}-GGUF"
            _write_model_card(output_path / "gguf", config, is_gguf=True)
            ok_gguf = _upload_to_hf(output_path / "gguf", config.hf_token, repo_gguf, write_state_fn=write_state)
            hf_upload_status["gguf"] = {"repo": repo_gguf, "ok": ok_gguf}

    # ── Final state ────────────────────────────────────────────────────────────
    write_state({
        "status":           "complete",
        "phase":            "complete",
        "adapter_path":     str(adapter_path.resolve()),
        "merged_path":      str(merged_path.resolve()),
        "gguf_paths":       gguf_paths,
        "hf_upload_status": hf_upload_status,
        "current_step":     total_steps,
        "total_steps":      total_steps,
        "current_epoch":    config.epochs,
        "total_epochs":     config.epochs,
        "loss":             callback.loss,
        "loss_history":     callback.loss_history,
        "samples":          samples_complete,
        "completed_at":     datetime.now().isoformat(),
    })

    return str(merged_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Auto-SFT Full Fine-tuning")
    parser.add_argument("--model",             required=True)
    parser.add_argument("--train-data",        required=True)
    parser.add_argument("--best-config",       required=True, help="Path to best_config.json")
    parser.add_argument("--epochs",            type=int, required=True)
    parser.add_argument("--output-dir",        default="finetuned")
    parser.add_argument("--hf-token",          default="")
    parser.add_argument("--hf-username",       default="")
    parser.add_argument("--hf-model-name",     default="")
    parser.add_argument("--eval-data",         default="",  help="Eval data path (blank = tail of train data)")
    parser.add_argument("--eval-samples",      type=int, default=5)
    parser.add_argument("--gguf-export",       action="store_true")
    parser.add_argument("--gguf-quant-levels", default="", help="Comma-separated e.g. Q4_K_M,Q8_0")
    parser.add_argument("--no-hf-upload",      action="store_true", default=False, help="Skip HuggingFace upload even if credentials are set")
    parser.add_argument("--engine",            choices=["peft", "unsloth"], default="peft",
                        help="Training engine — must match the engine used for the hyperparameter search")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Trade ~25%% training speed for VRAM headroom (same flag as the search)")
    args = parser.parse_args()

    with open(args.best_config) as f:
        raw = json.load(f)
    best_config = raw.get("config", raw)

    quant_levels = [q.strip() for q in args.gguf_quant_levels.split(",") if q.strip()] \
                   if args.gguf_quant_levels else []

    run_finetune(FinetuneConfig(
        base_model=args.model,
        train_data=args.train_data,
        best_config=best_config,
        epochs=args.epochs,
        output_dir=args.output_dir,
        hf_token=(args.hf_token or os.environ.get("HF_TOKEN", "")
                  or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")),
        hf_username=args.hf_username,
        hf_model_name=args.hf_model_name,
        eval_data=args.eval_data,
        eval_samples=args.eval_samples,
        gguf_export=args.gguf_export,
        gguf_quant_levels=quant_levels,
        hf_upload=not args.no_hf_upload,
        engine=args.engine,
        gradient_checkpointing=args.gradient_checkpointing,
    ))


if __name__ == "__main__":
    main()
