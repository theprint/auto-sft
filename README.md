# Auto-SFT

**Automated LoRA fine-tuning pipeline: hyperparameter search → best-config full fine-tune → GGUF export.** Inspired by Karpathy's autoresearch.

Point it at a base model and a dataset. It runs a fast, cheap hyperparameter search (short LoRA experiments, scored by an LLM judge or standard benchmarks), picks the winning config, then runs one full-length fine-tune with it — optionally exporting to GGUF and pushing to Hugging Face.

- 🔍 **Automated search** — random or hybrid explore→exploit sampling over LoRA rank/alpha/dropout/LR/batch size/etc.
- ⚡ **Unsloth or vanilla PEFT** — pick the training engine per run; the final fine-tune always matches whatever the search used.
- 🧠 **LLM-as-judge or lm-eval** — score with an adaptive rubric written for *your* dataset, or fall back to standardized benchmarks (ARC, HellaSwag, GSM8K, MMLU).
- 🖥️ **Web UI** — start/stop runs, watch live progress and loss curves, compare base vs. tuned samples, manage settings, kick off the final fine-tune — all from the browser.
- 📦 **GGUF export + optional Hugging Face upload** — merged model and quantized GGUFs, opt-in only.
- 🐳 **Docker-first**, with a native Python path too.

> **GPU required.** Full fine-tuning (`auto_sft.finetune`) requires CUDA and refuses to run on CPU — no silent fallback.

## Quick Start (Docker)

```bash
cp .env.example .env        # add your eval API key (OpenRouter/OpenAI/etc.)
docker compose up
```

Open **http://localhost:8765** and configure a run from the Settings page — or drive it entirely from the CLI (see below).

## Quick Start (CLI)

```bash
pip install -e ".[web]"
# For Unsloth-accelerated training (recommended):
pip install -e ".[unsloth]"

export AUTO_SFT_EVAL_API_KEY=your-key
export AUTO_SFT_EVAL_API_BASE=https://openrouter.ai/api/v1

# 1. Search for the best hyperparameters
python -m auto_sft.loop \
  --model Qwen/Qwen2.5-0.5B \
  --train-data data/train.jsonl \
  --eval-data data/eval.jsonl \
  --engine unsloth \
  --run-time 5 --max-runs 50 --max-hours 8

# 2. Fine-tune with the winning config (same --engine as the search!)
python -m auto_sft.finetune \
  --model Qwen/Qwen2.5-0.5B \
  --train-data data/train.jsonl \
  --best-config runs/best_config.json \
  --epochs 3 \
  --engine unsloth
```

The web UI (`python -m auto_sft.web`) starts automatically alongside `loop.py` unless `--no-web` is passed, and can also launch the final fine-tune for you (with `auto_finetune` in settings, or via the `/finetune` page).

## Installation

### Option 1: Docker (recommended for GPU servers)

Requires [Docker](https://docs.docker.com/get-docker/) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

```bash
cp .env.example .env   # fill in your eval API key
docker compose up
```

### Option 2: Native Python

```bash
pip install -e ".[web]"
pip install -e ".[unsloth]"    # recommended, faster training
```

**GPU wheel note (important on Windows/Linux):** PyPI only serves CPU-only `torch` wheels. This project's `pyproject.toml` pins `[tool.uv.sources]` to pull `torch` from PyTorch's CUDA index — if you're using `uv`, `uv sync` gets a CUDA build automatically. If you're using plain `pip`, install torch explicitly from the CUDA index first:

```bash
# RTX 50-series / Blackwell (sm_120) — needs CUDA 12.8+
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

If `torch.cuda.is_available()` is ever `False` after install, that's almost always a CPU wheel — reinstall from the CUDA index above.

## Concept

**How it searches.** Runs start in a pure **exploration** phase — configs are sampled randomly and independently across the full search space (see [Parameter Search Space](#parameter-search-space)). Nothing is pruned up front, since a rank/LR/dropout combo that underperforms on one task can be optimal on another. After a configurable number of exploration runs (`--exploit-threshold`), `--search hybrid` switches to **exploitation**: new configs are perturbations around the best config found so far, narrowing the search into a promising region instead of continuing to sample blindly. Early stopping (`--early-stop-runs` / `--early-stop-hours`) cuts the session short once the best score stops improving.

**How it scores.** Two modes:
- **LLM-as-judge** (`--eval-mode lm-judge`, default) — a judge LLM scores sampled input/output pairs against a rubric. Auto-SFT first shows the judge real examples from *your* training data and asks it to write a rubric adapted to that dataset, so "helpful" means something different for a support bot than for a code assistant.
- **lm-eval benchmarks** (`--eval-mode lm-eval`) — standardized benchmarks (ARC, HellaSwag, GSM8K, MMLU, ...) via vLLM, for an objective signal instead of a subjective judge. **Experimental.**

**Why search and fine-tune are separate steps.** Search cheaply over many configs (short runs) to find what tends to work, then spend real compute on exactly one full-length run using the winner — rather than fine-tuning blind on a guess, or paying full training cost to compare configs.

## CLI Reference — Search (`auto_sft.loop`)

### Model & Data

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | Qwen/Qwen2.5-0.5B | Base model (HuggingFace name) |
| `--train-data` | data/train.jsonl | Training data (path or HF dataset) |
| `--eval-data` | (blank) | Eval data (path or HF dataset); blank = auto-sample from training data |

### Training

| Flag | Default | Description |
|------|---------|-------------|
| `--run-time` | 5.0 | Wall-clock minutes per run (used when `--max-steps` is 0) |
| `--max-steps` | 0 | Fixed optimizer steps per run (0 = use `--run-time` instead) |
| `--max-runs` | 100 | Maximum number of runs |
| `--max-hours` | 8.0 | Maximum total session hours |
| `--seed` | 42 | Random seed |
| `--engine` | peft | Training engine: `peft` or `unsloth` |
| `--gradient-checkpointing` | off | Trade ~25% speed for VRAM headroom |
| `--force-local` | off | Skip VRAM-aware routing check, always run locally |

### Search Strategy

| Flag | Default | Description |
|------|---------|-------------|
| `--search` | random | `random` (pure exploration) or `hybrid` (explore → exploit) |
| `--exploit-threshold` | 3 | Runs before hybrid search starts exploiting the best config |
| `--early-stop-runs` | 12 | Stop if no improvement after N runs (0 = disabled) |
| `--early-stop-hours` | 1.0 | Stop if no improvement after N hours (0 = disabled) |

### Evaluation

| Flag | Default | Description |
|------|---------|-------------|
| `--eval-mode` | lm-judge | `lm-judge` (LLM scoring) or `lm-eval` (standardized benchmarks, experimental) |
| `--eval-criteria` | conversational | Criteria template name, or a custom prompt string |
| `--custom-criterion` | (none) | Path to a file with a custom scoring criterion (skips adaptive rubric generation) |
| `--eval-model` | gpt-5.5 | Model used for judge scoring |
| `--eval-api-base` | $AUTO_SFT_EVAL_API_BASE | Judge API endpoint |
| `--eval-api-key` | $AUTO_SFT_EVAL_API_KEY | Judge API key |
| `--eval-samples` | 5 | Samples evaluated per run |
| `--lm-eval-tasks` | arc_easy,arc_challenge,hellaswag,gsm8k,mmlu | Comma-separated tasks (only with `--eval-mode lm-eval`) |

### Output & Web UI

| Flag | Default | Description |
|------|---------|-------------|
| `--output` | runs | Output directory |
| `--web-host` / `--web-port` | 0.0.0.0 / 8765 | Web UI bind address |
| `--no-web` | false | Disable the web UI |
| `--session-id` | (auto) | Session ID (auto-generated if not specified) |

## Full Fine-Tuning (`auto_sft.finetune`)

Runs one full-length training pass using a winning config from the search, then merges the LoRA adapter into a standalone model. **Requires a CUDA GPU — there is no CPU fallback**, and `--engine` must match whatever engine the search used (the web UI does this automatically).

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | *required* | Base model |
| `--train-data` | *required* | Training data (path or HF dataset) |
| `--best-config` | *required* | Path to `best_config.json` from the search |
| `--epochs` | *required* | Number of epochs |
| `--engine` | peft | Must match the search's `--engine` |
| `--gradient-checkpointing` | off | Same VRAM/speed tradeoff as the search |
| `--output-dir` | finetuned | Output directory |
| `--eval-data` | (blank) | Eval samples for before/after comparison; blank = tail of training data |
| `--eval-samples` | 5 | Number of before/after samples to generate |
| `--gguf-export` | off | Export merged model to GGUF |
| `--gguf-quant-levels` | (none) | Comma-separated quant levels, e.g. `Q4_K_M,Q8_0` |
| `--hf-token` | $HF_TOKEN | Hugging Face token (upload is **opt-in**, off unless username + model name are set) |
| `--hf-username` / `--hf-model-name` | (none) | Target HF repo — required together to enable upload |
| `--no-hf-upload` | off | Force-disable HF upload even if credentials are set |

Output layout:

```
finetuned/<timestamp>/
├── state.json      # live progress (phase, loss, samples) — read by the web UI
├── adapter/         # saved LoRA adapter
├── merged/          # full merged model (safetensors)
└── gguf/            # quantized GGUF exports (if --gguf-export)
```

## Evaluation Criteria

Built-in criteria templates (`--eval-criteria`):

| Name | Description |
|------|-------------|
| `conversational` | Natural, flowing language |
| `helpful` | Direct, useful, not sycophantic |
| `anti_sycophantic` | Independent, honest responses |
| `persona` | Consistent voice/personality |
| `task_accuracy` | Follows instructions correctly |
| `coherence` | Logical, clear structure |

Or pass a custom prompt template as `--eval-criteria`, or a file path via `--custom-criterion`.

## Data Sources

**Local files** — JSONL (one entry per line) or JSON (array of entries):
```bash
--train-data data/my_dataset.jsonl
```

**Hugging Face datasets:**
```bash
--train-data tatsu-lab/alpaca
```

**Supported formats** (auto-detected and normalized):

| Format | Fields |
|--------|--------|
| Alpaca | `instruction`, `input`, `output` |
| ShareGPT | `conversations: [{from, value}]` |
| OpenAI Messages | `messages: [{role, content}]` |
| Simple | `prompt`, `response` |
| Q&A | `question`, `answer` |

## Web UI

```bash
python -m auto_sft.web --port 8765
```

- Real-time progress monitoring (loss curves, phase tracking) for both search runs and the final fine-tune
- Base vs. tuned sample comparison
- Settings page (model, data, engine, eval, GGUF/HF-upload options)
- Start/stop controls for both search and fine-tune
- Export results (JSON/CSV), manage merged-model storage
- Auto-launch the full fine-tune when a run crosses a score threshold (`auto_finetune` setting)

Copy `config/settings.example.json` to `config/settings.json` to seed your own defaults — the live `settings.json` is git-ignored since it holds your personal run configuration.

## Parameter Search Space

Kept intentionally broad (see [`params.py`](auto_sft/params.py)) — nothing is pruned based on results from any single model or dataset. During pure exploration, every value below is sampled independently and uniformly at random. The hybrid search's exploitation phase is the only place values get constrained, and even then only as a moving neighborhood around the current best (see [How it searches](#concept)).

**LoRA:**
- Rank: 4, 8, 16, 32, 64
- Alpha multiplier: 1x, 2x, 4x rank
- Dropout: 0.0–0.1
- Target modules: `[q_proj, v_proj]`, `[q_proj, v_proj, k_proj, o_proj]`, or all attention + MLP projections

**Training:**
- Learning rate: 1e-5 to 5e-4
- Batch size: 1, 2, 4
- Gradient accumulation steps: 1, 2, 4, 8
- Warmup ratio: 0.0, 0.03, 0.05, 0.1
- Max sequence length: 512, 1024, 2048

## Architecture

```
auto_sft/
├── loop.py            # Hyperparameter search loop (LoRA experiments)
├── finetune.py         # Full fine-tune with the winning config → merge → GGUF/HF
├── params.py           # Search-space sampling (random + hybrid explore/exploit)
├── eval.py             # LLM-as-judge evaluation, adaptive rubric generation
├── benchmark_eval.py   # lm-eval benchmark backend (experimental)
├── logger.py           # Run/session logging
├── routing.py          # VRAM-aware local/remote routing decisions
├── orchestrator.py     # High-level pipeline orchestration
├── dataset_builder.py  # HF dataset search, gap analysis, dataset assembly
├── data_gen.py         # Dynamic supplemental data generation between cycles
├── web.py              # FastAPI web server + REST API
├── data/
│   └── loader.py       # Data loading & format normalization (local + HF)
└── templates/
    ├── dashboard.html   # Search monitoring UI
    ├── finetune.html    # Full fine-tune UI
    └── settings.html    # Settings UI
```

## License

MIT
