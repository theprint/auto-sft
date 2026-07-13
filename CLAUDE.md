# AutoSFT-v2 — Agent Working Instructions

You are a coding agent working on **AutoSFT-v2**, an automated LoRA fine-tuning pipeline with hyperparameter search, benchmark evaluation, and dynamic data generation. Forked from original at `Q:\AutoSFT` (DO NOT MODIFY the original).

## Hard Rules
- **NEVER upload to HuggingFace** without explicit user approval. Set any HF upload flags to false by default.
- **Keep existing functionality working.** Add new features alongside, don't break existing code paths.
- **Windows/MSYS environment** — POSIX shell syntax only, no PowerShell.
- **Read files before editing them.** Always.

## Project Structure
```
Q:\AutoSFT-v2\
├── auto_sft/
│   ├── loop.py         # Main training loop — modify for Unsloth + dual eval
│   ├── params.py       # Hyperparameter config generation — add exploitation phase  
│   ├── eval.py         # LLM-as-judge evaluation — add lm-eval backend option
│   ├── finetune.py     # Full fine-tuning pipeline (KEEP GGUF/HF parts intact)
│   ├── logger.py       # Session management, run logging (KEEP as-is)
│   ├── web.py          # FastAPI web UI (KEEP as-is)
│   └── data/loader.py  # Multi-format data loader (KEEP as-is)
├── PLAN.md             # Full project plan — READ THIS FOR CONTEXT
├── pyproject.toml      # Dependencies (unsloth optional dep exists but unused)
├── config/settings.json  # Runtime configuration
└── runs/               # Historical run data (DO NOT modify)
```

## Key Constraints
- RTX 5090 32GB VRAM — must avoid OOM during eval. Use vLLM backend with `gpu_memory_utilization=0.85`.
- C: drive full — route large outputs to Q:\ or D:\.
- Python 3.11/3.12 available via uv/python toolchain.

## Parallel Agent Coordination
Multiple agents work simultaneously on this project. Each has a specific file scope. If your task touches files another agent might modify, coordinate by reading first and making minimal targeted changes only in your assigned sections.
