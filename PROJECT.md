# Auto-SFT

Automated LoRA SFT hyperparameter search — inspired by Karpathy's autoresearch.

## Concept

Run short LoRA fine-tuning experiments, evaluate results, tweak parameters, repeat. Find optimal training configuration automatically, then run full training with winning params.

**Loop:**
1. Generate or load parameter config
2. Train LoRA adapter for X minutes
3. Evaluate with OpenAI-compatible API
4. Score against defined criteria
5. Keep best configs, discard worse
6. Repeat until max time or early stop

## Tech Stack

- **Backend:** Python (FastAPI for web interface)
- **Training:** Unsloth or PEFT + transformers
- **Evaluation:** OpenAI SDK compatible API (any provider)
- **Data sources:** Huggingface datasets, local JSON/JSONL, LM Data Tools
- **Frontend:** Simple web UI for config and monitoring

## Platform Requirements

- **Target:** Windows 10/11 with Nvidia Blackwell (RTX 50 series)
- **CUDA:** 12.8 installed (compatible with 12.4+ requirement)
- **Options:**
  - Native Windows Python (CUDA 12.x required for Blackwell)
  - Docker with Nvidia Container Toolkit (recommended for consistency)
- **PyTorch:** 2.5+ with CUDA 12.4 wheels

## Evaluation Provider

Uses OpenAI SDK-compatible APIs. Rasmus will use:
- OpenRouter (primary)
- Anthropic (via OpenRouter or proxy)
- Gemini (via OpenRouter or proxy)

NOT using OpenAI directly despite SDK compatibility.

## Phases

### Phase 1: Core Loop
- [x] Task: TASK-2026-002
- Basic training/evaluate/tweak cycle
- Hardcoded data source, single evaluation metric
- CLI only, no web interface

### Phase 2: Web Interface
- [ ] Task: TASK-2026-003
- Settings page: data source, evaluation criteria, max time
- Live monitoring: current run, best score, parameter history
- Controls: start, stop, pause
- **Unsloth Studio Export:**
  - Investigate expected config format used by Unsloth Studio (new web-based UI)
  - Add export option to save winning config in Unsloth-compatible format
  - **Blocker:** Requires Rasmus to verify Unsloth Studio is working on PC first (10.0.0.150)
  - May need to test with actual Unsloth Studio to confirm format compatibility

### Phase 3: Data Sources
- [ ] Task: TASK-2026-004
- Huggingface dataset loader
- Local JSON/JSONL loader
- Optional: LM Data Tools integration

### Phase 4: Evaluation System
- [ ] Task: TASK-2026-005
- OpenAI SDK compatible eval endpoint
- Custom evaluation criteria (prompts)
- Scoring rubric configuration

### Phase 5: Optimization & Safety
- [ ] Task: TASK-2026-006
- Early stopping (no improvement over X runs / Y time)
- Max runtime enforcement
- Result logging and export
- Best config export for full training

## Parameter Search Space

**⚠️ LESSON LEARNED (2026-03-16):**
Large batch sizes and gradient accumulation slow down training significantly. With `--run-time 5`, the loop calculates steps assuming ~1 step/second, but:
- bs=4, grad_accum=1 → ~4x slower (4s/step)
- bs=1, grad_accum=8 → ~8x slower (8s/step)
- bs=2, grad_accum=4 → ~8x slower (8s/step)

**Result:** A 2-hour run with `--run-time 5` only completed 3 runs instead of 15-20 because random configs kept picking slow settings.

**Fix:** Cap the search space to fast configs only:
- `batch_size`: 1, 2 (NOT 4, 8)
- `gradient_accumulation`: 1, 2 (NOT 4, 8)

This keeps each run close to the target 5 minutes.

---

LoRA-specific:
- `r` (rank): 4, 8, 16, 32, 64
- `alpha`: 1x-4x rank
- `target_modules`: q_proj, v_proj, k_proj, o_proj, gate_proj, etc.
- `dropout`: 0.0 - 0.1

Training:
- `learning_rate`: 1e-5 to 5e-4 (log scale)
- `batch_size`: 1, 2 (**capped for speed**)
- `gradient_accumulation`: 1, 2 (**capped for speed**)
- `warmup_ratio`: 0.0 - 0.1
- `max_seq_length`: 512, 1024, 2048

## Evaluation Criteria (Configurable)

Default examples:
- Conversational quality
- Persona consistency
- Anti-sycophancy
- Task accuracy
- Response coherence

## Success Metrics

- Finds better configs than manual tuning in <4 hours
- Reproducible results with seed control
- Clear logging of what was tried and why it worked/didn't
- Easy export of winning config for full training

## Files

```
projects/auto-sft/
├── PROJECT.md          # This file
├── config/             # Config templates
├── runs/               # Run logs and results
└── best_configs/       # Exported winning configs
```

---

*Created: 2026-03-15*
