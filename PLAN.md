# AutoSFT-v2: Full Fine-Tuning Pipeline — Project Plan

## Overview
Extend existing AutoSFT hyperparameter search into complete fine-tuning pipeline with Unsloth training, lm-eval benchmarks, intelligent search strategies, and dynamic data generation. Forked from original at Q:\AutoSFT to preserve base intact.

**Working directory:** `Q:\AutoSFT-v2`  
**Original (untouched):** `Q:\AutoSFT`  
**Created:** 2026-06-28  

---

## Phase 1: Core Infrastructure (Foundation)
**Goal:** Unsloth training engine + lm-eval benchmark backend operational. Dual eval mode selectable.

### P1-T1: Unsloth Training Engine Integration ✅ DONE
- loop.py dual-mode (peft/unsloth), CLI `--engine` flag, startup validation check
- Backward compatibility via config flag preserved

### P1-T2: lm-eval Benchmark Runner Module ✅ DONE
- benchmark_eval.py: BenchmarkEvaluator class with vLLM backend, compare() for baseline delta, timeout handling
- gpu_memory_utilization=0.85 enforced for RTX 5090 safety

### P1-T3: Dual Eval Mode Selection ✅ DONE (bugs fixed 2026-06-30)
- `--eval-mode lm-judge|lm-eval` CLI flag wired, dispatch logic in _run_single() routes correctly
- Fixed Bug 1: BenchmarkEvaluator constructor args corrected (tasks/timeout to __init__, model_path to .run())
- Fixed Bug 2: Return type handling fixed — results.values() instead of results.scores, .score instead of .value
- Fixed Bug 3: Fallback paths no longer reference undefined eval_samples variable

**Note:** Pre-existing env issue (unrelated) — `tokenizers==0.23.1` exceeds transformers requirement `<=0.23.0`. Fix with `pip install tokenizers==0.23.0` when ready to run.

### P1-T4: VRAM-Aware Model Routing Config ✅ DONE
- routing.py: RoutingConfig dataclass, HF API param lookup with name fallback, force_local override, docker command builder

---

## Phase 2: Intelligent Search Strategy
**Goal:** Replace pure random sampling with smart exploration/exploitation. Depends on Phase 1 complete.

### P2-T1: Exploitation Phase Logic
- Add exploitation logic to params.py: after N random configs, narrow search around best region using historical results
- Configurable transition point and narrowing parameters

### P2-T2: Search Strategy Configuration ✅ DONE (implemented earlier than tracked)
- `--search` flag wired in main() lines 731-865: random|hybrid with --exploit-threshold
- HybridState tracker feeds best config into generate_hybrid_config() for exploitation phase

### P2-T3: Benchmark-Aware Early Stopping
- Improve early stopping to consider both LLM-judge scores AND lm-eval deltas
- Noise threshold detection (~0.5% on MMLU) to distinguish signal from variance

---

## Phase 3: LM Data Tools Integration  
**Goal:** Dynamic data generation between training cycles. Depends on Phase 1 complete + P3-T1 API client ready.

### P3-T1: LM Data Tools API Client
- Python client for http://10.0.0.150:8910/api/ supporting job submission (POST), polling status (GET), and downloading output (GET /download)
- Map each tool type endpoint (Datapersona, Databird, Datawriter, etc.)

### P3-T2: Data Source Configuration in loop.py  
- Add data source config to settings: local file, HF dataset, or LM Data Tools job
- Include tool selection parameters per source

### P3-T3: Job Lifecycle Management
- Async job submission → polling with timeout → download → normalize flow
- Handle partial failures, retries, graceful fallback if API unavailable

---

## Phase 4: Reporting & Comparison
**Goal:** Clear visibility into what improved and why. Depends on Phase 1 complete.

### P4-T1: Benchmark Comparison Tables in Run Summaries  
- Add lm-eval benchmark delta tables to per-cycle output showing baseline vs best vs current
- Include noise threshold detection for statistical significance

### P4-T2: End-of-Session Analysis Improvement
- Enhance existing `_generate_analysis()` in loop.py with trend visualization and parameter importance insights
- Structured recommendations for next search region

### P4-T3: Export Search Results as JSON/CSV with Deltas
- Machine-readable export of all runs with delta calculations vs baseline
- Includes config hash, score deltas, training time per run

---

## Technical Dependencies (Blockers)

1. **lm-eval[vllm] installation** — Verify works on Windows RTX 5090 with CUDA toolkit compatibility  
2. **Unsloth integration pattern** — Map how to replace PEFT imports while keeping backward compatibility
3. **LM Data Tools API schema** — Document job submission/polling/download endpoints

## Environment Configuration
- Dataset cache: `Q:\datasets\lm-eval-cache` (avoid C: drive fragmentation)  
- Model checkpoints: Route based on model size detection
- Docker deployment for Mac Mini cross-platform training runs
