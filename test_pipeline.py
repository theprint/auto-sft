#!/usr/bin/env python3
"""
AutoSFT end-to-end pipeline test.
Uses: Qwen/Qwen2.5-0.5B-Instruct  +  openai/gsm8k  +  GGUF Q4_K_M
Skips: HuggingFace upload
"""
import json, sys, time, urllib.request, urllib.error
from datetime import datetime

BASE = "http://localhost:8765"
POLL_INTERVAL = 10  # seconds between status polls
TIMEOUT_SEARCH = 900   # 15 min max for param search
TIMEOUT_FINETUNE = 1800  # 30 min max for fine-tuning


def api(method, path, body=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        msg = e.read().decode()
        raise RuntimeError(f"HTTP {e.code} {method} {path}: {msg}") from e


def banner(msg): print(f"\n{'='*60}\n  {msg}\n{'='*60}")
def ok(msg):   print(f"  ✓  {msg}")
def info(msg): print(f"  ·  {msg}")
def warn(msg): print(f"  ⚠  {msg}", file=sys.stderr)
def fail(msg): print(f"  ✗  {msg}", file=sys.stderr); sys.exit(1)


# ── 0. Health check ────────────────────────────────────────────────────────────
banner("0 · Health check")
try:
    h = api("GET", "/health")
    ok(f"Server healthy  ·  runs_dir={h['runs_dir']}")
except Exception as e:
    fail(f"Server unreachable: {e}")


# ── 1. Configure settings ──────────────────────────────────────────────────────
banner("1 · Configure settings")
settings = {
    "model":             "Qwen/Qwen2.5-0.5B-Instruct",
    "train_data":        "openai/gsm8k",
    "eval_data":         "",
    "run_time_minutes":  3,
    "max_runs":          3,
    "max_hours":         1,
    "seed":              42,
    "eval_criteria":     "task_accuracy",
    "eval_samples":      2,
    "early_stop_runs":   3,
    "early_stop_hours":  1.0,
    "auto_finetune":     False,   # we trigger manually
    "finetune_epochs":   1,
    "max_merges":        5,
    "hf_username":       "",      # skip HF upload
    "hf_model_name":     "",
}
result = api("PUT", "/api/settings", settings)
ok("Settings saved")
info(f"model={settings['model']}")
info(f"train_data={settings['train_data']}")
info(f"max_runs={settings['max_runs']}  ·  run_time={settings['run_time_minutes']}min")


# ── 2. Start parameter search ──────────────────────────────────────────────────
banner("2 · Start parameter search")
resp = api("POST", "/api/runs/start")
session_id = resp["session_id"]
ok(f"Session started: {session_id}")

# Poll until done
deadline = time.time() + TIMEOUT_SEARCH
last_run = -1
while time.time() < deadline:
    time.sleep(POLL_INTERVAL)
    sessions = api("GET", "/api/sessions")["sessions"]
    if not sessions:
        info("No sessions yet, waiting…")
        continue
    s = next((x for x in sessions if x["id"] == session_id), sessions[0])
    status = s["status"]
    run_n  = s.get("run_count", 0)
    best   = s.get("best_score", 0)
    if run_n != last_run:
        info(f"[{status}] runs={run_n}/{s.get('max_runs','?')}  best={best:.2f}")
        last_run = run_n
    if status in ("complete", "stopped", "interrupted"):
        ok(f"Search finished · status={status} · best_score={best:.2f}")
        break
    if status == "error":
        fail("Parameter search reported error status")
else:
    fail("Timed out waiting for parameter search to complete")


# ── 3. Verify best config saved ────────────────────────────────────────────────
banner("3 · Verify best config")
best_cfg = api("GET", "/api/finetune/best")
lora  = best_cfg.get("config", best_cfg).get("lora", {})
train = best_cfg.get("config", best_cfg).get("training", {})
ok(f"Best score: {best_cfg.get('score', 0):.2f}/10")
ok(f"LoRA  r={lora.get('r')}  alpha={lora.get('alpha')}  dropout={lora.get('dropout')}")
ok(f"Train lr={train.get('learning_rate')}  bs={train.get('batch_size')}  seq={train.get('max_seq_length')}")


# ── 4. Start fine-tuning + GGUF Q4_K_M ────────────────────────────────────────
banner("4 · Start fine-tuning (1 epoch, GGUF Q4_K_M)")
ft_resp = api("POST", "/api/finetune/start", {
    "epochs":           1,
    "gguf_export":      True,
    "gguf_quant_levels":["Q4_K_M"],
})
ok(f"Fine-tune started · output_dir={ft_resp['output_dir']}")
output_dir = ft_resp["output_dir"]

# Poll until done
deadline = time.time() + TIMEOUT_FINETUNE
last_phase = ""
while time.time() < deadline:
    time.sleep(POLL_INTERVAL)
    st = api("GET", "/api/finetune/status")
    state  = st.get("state", {})
    status = state.get("status", "unknown")
    phase  = state.get("phase", "")
    step   = state.get("current_step", 0)
    total  = state.get("total_steps", 1)
    loss   = state.get("loss")
    gguf_s = state.get("gguf_status", "")
    hf_s   = state.get("hf_upload_status", "")

    if phase != last_phase:
        detail = gguf_s or hf_s or ""
        info(f"[{status}] phase={phase}  step={step}/{total}"
             f"  loss={f'{loss:.4f}' if loss else '—'}"
             f"  {detail}")
        last_phase = phase

    if status == "complete":
        ok(f"Fine-tuning complete!")
        ok(f"merged_path  = {state.get('merged_path', '—')}")
        ok(f"adapter_path = {state.get('adapter_path', '—')}")
        gguf_paths = state.get("gguf_paths", {})
        if gguf_paths:
            ok(f"GGUF exports: {list(gguf_paths.keys())}")
            for quant, path in gguf_paths.items():
                ok(f"  {quant} → {path}")
        else:
            warn("No GGUF paths in state (check finetune.log if unexpected)")
        hf_up = state.get("hf_upload_status", {})
        if hf_up:
            info(f"HF upload status: {hf_up}")
        break
    elif status == "error":
        fail("Fine-tuning reported error — check the finetune.log")
else:
    fail("Timed out waiting for fine-tuning to complete")


# ── 5. Verify outputs via merges API ──────────────────────────────────────────
banner("5 · Verify stored merges")
merges = api("GET", "/api/merges")["merges"]
ok(f"{len(merges)} merge(s) on record")
for m in merges:
    status_tag = "✓" if m["status"] == "complete" else "?"
    size_mb = round(m.get("merged_size_bytes", 0) / 1e6, 1)
    ok(f"  {status_tag} {m['run_id']}  {size_mb} MB  [{m['status']}]")


# ── 6. Storage API ─────────────────────────────────────────────────────────────
banner("6 · Storage API")
storage = api("GET", "/api/storage")
cached = storage.get("cached_models", [])
sessions = storage.get("sessions", [])
ok(f"Cached HF models: {len(cached)}")
for c in cached:
    size_gb = round(c["size_bytes"] / 1e9, 2)
    ok(f"  {c['model_id']}  {size_gb} GB")
ok(f"Search sessions: {len(sessions)}")
for s in sessions:
    size_mb = round(s["size_bytes"] / 1e6, 1)
    ok(f"  {s['session_id']}  [{s['status']}]  {size_mb} MB")


# ── Done ───────────────────────────────────────────────────────────────────────
banner("ALL TESTS PASSED ✓")
print()
