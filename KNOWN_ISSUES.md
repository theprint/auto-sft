# Known Issues

Bugs and rough edges in Auto-SFT, worst first. Updated 2026-07-28 for the 1.1
pre-release pass: fixed the auto-fine-tune skip, the post-restart status gap,
the GGUF model card, and unvalidated launch settings.

**Nothing below the "Fixed" sections is fixed.** Line numbers are current as of
that work.

## Priority summary

| # | Issue | Impact | Effort |
|---|-------|--------|--------|
| 1 | lm-eval mode is unreachable from the web UI | Feature reads as available, isn't | M |
| 2 | Phase stepper jumps backwards at the end of training | Cosmetic flicker | S |
| 3 | Every historical leader keeps its ★ in All Runs | Several "best" runs shown | S |
| 4 | `load_training_data(max_length=…)` filters nothing | Dead parameter, misleading name | S |
| 5 | Smaller things | Assorted | S |

Nothing on this list blocks a release. Suggested order is at the bottom.

---

## Fixed 2026-07-28 (1.1 pre-release pass)

1. **Auto fine-tune silently skipped when `state.json` couldn't be read.**
   `web.py`'s `'_st' in dir()` check relied on `_st` staying bound from an
   unrelated `try` block above, so any missing/mid-write/unparseable state file
   quietly substituted a best score of 0.0 — a search that scored 9.5 could be
   reported as below minimum and never hand off to fine-tuning. The score is now
   read directly from `best_config.json`, the same file that already gates
   whether fine-tuning launches at all; if it genuinely can't be read, the
   minimum-score check is skipped (and logged) rather than substituting a wrong
   number.

2. **Fine-tune results disappeared from the Training page after a server
   restart.** `/api/finetune/status` only ever read `state.json` through the
   in-memory `finetune_process["output_dir"]`, which resets on restart. It now
   falls back to the newest `finetuned/*/state.json` on disk when that's unset,
   marking the response `running: false`.

3. **GGUF model card listed files that failed to convert.** The card was built
   from the *requested* `--gguf-quant-levels`, not the levels that actually
   converted — a failed `llama-quantize` call still advertised a downloadable
   file in the uploaded HF repo. `_write_model_card` now takes the `gguf_paths`
   dict `_convert_to_gguf` actually produced and lists only those.

4. **Required settings weren't validated before launch.** An empty Base Model or
   Training Data field went straight into subprocess argv and raised a bare
   `TypeError` inside `asyncio.create_subprocess_exec`. Both `/api/runs/start`
   and `/api/finetune/start` now check for these up front and return a 400
   naming the empty field.

5. **Path traversal on session-ID endpoints.** `_safe_child_dir()` — a
   containment guard against a URL-supplied `session_id` escaping `runs/` via
   `../` — had been wired into `DELETE /api/sessions/{id}` only. `GET
   /api/sessions/{id}`, `.../runs/{run_id}`, `.../log`, `.../export/json`, and
   `.../export/csv` all still built paths straight from the URL. Now routed
   through the same guard. Verified directly: `../secrets`, `..`, `.`,
   `a/../../b`, and an absolute path are all rejected; a real session ID still
   resolves correctly.

**Smaller things, found during the same pass:**
- `POST /api/runs/stop` read `state.json` with no `try/except`, unlike every
  other reader in `web.py`; a stop clicked during the logger's write window
  raised `JSONDecodeError` (the stop still worked — the flag file was already
  written — but the request 500'd). Now caught like the rest.
- `finetune.py` passed `torch_dtype=` in one `from_pretrained` call and `dtype=`
  in another for no reason; both work today but only by transformers 5.5's
  backward-compat path. Unified on `dtype=`, and dropped the
  `low_cpu_mem_usage=True` next to it — transformers 5 silently ignores that
  kwarg on this call, so it wasn't doing anything.
- `finetune.py`'s `main()` reimplemented the UTF-8 stdout/stderr reconfigure
  loop that already exists as `loop.py`'s `_force_utf8_output()`. Now imports
  and calls it instead of duplicating it.
- `coveragePhrase`/`fmtInt`/`coverageRangePhrase`/`setInfo`/`hideInfo` were
  hand-duplicated between `templates/settings.html` and `templates/finetune.html`,
  both mirroring `budget.py`'s Python originals — three independent copies of the
  same wording that had to be kept in sync by hand. Extracted into
  `templates/_coverage.html`, included by both pages via Jinja's `{% include %}`
  inside their existing `<script>` block. Verified both pages render exactly one
  copy of each function and produce identical output.

---

## Fixed 2026-07-26 (second pass — the top five, plus retries)

Regression cover for all of it in `test_resilience.py` (33 tests).

1. **The CLI ignored the judge API key it documented.** `eval.py` read only
   `OPENAI_API_KEY` while the README and `.env.example` document
   `AUTO_SFT_EVAL_API_KEY`, so a documented CLI setup scored every run 0.0 with a
   401. Both entry points now resolve credentials through one function,
   `resolve_judge_credentials()`, checking `AUTO_SFT_EVAL_API_KEY` →
   `OPENAI_API_KEY` (and the same for the base URL); `web.py`'s secret fallbacks
   import that list rather than repeating it, and subprocesses get the key under
   both names. Every run now logs which endpoint and which env var it used, with
   the key masked. **Verified:** with nothing exported, a search picked up
   `AUTO_SFT_EVAL_API_KEY` from `.env` and scored normally.

   Added alongside it: a **preflight** — one tiny judge call before training
   starts. A wrong key now fails in seconds with a message naming the key, base
   URL and model to check, exit code 2, and the session marked `error` instead of
   sitting at "running" forever. A local judge that needs no key still passes.

2. **Non-ASCII model output killed a run on native Windows.** `print_run_summary`
   prints slices of the model's output; on a cp1252 console that raised
   `UnicodeEncodeError` and took the run with it. Both CLI entry points now
   reconfigure stdout/stderr to UTF-8 with `errors="replace"`, subprocesses get
   `PYTHONIOENCODING=utf-8:replace`, and the log files are opened and read as
   UTF-8 explicitly. **Verified** by reproducing the crash in a child process
   with `PYTHONLEGACYWINDOWSSTDIO=1`: `print_before=CRASH`,
   `print_after=OK`.

3. **One run could be logged twice.** `_run_single`, `log_run` and
   `print_run_summary` shared a `try/except`, so anything that raised after the
   run was recorded logged it again as a failure — inflating `run_count`, ending
   early-stopping accounting, and putting a phantom 0.00 on the score chart. The
   guard is now around `_run_single` only; a reporting failure warns and moves
   on. **Verified** by a test that makes `print_run_summary` raise: one row, real
   score, no error field.

4. **`/api/sessions` 500'd on a session directory not named like a timestamp.**
   One `--session-id my_experiment` run took the whole dashboard down.
   `_session_elapsed_hours()` now resolves the duration without assuming the
   name, such sessions appear in the storage list so they can be deleted, and the
   delete guard checks containment (no traversal) instead of a naming
   convention.

   While fixing it: elapsed time now prefers the figure the session recorded for
   itself. Subtracting the directory name from `now` was wrong twice over — a
   container clock ahead of the host gave a *negative* elapsed (your newest
   session read "0m" instead of 42m), and a finished session's elapsed kept
   growing forever.

5. **lm-eval held the trained model in VRAM while the benchmark loaded.** The
   merge is now a separate step (`_export_merged_for_eval`) that runs while the
   model is alive; the model and trainer are freed, and only then does lm-eval
   spawn vLLM. `_score_lm_eval` no longer takes the model at all. Structural, so
   the test asserts the ordering rather than needing a GPU.

**Judge replies — retries and fallbacks** (the part you asked for). All judge
calls now go through one `chat_with_retries()`:

- **Transient failures retry** with exponential backoff (2s, 4s, 8s): rate
  limits, dropped connections, timeouts, provider 5xx. Previously only rate
  limits retried; everything else returned 0.0 on the first hiccup.
- **Empty replies retry too.** An empty reply is usually a dropped completion or
  a provider hiccup, not the model's opinion.
- **A reasoning model that ran out of tokens gets more room.** If the reply is
  empty *and* `finish_reason == "length"`, the retry doubles `max_tokens`
  (capped at 16k) instead of repeating the same losing call.
- **A response with no `choices` is treated as empty** rather than crashing —
  that was the "'NoneType' object is not subscriptable" that ate the
  end-of-session analysis (old #11, now fixed via the same path).
- **Auth failures don't retry.** They raise `JudgeAuthError`, which stops the
  search with a clear message instead of grinding out a hundred 0.0 runs.
- **A sample that still can't be scored costs only that sample.** The run
  average already ignores failures, so one dead sample doesn't waste the run.
- No third-party fallback provider, as requested — retries and token escalation
  only, all against the endpoint you configured.

**Also fixed, found while verifying:** the web server never passed `--output` to
the training subprocess, so a server started with `--runs-dir X` wrote its stub
state to X while the child wrote the real run data to `./runs`. The session showed
0 runs and a permanent "interrupted" status. Invisible in the default setup, where
the two paths are the same. One line.

**Fixed in the first pass** (kept for the record): evaluation samples were being
trained on; `.gitignore` excluded the whole `auto_sft/data/` package; empty
numeric settings fields saved as JSON `null`.

---

## 1. lm-eval mode is unreachable from the web UI

`loop.py` supports `--eval-mode lm-eval` / `--lm-eval-tasks`, and
`orchestrator.py:338` exposes them, but `web.py`'s `run_training` passes neither
and `DEFAULT_SETTINGS` has no `eval_mode`. Every UI-started search is lm-judge,
whatever the user intended.

The VRAM bug and the dishonest fallback from earlier passes are fixed, so the
mode now works properly when driven from the CLI. The README now says plainly
that it's CLI-only and experimental; wiring two fields into the Evaluation API
section of the web UI is the remaining option if it's worth building.

---

## 2. The phase stepper jumps backwards at the end of training

`finetune.py:554` — `ProgressCallback.on_train_end` writes `phase="merging"`, but
`run_finetune` then writes `phase="tuned_inference"` (`:789`) and only reaches
merging later (`:810`). The UI shows "Merge weights" active, then goes back two
steps — which also makes the stage banner flicker through a stage that hasn't
started.

**Related:** `templates/finetune.html:645` lists `merging` before
`tuned_inference` in `ALL_PHASES`, while the server's `enabled_phases`
(`finetune.py:602`) has them the other way round. The server order wins once the
first status arrives, so the wrong order only shows in the moment before that —
but the two lists should agree.

**Fix sketch:** have `on_train_end` write the phase it actually finished
(`training`) and let `run_finetune` own every transition after it.

---

## 3. Every historical leader keeps its ★ in the All Runs list

`logger.py` stamps `is_best=True` when a run takes the lead and never clears it
when a later run overtakes, so `renderRunsList` shows a ★ and the highlight style
on several runs at different scores.

The run-score chart sidesteps this by highlighting the current leader from
`best.json`; the list should do the same.

---

## 4. `load_training_data(max_length=…)` filters nothing

`data/loader.py:76` — documented as "Reserved for future length filtering" and
threaded through every loader, but no loader uses it. Truncation happens later at
tokenisation time. Either implement the filter or drop the parameter.

Note: `auto_sft/data/loader.py` is marked "keep as-is" for this project, so this
one is a decision for whoever owns that file, not a drive-by fix.

---

## 5. Smaller things

- **Duplicated read-modify-write on `state.json`.** `logger.py`'s `mark_complete`,
  `mark_stopped`, `set_analysis`, and `mark_error` each repeat the same read →
  mutate one field → write block. `logger.py` is marked "keep as-is" for this
  project, so this is noted rather than fixed here — worth a `_patch_state(dict)`
  helper if that file is ever reopened.
- **`_prepare_split` (`finetune.py`) and `_prepare_data` (`loop.py`) duplicate the
  same load → split → report shape** (see also the loader's `split_holdout`),
  differing only in how each resolves its holdout size (absolute count vs.
  percent). ~40 duplicated lines; consolidating touches both training paths, so
  left as tech debt rather than folded into this pass.
- `templates/dashboard.html:setSample()` re-fetches the whole run from the API on
  every arrow-key press, judge output included, to show data it already has.
- `_inject_mtp_tensors` (`finetune.py:138`) skips sharded models, so an MTP model
  large enough to shard produces GGUFs that fail to load. Fine for the model sizes
  this targets; worth a louder warning if bigger ones are in scope.
- `logger.py:_write_state` rewrites `state.json` wholesale rather than merging, so
  it would drop `analysis` / `completed_at` if it ever ran after them. Nothing
  calls it in that order today; it's a trap for the next edit.
- The internal data format has no system-prompt slot, so system turns in
  ShareGPT/OpenAI-messages datasets are dropped on load. Deliberate and
  documented, but it matters for persona datasets where the system prompt *is*
  the training signal. Adding one would touch the loader, both training paths,
  and the judge.
- There's still no automated coverage of `_run_single` itself. The three test
  files cover the split, the criterion guard, and the resilience paths;
  `test_pipeline.py` needs a live server and a GPU. A fake-model unit test around
  `_run_single` would have caught the double-logging bug immediately.

---

## Suggested next steps

**Before a release:** nothing here is blocking — the items that were (the
auto-fine-tune skip, the post-restart status gap, the GGUF model card, and
unvalidated launch settings) are fixed as of 2026-07-28; see the Fixed section
above.

**Decide about lm-eval (#1).** The mode is sound now; it just isn't reachable
from the UI. README now documents it as CLI-only — wiring it into Settings is
the next step if it's worth building.

**Leave for later:** #2–#5. Real but low-consequence, and #2/#3 are cosmetic
enough to fold into whatever UI work comes next.
