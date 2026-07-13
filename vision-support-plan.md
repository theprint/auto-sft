# AutoSFT-v2 Vision and Multimodal Support Plan

**Status:** Planning only — no implementation is included in this document.

**Goal:** Extend AutoSFT-v2 so that it can:

1. Fine-tune a multimodal model on text-only data without unnecessarily modifying or degrading its existing visual capability.
2. Fine-tune supported vision-language models on labelled image data, with configuration-gated compatibility validation, hyperparameter search, evaluation, export, and phased QA.

This roadmap targets `Q:\AutoSFT-v2`, not AutoDev. The initial reference to AutoDev is treated as a naming slip because the requested capability and all subsequent requirements concern AutoSFT.

---

## 1. Current-state audit

This plan is based on the live project state inspected on 2026-07-12.

### What AutoSFT-v2 already does

- `auto_sft/loop.py` runs short LoRA experiments and supports two text-model engines:
  - standard Transformers + PEFT;
  - Unsloth via `FastLanguageModel`.
- `auto_sft/params.py` searches text-LoRA rank, alpha, dropout, language projection targets, learning rate, batch size, accumulation, warmup, and sequence length. It has random and hybrid exploration→exploitation modes.
- `auto_sft/data/loader.py` accepts local JSON/JSONL and Hugging Face datasets, then normalizes every sample to text-only `{instruction, input, output}`.
- `auto_sft/eval.py` implements text-only LLM-as-judge evaluation. `loop.py` also exposes experimental text benchmark evaluation through `lm-eval`.
- `auto_sft/finetune.py` repeats the text training path for the winning configuration, saves an adapter, merges it into a causal-LM checkpoint, optionally converts that checkpoint to GGUF, and can upload outputs.
- `auto_sft/web.py` persists a flat settings document and supplies search/full-finetune UI flows.
- `auto_sft/routing.py` routes only by estimated language-model parameter count; it does not account for image resolution, image-token count, processor memory, or vision encoder parameters.

### What is missing

There is no first-class multimodal path today:

- no architecture/capability detector;
- no model processor abstraction or image-aware collator;
- no multimodal model loader (`AutoModelForImageTextToText` or equivalent PEFT path, nor Unsloth `FastVisionModel` path);
- no image-bearing normalized record schema;
- no handling of native multimodal chat templates or image placeholder tokens;
- no freeze policy for vision encoder / projector / connector parameters;
- no vision-specific parameter search dimensions;
- no image-capable evaluator;
- no multimodal export validation, including preservation of visual-projector (`mmproj`) assets where required.

The existing comments that bypass a multimodal processor for text tokenization are a useful compatibility workaround for the present text path, but they are explicitly the wrong abstraction for image-bearing samples: a genuine multimodal run must invoke the processor with both text and image inputs.

---

## 2. Non-negotiable compatibility principles

1. **Text workflows stay unchanged.** Existing causal text models and their PEFT/Unsloth paths must retain current behavior and run without importing vision-specific dependencies.
2. **Detect; do not infer from model names.** Use model configuration, processor metadata, and supported architecture mappings rather than substrings such as `vl` or `vision` in a repository ID.
3. **Fail closed for incompatible combinations.** A vision-data request with a text-only model, a text-only dataset selected for image mode, an unknown architecture, or an incompatible export target must fail before training begins with a specific remediation message.
4. **Preserve a capability baseline.** Before any multimodal run, record the resolved model/processor revision and run a small deterministic visual capability suite. Text-only training of a VLM is not accepted as safe merely because training completes.
5. **Use native formatting.** Every sample must be rendered through the selected model family’s processor/chat template. Manually concatenating a generic `<image>` token or treating a VLM as a generic `AutoModelForCausalLM` is not an acceptable general solution.
6. **Keep modality policy explicit.** The defaults must make it difficult to accidentally train the vision encoder during a text-only run.

---

## 3. Target modes and default safety policy

### 3.1 Training modes

| Mode | Intended data | Default trainable components | Primary objective |
|---|---|---|---|
| `text` | Existing text-only data + text model | Current language LoRA policy | Preserve current AutoSFT behavior |
| `multimodal_text_only` | Text-only data + confirmed VLM | Language backbone LoRA only; vision tower and projector frozen | Improve text/task behavior while preserving vision |
| `vision_instruction` | Image + instruction + assistant response | Language LoRA plus optionally projector/connector LoRA; vision tower frozen by default | Visual instruction following, captioning, VQA |
| `vision_classification` | Image + class label | Family-specific classification head or text-label formulation; vision tower frozen by default | Labelled image classification |
| `vision_adapter_tuning` | Curated image-text data | Explicitly enabled projector and/or vision LoRA | Domain adaptation only after the baseline modes pass QA |

`vision_adapter_tuning` is deliberately not part of the first working release. It has the highest forgetting and compatibility risk, varies sharply by architecture, and must not be disguised as a harmless default.

### 3.2 Capability 1: safe text-only training of VLMs

Text-only fine-tuning can still damage visual behavior if it changes shared language layers that interpret visual embeddings, changes a cross-modal projector/merger, uses an invalid chat template, or performs a broad/full update. The base policy should therefore be:

- resolve the model family and component map;
- load the model with its correct multimodal class and processor even if every training record happens to be text-only;
- freeze the vision tower **and** visual projector/connector/merger by default;
- restrict LoRA targets to language-backbone projections that the compatibility profile explicitly marks safe;
- exclude visual component module names from all language-target presets;
- render text-only records with the model’s native chat template rather than the current generic text formatting path;
- block a run if a requested target module matches a frozen vision component;
- run a pre/post visual regression suite and report delta alongside the normal text score;
- allow a future optional “vision retention replay” percentage containing a small held-out image-text anchor set, but do not make it a requirement for the initial safety path.

This minimizes direct vision-weight modification but does **not** promise zero degradation. Shared representation changes can still affect cross-modal behavior, which is why regression measurement is a release gate rather than a nice-to-have metric.

---

## 4. Configuration and compatibility gate

### 4.1 Proposed `vision` settings section

Keep existing settings valid. Add a nested section rather than spreading vision booleans across the root configuration.

```json
{
  "modality": "text",
  "vision": {
    "enabled": false,
    "training_mode": "multimodal_text_only",
    "model_family": "auto",
    "image_field": "image",
    "images_field": "images",
    "messages_field": "messages",
    "image_root": "",
    "image_resolution": "model_default",
    "max_images_per_sample": 1,
    "allow_remote_image_urls": false,
    "freeze_vision_encoder": true,
    "freeze_projector": true,
    "vision_lora_enabled": false,
    "vision_lora_rank": 0,
    "projector_lora_enabled": false,
    "projector_lora_rank": 0,
    "retention_eval_enabled": true,
    "retention_eval_dataset": "",
    "retention_max_samples": 32
  }
}
```

The exact final field names can change during implementation, but the separations must remain: declared mode, data mapping, preprocessing budget, trainability policy, and regression policy.

### 4.2 Validation before model download/training

Implement a single validation report that is called by CLI, web UI, search loop, and full finetune. It should emit resolved facts plus errors/warnings, not only throw exceptions.

| Check | Result when invalid |
|---|---|
| `modality=text` with a text model | Valid; use existing path |
| `multimodal_text_only` or a vision mode with non-VLM architecture | Hard fail |
| Vision mode with no image field / no resolvable images | Hard fail with sampled row diagnostics |
| Text-only mode with a VLM | Valid only with freeze policy resolved and language-only target profile |
| User requests vision/projector LoRA while frozen | Hard fail; do not silently override |
| Requested targets intersect components declared frozen | Hard fail, listing matches |
| Model has unknown component map | Hard fail for vision modes; allow existing text path only if it is genuinely causal-LM compatible |
| Model processor cannot apply its chat template | Hard fail for VLM modes |
| Dataset requests remote URLs while remote fetch disabled | Hard fail |
| Image count/resolution exceeds configured safety budget | Hard fail or explicit sampled-data warning before GPU allocation |
| Requested full finetune/GGUF export has no family exporter profile | Block export; permit adapter-only artifact if supported |

The report should be persisted with the run configuration and displayed in the settings page before Start is enabled. A green “vision enabled” toggle alone is insufficient.

### 4.3 Compatibility profiles

Avoid hardcoding generic module names in the loop. Add a small registry of versioned, tested profiles keyed by architecture/config class. A profile should define:

- loader class and processor class;
- chat-template/image-content conventions;
- vision tower, projector/connector, language backbone, and optional classifier-head module prefixes;
- safe language-only LoRA targets;
- supported training modes;
- processor options such as image size or image token budget;
- export strategy and known limitations;
- evaluation adapter.

Start with only model families actually verified in CI/integration tests. Unknown models must surface as unsupported rather than being routed through a guessed generic path.

---

## 5. Data contract and supported formats

### 5.1 Canonical internal record

Normalize data into a multimodal record that preserves source information instead of prematurely flattening it to strings:

```text
{
  "messages": [role/content parts using canonical text and image references],
  "images": [resolved local image handles or dataset image objects],
  "task_type": "instruction|caption|vqa|classification",
  "target": optional structured label,
  "source_id": stable source row identifier,
  "metadata": source-specific diagnostics
}
```

Do not store decoded pixels in run logs. Store stable source references, hashes where feasible, dimensions, and loading errors.

### 5.2 Initial format support, ordered by value

| Priority | Format | Typical shape | Notes |
|---|---|---|---|
| P0 | Local JSONL manifest | `messages` plus `image`/`images` paths | Most controllable format; baseline for tests |
| P0 | Hugging Face `datasets` image column | `image` or `images`, plus caption/messages/label columns | Must preserve `datasets.Image` objects and avoid lossy conversion |
| P0 | LLaVA / ShareGPT-style | `conversations` or `messages` with image references | Common VLM instruction data; support multi-turn only after role/order validation |
| P0 | Image classification manifest | image path/column + class label | Train through a tested family-specific classifier or explicit label-as-text formulation |
| P1 | COCO-style caption/VQA annotations | image IDs + captions/questions/answers | Requires joining annotations to image roots and validating missing IDs |
| P1 | OpenAI-style content parts | message `content` array containing text and image entries | Map to canonical messages without inventing image tokens |
| P1 | Base64-embedded local images | JSONL content/data URI | Decode to bounded temporary/cache location; enforce size/mime limits |
| P2 | URL-backed images | URL in manifest | Disabled by default; SSRF, licensing, reproducibility, cache and transient-network risks |
| Deferred | Arbitrary web datasets / interleaved documents | many images and arbitrary text spans | Needs a separate packing/batching design before support |

### 5.3 Loader requirements

- Validate every sample before GPU work: image exists/readable, MIME/type supported, dimensions nonzero, message roles valid, target present for the selected task mode.
- Quarantine invalid samples with row/source IDs and reasons; provide an error-rate threshold that aborts rather than silently training on a partial dataset.
- Apply EXIF orientation and RGB/RGBA conversion according to the processor’s documented requirements.
- Enforce decompression-bomb limits, maximum file size, maximum pixel count, and max images/sample before decode.
- Keep split assignment deterministic by source ID, not filesystem iteration order.
- Track deduplication/leakage: the same image or near-identical record must not appear in both retention/evaluation and training splits.
- Do not reuse the current text `max_seq_length` as an image preprocessing control. Text tokens and image token cost need separate accounting.

---

## 6. Phased implementation roadmap

Each phase has a hard gate. No later phase should be declared complete because a demo “runs.”

### Phase 0 — Design lock and test fixtures

**Outcome:** A narrow, explicit compatibility contract before production code changes.

1. Choose one small VLM family for the first vertical slice, based on current Unsloth/Transformers support and locally feasible VRAM use.
2. Add tiny, redistributable fixtures: one text-only set, captioning examples, VQA examples, classification examples, malformed records, missing images, multiple image sizes/orientations, and data-leakage cases.
3. Define a family profile contract and mock profile for unit tests.
4. Pre-register metrics and pass/fail thresholds for text score, retention score, training loss, VRAM, wall-clock budget, and export/inference.
5. Decide whether the first release supports classifier-head training or routes classification through label-as-text. Do not implement both before proving one.

**Gate:** Fixtures and acceptance thresholds are agreed; no model loader changes yet.

### Phase 1 — Capability detection and text-only VLM preservation

**Outcome:** A VLM can complete a text-only AutoSFT search using the correct loader while visual components remain protected by default.

1. Create architecture detection plus compatibility-profile resolution.
2. Add the mode/config validator and a human-readable compatibility report.
3. Add PEFT model/processor loading for the chosen family; add a separate Unsloth `FastVisionModel` adapter only after confirming its current API and supported family behavior.
4. Resolve component prefixes from the profile; freeze vision tower and projector/connector by default.
5. Enforce safe language-only LoRA target selection and assert that no frozen parameter is trainable.
6. Adapt text-only formatting to the native VLM chat template.
7. Add a compact pre/post visual regression harness: fixed image prompts with deterministic generation/answer normalization and a comparison report.

**Gate:**
- Existing text-only models pass their regression tests unchanged.
- A chosen VLM has zero trainable vision/projector parameters in text-only safe mode.
- Before/after visual regression remains within the pre-registered tolerance.
- An attempted unsafe target selection fails before training.

### Phase 2 — Multimodal data ingestion and collation

**Outcome:** Valid labelled image data reaches the selected model processor with correct text/image alignment.

1. Introduce canonical multimodal records alongside the existing text normalized schema; do not mutate old text records into pseudo-multimodal data.
2. Implement P0 local JSONL, HF image-column, and LLaVA/ShareGPT adapters.
3. Implement P0 classification manifest support according to the Phase 0 decision.
4. Build a processor-aware collator that supplies text tokens, attention masks, pixel values, image-grid metadata, labels, and any family-specific fields.
5. Add structured diagnostics for invalid rows, missing images, unsupported format, EXIF conversion, image-count limit, and label absence.
6. Add deterministic split and leakage checks.

**Gate:** Fixture tests verify the exact processor inputs, labels, image count, and image/text ordering for every P0 format. No training yet.

### Phase 3 — Multimodal training vertical slice

**Outcome:** One supported VLM family can train a small visual-instruction dataset through both the short search loop and winning full-finetune path.

1. Route model, processor, collator, and formatter through a shared training abstraction used by both `loop.py` and `finetune.py`.
2. Make loss masking task-aware: only assistant target spans should contribute for chat SFT; image placeholder/control tokens must not be accidentally trained as labels unless the model family requires it.
3. Preserve the `text` path and current data collator behavior exactly.
4. Wire PEFT first. Add the Unsloth vision engine behind an explicit supported-family guard, never as a blind replacement for `FastLanguageModel`.
5. Log trainable parameter counts by component (language, projector, vision) and per-batch image/token statistics.
6. Add CPU-side smoke tests using mocked processor/model plus one GPU integration smoke test.

**Gate:** A small end-to-end vision-instruction run improves its task metric over baseline, uses the intended trainable components only, and does not OOM within the registered local GPU budget.

### Phase 4 — Configuration/UI and safety UX

**Outcome:** All ways of starting a run express the same mode and are blocked consistently when invalid.

1. Add the `vision` settings section to config loading/saving with backward-compatible defaults.
2. Add CLI flags only where they map cleanly to the config model; avoid a second divergent configuration surface.
3. Update settings and full-finetune UI with a modality selector, format mapping controls, freeze controls, resolution/image-count budget, and visible compatibility report.
4. Disable Start until hard errors are resolved; distinguish warnings that require explicit acknowledgement.
5. Store resolved profile/version, processor revision, data schema summary, and validation report in run state.

**Gate:** equivalent CLI and UI configurations produce identical resolved config/validation output; invalid combinations cannot start either path.

### Phase 5 — Vision-aware parameter search

**Outcome:** AutoSFT can search only meaningful, compatible vision parameters without exploding the experimental budget.

1. Extend `ExperimentConfig` with a modality-specific sub-config; do not add vision fields to every text experiment.
2. Search in stages rather than a Cartesian explosion:
   - **Stage A:** language LoRA rank/alpha/LR with vision tower and projector frozen;
   - **Stage B:** optional projector LoRA enable/rank/LR only if Stage A plateaus and profile allows it;
   - **Stage C:** optional vision LoRA is an advanced opt-in experiment, isolated from default production search.
3. Candidate dimensions for compatible modes:
   - language LoRA rank, alpha, dropout, target preset;
   - language learning rate;
   - projector LoRA enable/rank/learning-rate multiplier;
   - freeze projector true/false where profile supports it;
   - image-resolution preset from model-supported values only;
   - batch size/accumulation constrained by measured image-token VRAM;
   - retention-replay proportion, if/when that feature exists.
4. Do **not** randomly sample raw pixel size or arbitrary module names. Resolution is selected from a model profile’s supported presets; module target sets are profile-owned.
5. Update hybrid exploitation so it perturbs only dimensions active in the winning mode and preserves immutable compatibility choices.
6. Score multi-objectively: target-task quality plus visual-retention floor, runtime, peak VRAM, invalid-sample rate, and failure count. A high captioning score cannot win if it crosses the retention floor.

**Gate:** random and hybrid search never generate an invalid configuration; search result records fully reconstruct the resolved multimodal setup; selection obeys the retention constraint.

### Phase 6 — Evaluation and retention QA

**Outcome:** Search and full finetune are measured on the task they trained for and on visual capability preservation.

1. Extend the evaluator interface to pass images and structured content to a verified image-capable judge endpoint where appropriate.
2. Keep a local deterministic evaluator for tasks with exact labels (classification accuracy, multiple-choice VQA, caption-overlap proxy) so external judges are not the only gate.
3. Add an image-aware benchmark adapter only for benchmarks that can actually be invoked with the selected evaluation stack. Do not label text-only lm-eval as multimodal support.
4. Define separate test sets for:
   - task improvement;
   - text regression;
   - visual retention/general capability;
   - hallucinated-image / image-ignored behavior;
   - data contamination and leakage.
5. Store baseline response/artifact, post-train response/artifact, score, and evaluator version for every retention sample.

**Gate:** a result cannot become “best” without successful task and retention evaluation. Judge/API failure must produce an explicit incomplete evaluation state, not a zero that silently changes ranking.

### Phase 7 — Artifacts, merge, export, and deployment QA

**Outcome:** Results can be safely consumed after training.

1. Define family-specific adapter save/reload verification.
2. Verify merged checkpoint retains required model config, processor files, image processor, chat template, special tokens, and visual projector/connector weights.
3. Treat GGUF as a separate compatibility matrix. Some VLM runtimes require a separately converted visual projector (`mmproj`) and family-specific conversion flags; the current causal-LM GGUF path must not claim VLM export success without these artifacts and a real image inference test.
4. If an architecture has no verified GGUF/mmproj exporter, offer adapter/Hugging Face artifact only and mark GGUF unavailable.
5. Extend model-card metadata with base model, family profile, supported modality, image preprocessing, retained capability measurements, dataset license/attribution, and known limits.
6. Keep upload disabled by default and require the existing explicit approval behavior before any publication.

**Gate:** reload adapter/merged artifact in a clean process; run an image-bearing inference check; where GGUF is supported, run it in the target runtime with an actual image and verify associated `mmproj`/processor assets are present.

---

## 7. QA matrix

The matrix should grow only after each row is automated. “Loads” is not a pass condition.

| Axis | Minimum coverage | Required evidence |
|---|---|---|
| Model architecture | Text-only causal LM; first supported VLM; unsupported VLM; unknown model | Correct route or preflight failure |
| Engine | PEFT; Unsloth only for verified vision family | Same trainable-component policy and test result |
| Mode | `text`; `multimodal_text_only`; `vision_instruction`; first classification route | Correct model inputs/loss/evaluation |
| Source | JSONL paths; HF image field; LLaVA/ShareGPT; classification manifest | Fixture-to-canonical-record and collator tests |
| Image input | RGB, RGBA, EXIF rotation, invalid file, missing file, oversized image, multiple images | Deterministic conversion/error report |
| Target behavior | Captioning, VQA, classification | Task metric plus sample evidence |
| Safety | Frozen tower/projector, unsafe target selection, incompatible mode, missing image field | Hard fail or parameter assertions |
| Retention | Visual baseline before/after text-only and image fine-tune | Delta report and threshold result |
| Search | Random and hybrid, mode-aware parameters | No invalid candidate; reproducible winning config |
| Resource limits | Resolution presets, batch/accumulation, long text + image samples | Peak VRAM, throughput, OOM behavior |
| Artifact | Adapter, merged HF checkpoint, supported GGUF/mmproj | Clean reload and real image inference |

### Test progression

1. **Unit tests:** schema parsing, profile resolution, freeze/target intersection, image validation, processor argument formation, search candidate validity.
2. **Offline integration:** mocked model/processor plus fixture datasets; no GPU/network requirement.
3. **GPU smoke:** one batch forward/backward and inference for the selected family.
4. **Short-run acceptance:** fixed small dataset and fixed seed; compare baseline versus tuned task/retention metrics.
5. **Search acceptance:** capped budget with stable run logging and rank selection.
6. **Full fine-tune acceptance:** winning config run, artifact reload, export verification if supported.

---

## 8. Foreseen technical risks and mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Catastrophic visual forgetting | Shared layers can affect visual grounding even if the vision tower is untouched | Freeze tower/projector by default; profile-owned language targets; retention suite is a hard gate |
| Incorrect model abstraction | VLMs often need processors and image-aware model classes | Family profiles; no generic causal-LM fallback for vision modes |
| Broken chat/image placeholder formatting | Special image tokens and content-part layout are model-specific | Always use native processor/chat template; fixture tests inspect token/field alignment |
| Loss applied to prompts/control tokens | Can train undesirable behavior or destabilize loss | Family/task-specific label construction and loss-mask tests |
| VRAM blow-up | Image tokens, pixel tensors, and vision activations are material additional cost | Profile resolution presets; preflight estimate; conservative image count/batch defaults; OOM diagnostics; update routing model |
| Parameter-search explosion | Vision adds coupled dimensions and expensive trials | Staged conditional search; profile-constrained choices; retention-constrained selection |
| Data format fragmentation | COCO, HF, LLaVA, manifests, base64 and URLs differ materially | Canonical record plus focused adapters, not one heuristic normalizer |
| Remote images | SSRF, legal/reproducibility failures, transient network variance | Disabled by default; explicit allowlist/cache policy only in later phase |
| Text-only evaluator | Existing judge cannot assess an image it never receives | Image-capable evaluator adapter plus deterministic task metrics |
| Misleading lm-eval result | Current text lm-eval does not establish VLM quality | Only advertise vision benchmark support after an image-aware backend is tested |
| Broken export | Standard causal-LM merge/GGUF may omit visual processor/projector assets | Family-specific export profiles; mmproj checks; real image inference after export |
| Docker/path visibility | Containers need image manifests and roots mounted safely | Explicit read-only dataset mount configuration, path mapping and preflight accessibility test |
| Leakage/duplicates | Image datasets often reuse or near-duplicate images | Source-ID/hash split checks and retention/eval isolation |
| Licensing/privacy | Images can carry copyrighted or personal data | Preserve dataset provenance/license fields; avoid URL scraping by default; document data handling |

---

## 9. Scope boundaries

### Included in this roadmap

- Vision-language SFT and labelled-image fine-tuning for a deliberately small set of tested model families.
- Text-only safe mode for compatible VLMs.
- Image captioning, VQA/instruction following, and one explicit classification route.
- Config validation, search, evaluation, artifact verification, and export gating.

### Explicitly deferred

- Video, audio, document-layout, 3D, and arbitrary multi-sensor modalities.
- Training a vision encoder from scratch.
- Broad full-model fine-tuning as a default.
- Unlimited multi-image/interleaved-document packing.
- Automatic downloading/scraping of arbitrary image URLs.
- Distributed/multi-node vision training.
- Claiming universal VLM support from a single successful model-family integration.

---

## 10. Recommended delivery sequence

1. Approve the first VLM family, task type, and retention metric/threshold.
2. Deliver Phases 0–1 as the first independent milestone: text-only safe VLM training plus measured vision retention.
3. Deliver Phase 2 data ingestion with fixture-driven tests before any full training loop work.
4. Deliver a single PEFT visual-instruction vertical slice in Phase 3.
5. Add config/UI gating (Phase 4), then parameter search (Phase 5).
6. Expand evaluation and artifact handling (Phases 6–7).
7. Add subsequent model families/formats only when they pass the same compatibility, retention, and artifact matrix.

The first release should optimize for **not damaging a VLM and producing auditable evidence**, not for supporting every multimodal checkpoint or dataset format immediately.

---

## 11. Definition of done

The vision extension is complete only when all of the following are true:

- Existing text-only AutoSFT behavior has regression coverage and remains intact.
- A supported VLM can run text-only AutoSFT with vision tower/projector frozen by default.
- Its before/after visual capability report meets a documented retention threshold.
- A supported image-text dataset can be preflighted, loaded, collated, trained, searched, evaluated, and reloaded from a saved artifact.
- The settings page and CLI reject invalid model/data/mode combinations before GPU work starts.
- Search does not generate invalid modality configurations and cannot select a candidate that violates the retention constraint.
- Any exported artifact is verified with image-bearing inference; unsupported GGUF/mmproj combinations are clearly blocked rather than falsely reported as completed.
- The model-family/data-format support matrix, known limitations, metrics, and reproducible commands are documented.

Until then, multimodal support should be labeled experimental and restricted to the model families covered by automated tests.
