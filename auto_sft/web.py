"""Web UI for monitoring Auto-SFT experiments."""

import os
import json
import asyncio
import csv
import io
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks, Body, File, UploadFile, Request
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel
import uvicorn

from .eval import JUDGE_BASE_ENV_VARS, JUDGE_KEY_ENV_VARS

# Load .env from project root so secrets resolve even when the server is
# started directly (loop.py does the same for CLI runs)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass


def _criterion_conflicts(
    criterion_text: str,
    configured_criteria: str,
    stamped_criteria: str = "",
    stamped_train_data: str = "",
    configured_train_data: str = "",
) -> list:
    """Describe every detectable way a custom criterion contradicts settings.

    Returns a list of {kind, expected, actual} dicts — empty when the criterion
    is consistent with the current configuration. Two independent signals are
    used, so the check still works when the client sends no provenance:
      * the rubric's own header text vs the configured category
      * the stamped provenance (category + dataset) vs current settings
    """
    from .eval import criterion_category, CRITERIA_DISPLAY_NAMES

    def display(key: str) -> str:
        return CRITERIA_DISPLAY_NAMES.get(key, (key or "").replace("_", " ").title())

    conflicts = []

    # Signal 1 — what the rubric says about itself. Works for any criterion,
    # including ones typed by hand or submitted straight to the API.
    claimed = criterion_category(criterion_text)
    if claimed and claimed != configured_criteria:
        conflicts.append({
            "kind": "category",
            "expected": display(configured_criteria),
            "actual": display(claimed),
        })

    # Signal 2 — provenance stamped by the client at generation time. Catches a
    # criterion generated for a different dataset, which the header can't reveal.
    if stamped_criteria and stamped_criteria != configured_criteria and not conflicts:
        conflicts.append({
            "kind": "category",
            "expected": display(configured_criteria),
            "actual": display(stamped_criteria),
        })
    if stamped_train_data and configured_train_data and stamped_train_data != configured_train_data:
        conflicts.append({
            "kind": "dataset",
            "expected": configured_train_data,
            "actual": stamped_train_data,
        })

    return conflicts


# Template setup
TEMPLATE_DIR = Path(__file__).parent / "templates"
jinja_env = Environment(
    loader=FileSystemLoader(TEMPLATE_DIR),
    autoescape=select_autoescape(["html", "xml"]),
)


# Default settings
DEFAULT_SETTINGS = {
    "model": "Qwen/Qwen2.5-1.5B",
    "train_data": "data/tinystories_train.jsonl",
    "eval_data": "",
    # HF dataset subsets (a.k.a. configs). Empty = dataset's default.
    "train_subset": "",
    "eval_subset": "",
    # Validation set for the FULL FINE-TUNE: rows held out to measure validation
    # loss, detect overfitting and drive early stopping. An absolute count, not a
    # share — every held-out row is used, and the cost scales with this number.
    # The parameter search doesn't take a validation set: a short probe has no
    # curve to draw, so it holds out only the few rows its judge scores.
    "validation_rows": 500,
    "finetune_early_stop": True,
    "finetune_early_stop_patience": 3,
    "run_time_minutes": 5,
    "max_steps": 0,
    "max_runs": 50,
    "engine": "peft",
    "gradient_checkpointing": False,
    "max_hours": 8,
    "seed": 42,
    "eval_criteria": "conversational",
    "hf_token": "",
    "hf_username": "",
    "hf_model_name": "",
    "eval_api_key": "",
    "eval_api_base": "https://openrouter.ai/api/v1",
    "eval_model": "anthropic/claude-haiku-4.5",
    "eval_samples": 5,
    "early_stop_runs": 12,
    "early_stop_hours": 1.0,
    "auto_finetune": False,
    "min_finetune_score": 7.0,
    # Fine-tune budget: "epochs" (whole passes over the data) or "steps"
    # (a fixed optimizer-step count). finetune_max_steps only applies to "steps".
    "finetune_budget": "epochs",
    "finetune_epochs": 1,
    "finetune_max_steps": 0,
    "max_merges": 3,
    "gguf_export": False,
    "gguf_quant_levels": ["Q8_0", "Q5_K_M", "Q4_K_M"],
    "hf_upload": True,
}


# Secrets come from the environment (or .env), not from settings.json on disk.
# A value typed into the UI still works for the session, but anything matching
# the environment is stripped before saving so tokens never land in the repo.
#
# The judge key names come from eval.py so the UI and the CLI resolve
# credentials from the same list — two divergent lookups is exactly why CLI
# searches used to score every run 0.0 while UI searches worked.
_SECRET_ENV_FALLBACKS = {
    "hf_token":     ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
    "eval_api_key": JUDGE_KEY_ENV_VARS,
}


def _subprocess_env(settings: dict) -> dict:
    """Environment for a training/fine-tune subprocess.

    Judge credentials are exported under both the AUTO_SFT_* names (what the
    docs use) and the OPENAI_* names (what the SDK uses), so the child resolves
    the same endpoint the UI does. PYTHONIOENCODING keeps model samples from
    killing the run on a cp1252 console — the child writes into a log file, and
    a stray character in a sample is not worth a dead session.
    """
    env = {**os.environ, "PYTHONIOENCODING": "utf-8:replace"}
    if settings.get("hf_token"):
        env["HF_TOKEN"] = settings["hf_token"]
    key = _text(settings, "eval_api_key")
    if key:
        for var in JUDGE_KEY_ENV_VARS:
            env[var] = key
    base = _text(settings, "eval_api_base")
    if base:
        for var in JUDGE_BASE_ENV_VARS:
            env[var] = base
    return env


def _session_elapsed_hours(session_dir: Path, state: dict) -> float:
    """How long a session has run, in hours.

    Prefers the figure the session measured for itself. The directory name looks
    like a timestamp and is tempting to subtract from `now`, but that arithmetic
    is wrong twice over: the name comes from whichever clock the training process
    had (a container an hour ahead of the host yields a *negative* elapsed), and
    for a finished session it keeps growing forever instead of reporting how long
    the run actually took.

    Falls through name → ISO stamps → directory mtime, so a session with no
    recorded figure still gets a plausible number. Never raises: an unguarded
    strptime on the name used to 500 the whole session list — and with it the
    dashboard — for one oddly-named directory.
    """
    recorded = state.get("elapsed_hours")
    if isinstance(recorded, (int, float)) and not isinstance(recorded, bool) and recorded >= 0:
        return float(recorded)

    try:
        started = datetime.strptime(session_dir.name[:15], "%Y%m%d_%H%M%S")
        derived = (datetime.now() - started).total_seconds() / 3600
        if derived >= 0:
            return derived
    except (ValueError, TypeError):
        pass

    for key in ("updated_at", "completed_at"):
        stamp = state.get(key)
        if isinstance(stamp, str) and stamp:
            try:
                elapsed = (datetime.now() - datetime.fromisoformat(stamp)).total_seconds() / 3600
                if elapsed >= 0:
                    return elapsed
            except ValueError:
                continue

    try:
        mtime = datetime.fromtimestamp(session_dir.stat().st_mtime)
        return max(0.0, (datetime.now() - mtime).total_seconds() / 3600)
    except OSError:
        return 0.0


def _safe_child_dir(parent: Path, name: str) -> Path:
    """Resolve `name` inside `parent`, refusing anything that escapes it.

    Session IDs reach delete endpoints straight from the URL, so a plain-name
    check plus a containment check is what stands between an id and `../`.
    """
    if not name or name in (".", "..") or Path(name).name != name:
        raise HTTPException(400, "Invalid session ID")
    target = (parent / name).resolve()
    if target != parent.resolve() and parent.resolve() not in target.parents:
        raise HTTPException(400, "Invalid session ID")
    return target


def _text(settings: dict, key: str) -> str:
    """A settings value as trimmed text, tolerating null.

    An empty field in the UI can reach settings.json as JSON null (an empty
    number input stringifies to null), and `None.strip()` would take the whole
    run down at launch — so coerce rather than assume.
    """
    return str(settings.get(key) or "").strip()


_REQUIRED_SETTINGS = [("model", "Base Model"), ("train_data", "Training Data")]


def _missing_required_setting(settings: dict) -> str | None:
    """Name of the first required setting that's empty, or None if all are set.

    Both `--model` and `--train-data` go straight into a subprocess argv; an
    empty value there raises deep inside asyncio's exec rather than saying
    which field needs filling in.
    """
    for key, label in _REQUIRED_SETTINGS:
        if not _text(settings, key):
            return label
    return None


def _validation_rows(settings: dict) -> int:
    """Configured validation set size for the fine-tune, in rows.

    The split helper caps it at half the dataset, so this only guards against
    nonsense input. 0 is allowed and means "no validation curve".
    """
    try:
        return max(0, int(float(settings.get("validation_rows") or 0)))
    except (TypeError, ValueError):
        return 500


def _finetune_epochs(settings: dict) -> int:
    """Configured epoch budget for the full fine-tune (at least 1)."""
    try:
        return max(1, int(float(settings.get("finetune_epochs") or 1)))
    except (TypeError, ValueError):
        return 1


def _finetune_max_steps(settings: dict) -> int:
    """Step budget for the full fine-tune, or 0 when it runs in epoch mode.

    Only honoured when the budget selector says "steps", so switching the mode
    back to epochs doesn't need the step field cleared as well.
    """
    if str(settings.get("finetune_budget", "epochs")).lower() != "steps":
        return 0
    try:
        return max(0, int(float(settings.get("finetune_max_steps") or 0)))
    except (TypeError, ValueError):
        return 0


def _env_secret(env_vars: tuple) -> str:
    for var in env_vars:
        value = os.environ.get(var, "").strip()
        if value:
            return value
    return ""


def load_settings(config_dir: Path) -> dict:
    """Load settings from config file, filling secret fields from env vars."""
    settings_file = config_dir / "settings.json"
    if settings_file.exists():
        with open(settings_file) as f:
            saved = json.load(f)
            settings = {**DEFAULT_SETTINGS, **saved}
    else:
        settings = DEFAULT_SETTINGS.copy()
    for key, env_vars in _SECRET_ENV_FALLBACKS.items():
        if not settings.get(key):
            settings[key] = _env_secret(env_vars)
    return settings


def save_settings(config_dir: Path, settings: dict) -> None:
    """Save settings to config file — never persisting env-sourced secrets."""
    config_dir.mkdir(parents=True, exist_ok=True)
    to_save = dict(settings)
    for key, env_vars in _SECRET_ENV_FALLBACKS.items():
        if to_save.get(key) and to_save[key] == _env_secret(env_vars):
            to_save[key] = ""
    settings_file = config_dir / "settings.json"
    with open(settings_file, "w") as f:
        json.dump(to_save, f, indent=2)


def create_app(runs_dir: str = "runs", config_dir: str = "config") -> FastAPI:
    """Create the FastAPI app."""
    app = FastAPI(title="Auto-SFT")
    runs_path = Path(runs_dir)
    config_path = Path(config_dir)
    
    # Track running processes
    training_process = {"running": False, "session_id": None}
    finetune_process  = {"running": False, "output_dir": None}

    def _reconcile_state(state: dict, state_file: Path, active_session_id: Optional[str]) -> dict:
        """
        If a state.json claims 'running'/'stopping' but the session is not
        currently active (e.g. after a container restart or crash), rewrite
        it to 'interrupted' so the UI doesn't show a ghost running session.
        """
        if state.get("status") in ("running", "stopping", "starting"):
            if state.get("session_id") != active_session_id:
                state["status"] = "interrupted"
                try:
                    with open(state_file, "w") as f:
                        json.dump(state, f, indent=2)
                except OSError:
                    pass
        return state

    # Health check
    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {"status": "healthy", "runs_dir": str(runs_path), "config_dir": str(config_path)}

    # HTML pages
    @app.get("/", response_class=HTMLResponse)
    async def index():
        """Main dashboard."""
        template = jinja_env.get_template("dashboard.html")
        return HTMLResponse(content=template.render())

    @app.get("/settings", response_class=HTMLResponse)
    async def settings_page():
        """Settings page."""
        template = jinja_env.get_template("settings.html")
        return HTMLResponse(content=template.render())

    @app.get("/finetune", response_class=HTMLResponse)
    async def finetune_page():
        """Full fine-tune page."""
        template = jinja_env.get_template("finetune.html")
        return HTMLResponse(content=template.render())

    # API: Sessions
    @app.get("/api/sessions")
    async def list_sessions():
        """List all training sessions."""
        sessions = []
        if not runs_path.exists():
            return {"sessions": sessions}
        for session_dir in sorted(runs_path.iterdir(), reverse=True):
            if session_dir.is_dir():
                state_file = session_dir / "state.json"
                if state_file.exists():
                    try:
                        with open(state_file) as f:
                            state = json.load(f)
                    except (json.JSONDecodeError, ValueError):
                        continue  # mid-write — skip this session for now

                    state = _reconcile_state(state, state_file, training_process["session_id"])
                    elapsed_hours = _session_elapsed_hours(session_dir, state)

                    sessions.append({
                        "id": session_dir.name,
                        "run_count": state.get("run_count", 0),
                        "current_run": state.get("current_run", 0),
                        "max_runs": state.get("max_runs", 0),
                        "best_score": state.get("best_score", 0),
                        "status": state.get("status", "unknown"),
                        "elapsed_hours": elapsed_hours,
                        "max_hours": state.get("max_hours", 0),
                    })
        return {"sessions": sessions}

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str):
        """Get session details."""
        session_dir = _safe_child_dir(runs_path, session_id)
        if not session_dir.exists():
            raise HTTPException(404, "Session not found")

        state_file = session_dir / "state.json"
        state = {}
        if state_file.exists():
            try:
                with open(state_file) as f:
                    state = json.load(f)
                state = _reconcile_state(state, state_file, training_process["session_id"])
            except (json.JSONDecodeError, ValueError):
                pass  # mid-write — return empty state

        state["elapsed_hours"] = _session_elapsed_hours(session_dir, state)
        state["elapsed_minutes"] = state["elapsed_hours"] * 60

        runs = []
        runs_file = session_dir / "runs.jsonl"
        if runs_file.exists():
            with open(runs_file) as f:
                for line in f:
                    if line.strip():
                        runs.append(json.loads(line))

        best = None
        best_file = session_dir / "best.json"
        if best_file.exists():
            with open(best_file) as f:
                best = json.load(f)

        return {"id": session_id, "state": state, "runs": runs, "best": best}

    @app.get("/api/sessions/{session_id}/runs/{run_id}")
    async def get_run(session_id: str, run_id: int):
        """Get a specific run with samples."""
        session_dir = _safe_child_dir(runs_path, session_id)
        if not session_dir.exists():
            raise HTTPException(404, "Session not found")

        runs_file = session_dir / "runs.jsonl"
        if not runs_file.exists():
            raise HTTPException(404, "No runs found")

        with open(runs_file) as f:
            for line in f:
                if line.strip():
                    run = json.loads(line)
                    if run.get("run_id") == run_id:
                        return run

        raise HTTPException(404, "Run not found")

    # API: Settings
    @app.get("/api/settings")
    async def get_settings():
        """Get current settings."""
        return load_settings(config_path)
    
    @app.put("/api/settings")
    async def update_settings(settings: dict = Body(default={})):
        """Update settings."""
        current = load_settings(config_path)
        current.update(settings)
        save_settings(config_path, current)
        return {"status": "ok", "settings": current}

    @app.post("/api/settings/reset")
    async def reset_settings():
        """Reset settings to defaults."""
        save_settings(config_path, DEFAULT_SETTINGS.copy())
        return {"status": "ok", "settings": DEFAULT_SETTINGS.copy()}

    # API: Data files
    @app.get("/api/files")
    async def list_files():
        """List available data files in the data directory."""
        from .data.loader import is_supported_data_file

        data_dir = Path("data")
        if not data_dir.exists():
            return {"files": []}
        files = []
        for f in sorted(data_dir.iterdir()):
            if f.is_file() and is_supported_data_file(f.name):
                files.append({
                    "name": f.name,
                    "path": f"data/{f.name}",
                    "size_kb": round(f.stat().st_size / 1024, 1),
                })
        return {"files": files}

    @app.get("/api/files/formats")
    async def list_file_formats():
        """Extensions the data loader accepts — drives the upload UI's filter."""
        from .data.loader import UPLOAD_EXTENSIONS
        return {"extensions": list(UPLOAD_EXTENSIONS)}

    @app.get("/api/data/info")
    async def data_info(
        source: str = "",
        subset: str = "",
        split: str = "train",
        eval_samples: Optional[int] = None,
        validation_rows: Optional[int] = None,
        eval_data: Optional[str] = None,
    ):
        """Describe a dataset without loading it: subsets, entry count, splits.

        Drives the Subset dropdown and the coverage estimate on the Configuration
        page. Hub lookups happen off the event loop, and a failure is reported in
        the payload rather than as an HTTP error — the UI treats "couldn't ask"
        as "no extra information", never as a blocked configuration.

        The eval_* parameters carry the live (possibly unsaved) form values, so
        the holdout preview reflects what the user is editing rather than what
        was last saved.
        """
        from .data.loader import describe_source

        if not source.strip():
            return {"kind": None, "rows": None, "subsets": [], "subset_required": False,
                    "splits": {}, "error": None}

        info = await asyncio.to_thread(describe_source, source.strip(), subset.strip(), split)

        # Add the resolved split so the UI shows the same train/validation counts
        # the fine-tune will actually use — including the cap that applies when
        # the requested validation set would starve training.
        settings = load_settings(config_path)
        info["eval_samples"] = int(eval_samples if eval_samples is not None
                                   else (settings.get("eval_samples", 5) or 5))
        info["validation_rows"] = (max(0, int(validation_rows))
                                   if validation_rows is not None
                                   else _validation_rows(settings))
        info["has_eval_data"] = bool(eval_data.strip()) if eval_data is not None \
            else bool(_text(settings, "eval_data"))
        if info.get("rows"):
            from .data.loader import MAX_HOLDOUT_FRACTION
            wanted = max(info["validation_rows"], info["eval_samples"])
            capped = max(1, int(info["rows"] * MAX_HOLDOUT_FRACTION))
            n = min(wanted, capped)
            info["holdout_rows"] = 0 if info["has_eval_data"] else n
            info["holdout_note"] = ("" if info["has_eval_data"] or n >= wanted else
                                    f"capped at {n:,} — {wanted:,} validation rows would "
                                    f"leave too little to train on")
            info["train_rows"] = info["rows"] - info["holdout_rows"]
        return info

    @app.get("/api/search-space")
    async def search_space():
        """The search space's batch dimensions, so the UI can estimate coverage
        without hardcoding (and drifting from) the values in params.py."""
        from .params import BATCH_SIZES, GRADIENT_ACCUMULATION
        return {"batch_sizes": list(BATCH_SIZES),
                "gradient_accumulation": list(GRADIENT_ACCUMULATION)}

    @app.post("/api/upload")
    async def upload_file(file: UploadFile = File(...)):
        """Upload a dataset file to the data directory."""
        from .data.loader import is_supported_data_file, UPLOAD_EXTENSIONS

        safe_name = Path(file.filename).name  # strip any path components
        if not is_supported_data_file(safe_name):
            raise HTTPException(
                400,
                "Unsupported file type. Supported: " + ", ".join(UPLOAD_EXTENSIONS),
            )
        data_dir = Path("data")
        data_dir.mkdir(parents=True, exist_ok=True)
        content = await file.read()
        with open(data_dir / safe_name, "wb") as f:
            f.write(content)
        return {
            "status": "ok",
            "filename": safe_name,
            "path": f"data/{safe_name}",
            "size_kb": round(len(content) / 1024, 1),
        }

    # API: Training controls
    class TrainStartRequest(BaseModel):
        custom_criterion: str = ""
        # Provenance of the criterion, sent by the settings page so the server can
        # tell a deliberate override from a stale cached one. Both optional —
        # the header check below works even when they're absent (CLI, old client).
        criterion_criteria: str = ""    # category it was generated for
        criterion_train_data: str = ""  # dataset it was generated from
        # Set once the user has seen the mismatch warning and chosen to proceed.
        force_criterion: bool = False

    @app.post("/api/runs/start")
    async def start_training(background_tasks: BackgroundTasks, body: TrainStartRequest = Body(TrainStartRequest())):
        """Start a new training run."""
        if training_process["running"]:
            raise HTTPException(400, "Training already running")

        settings = load_settings(config_path)

        missing = _missing_required_setting(settings)
        if missing:
            raise HTTPException(400, f"{missing} is required — set it on the Settings page.")

        # Pre-flight: verify train_data exists if it looks like a local file path
        # (carries a known dataset extension). HuggingFace dataset names like
        # "owner/dataset-name" pass through and are resolved by the data loader.
        from .data.loader import is_supported_data_file

        train_data = settings.get("train_data", "")
        if train_data and is_supported_data_file(train_data):
            p = Path(train_data)
            if not p.exists():
                raise HTTPException(
                    400,
                    f"Training data file not found: '{train_data}'. "
                    "Upload it via the Settings page or check the path."
                )

        # A custom criterion overrides eval_criteria outright, so a stale one
        # silently optimises the whole search for the wrong objective. Refuse to
        # start on a detectable contradiction unless the user has confirmed it.
        if body.custom_criterion.strip() and not body.force_criterion:
            conflicts = _criterion_conflicts(
                body.custom_criterion,
                settings.get("eval_criteria", "conversational"),
                body.criterion_criteria,
                body.criterion_train_data,
                train_data,
            )
            if conflicts:
                raise HTTPException(409, {
                    "error": "criterion_mismatch",
                    "conflicts": conflicts,
                    "message": (
                        "The scoring criterion does not match your current settings. "
                        "A custom criterion overrides the Evaluation Criteria dropdown "
                        "entirely, so the search would be scored on the criterion below."
                    ),
                })

        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Write initial state.json immediately so the dashboard shows the session
        # before the subprocess has a chance to start up and write its own state.
        session_dir = runs_path / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        with open(session_dir / "state.json", "w") as f:
            json.dump({
                "session_id": session_id,
                "run_count": 0,
                "current_run": 0,
                "max_runs": settings.get("max_runs", 50),
                "elapsed_hours": 0,
                "max_hours": settings.get("max_hours", 8),
                "best_score": 0.0,
                "status": "starting",
                "updated_at": datetime.now().isoformat(),
                "configured_category": settings.get("eval_criteria", "conversational"),
            }, f, indent=2)

        # Persist custom criterion for the subprocess (written to session dir)
        if body.custom_criterion.strip():
            criterion_file = session_dir / "custom_criterion.txt"
            criterion_file.write_text(body.custom_criterion.strip())
            settings["_custom_criterion_path"] = str(criterion_file)

        training_process["running"] = True
        training_process["session_id"] = session_id

        background_tasks.add_task(run_training, settings, session_id, runs_path, training_process, finetune_process)

        return {"status": "started", "session_id": session_id}

    class CriterionRequest(BaseModel):
        # Optional overrides from the current (possibly unsaved) settings form.
        # When provided, these take precedence over the saved settings.json so the
        # user can preview a criterion for the dropdown value they just picked
        # without having to save first.
        eval_criteria: Optional[str] = None
        eval_model: Optional[str] = None
        eval_api_base: Optional[str] = None
        eval_api_key: Optional[str] = None
        train_data: Optional[str] = None

    @app.post("/api/train/criterion")
    async def preview_criterion(body: CriterionRequest = Body(CriterionRequest())):
        """Generate the adaptive scoring criterion for the current dataset/criteria
        without starting a full search run. Returns the rubric text for user review.

        Accepts optional overrides from the live settings form so the preview
        reflects unsaved dropdown/field changes."""
        from openai import OpenAI
        from .eval import generate_adaptive_criterion, RubricGenerationError
        from .data.loader import load_training_data
        import itertools

        settings = load_settings(config_path)

        # Prefer live form values (if sent and non-empty) over saved settings.
        def _pick(override, key, default=""):
            return override if (override is not None and str(override).strip()) else settings.get(key, default)

        eval_criteria = _pick(body.eval_criteria, "eval_criteria", "conversational")
        eval_model    = _pick(body.eval_model, "eval_model", "anthropic/claude-haiku-4.5")
        train_data    = _pick(body.train_data, "train_data", "")
        # For the API key, an explicit form value wins; otherwise fall back to
        # saved settings, then the environment — through the same resolver the
        # CLI uses, so this path can't drift from it again.
        from .eval import resolve_judge_credentials
        api_key, api_base, _ = resolve_judge_credentials(
            _pick(body.eval_api_key, "eval_api_key", ""),
            _pick(body.eval_api_base, "eval_api_base", ""),
        )
        client = OpenAI(api_key=api_key or "dummy", base_url=api_base)

        try:
            raw = await asyncio.to_thread(
                lambda: list(itertools.islice(load_training_data(train_data), 200))
            )
            criterion = await asyncio.to_thread(
                generate_adaptive_criterion,
                client,
                eval_model,
                raw,
                eval_criteria,
            )
            # Return the provenance alongside the text so the client can stamp it
            # and later detect that the criterion has gone stale.
            return {
                "criterion": criterion,
                "eval_criteria": eval_criteria,
                "train_data": train_data,
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            }
        except RubricGenerationError as e:
            raise HTTPException(500, f"LLM returned an invalid rubric: {e}")
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(500, f"Criterion generation failed: {e}")

    @app.post("/api/runs/stop")
    async def stop_training():
        """Stop the current training run."""
        if not training_process["running"]:
            raise HTTPException(400, "No training running")
        
        stop_file = runs_path / training_process["session_id"] / "stop.flag"
        stop_file.parent.mkdir(parents=True, exist_ok=True)
        stop_file.touch()

        # Immediately flip state.json to "stopping" so the dashboard reflects it
        # without waiting for the subprocess to finish its current run.
        state_file = runs_path / training_process["session_id"] / "state.json"
        try:
            if state_file.exists():
                with open(state_file) as f:
                    state = json.load(f)
                state["status"] = "stopping"
                state["updated_at"] = datetime.now().isoformat()
                with open(state_file, "w") as f:
                    json.dump(state, f, indent=2)
        except (json.JSONDecodeError, ValueError):
            pass  # caught the logger mid-write — the stop.flag above already did the job

        return {"status": "stopping", "session_id": training_process["session_id"]}

    @app.get("/api/runs/status")
    async def training_status():
        """Get current training status, including whether a stop has been requested."""
        result = dict(training_process)
        if training_process["running"] and training_process["session_id"]:
            stop_flag = runs_path / training_process["session_id"] / "stop.flag"
            result["stopping"] = stop_flag.exists()
        else:
            result["stopping"] = False
        return result
    
    # API: Export
    @app.get("/api/sessions/{session_id}/log")
    async def get_session_log(session_id: str, lines: int = 100):
        """Return the last N lines of the training log for a session."""
        log_path = _safe_child_dir(runs_path, session_id) / "training.log"
        if not log_path.exists():
            return {"lines": [], "exists": False}
        with open(log_path, encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
        tail = [l.rstrip() for l in all_lines[-lines:]]
        return {"lines": tail, "exists": True, "total": len(all_lines)}

    @app.get("/api/sessions/{session_id}/export/json")
    async def export_json(session_id: str):
        """Export best config as JSON."""
        session_dir = _safe_child_dir(runs_path, session_id)
        if not session_dir.exists():
            raise HTTPException(404, "Session not found")
        
        best_file = session_dir / "best.json"
        if not best_file.exists():
            raise HTTPException(404, "No best config found")
        
        with open(best_file) as f:
            best = json.load(f)
        
        content = json.dumps(best, indent=2)
        return StreamingResponse(
            iter([content]),
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename=best_config_{session_id}.json"}
        )
    
    @app.get("/api/sessions/{session_id}/export/csv")
    async def export_csv(session_id: str):
        """Export all runs as CSV."""
        session_dir = _safe_child_dir(runs_path, session_id)
        if not session_dir.exists():
            raise HTTPException(404, "Session not found")
        
        runs_file = session_dir / "runs.jsonl"
        if not runs_file.exists():
            raise HTTPException(404, "No runs found")
        
        runs = []
        with open(runs_file) as f:
            for line in f:
                if line.strip():
                    runs.append(json.loads(line))
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        writer.writerow([
            "run_id", "score", "is_best", "training_time_s",
            "r", "alpha", "dropout", "target_modules",
            "learning_rate", "batch_size", "gradient_accumulation",
            "warmup_ratio", "max_seq_length", "timestamp"
        ])
        
        for run in runs:
            c = run.get("config", {})
            lora = c.get("lora", {})
            train = c.get("training", {})
            writer.writerow([
                run.get("run_id", ""),
                run.get("score", ""),
                run.get("is_best", False),
                run.get("training_time_seconds", ""),
                lora.get("r", ""),
                lora.get("alpha", ""),
                lora.get("dropout", ""),
                ",".join(lora.get("target_modules", [])),
                train.get("learning_rate", ""),
                train.get("batch_size", ""),
                train.get("gradient_accumulation_steps", ""),
                train.get("warmup_ratio", ""),
                train.get("max_seq_length", ""),
                run.get("timestamp", ""),
            ])
        
        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=runs_{session_id}.csv"}
        )

    # API: Fine-tune
    @app.get("/api/finetune/best")
    async def get_best_config():
        """Return the best config from the most recent search."""
        best_file = runs_path / "best_config.json"
        if not best_file.exists():
            raise HTTPException(404, "No best config found — complete a hyperparameter search first.")
        with open(best_file) as f:
            return json.load(f)

    @app.get("/api/finetune/log")
    async def get_finetune_log(lines: int = 200):
        """Return the last N lines of the active fine-tune log, with control chars stripped."""
        import re
        output_dir = finetune_process.get("output_dir")
        if not output_dir:
            return {"lines": [], "exists": False}
        log_path = Path(output_dir) / "finetune.log"
        if not log_path.exists():
            return {"lines": [], "exists": False}
        with open(log_path, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        # Strip ANSI escape sequences and tqdm carriage-return rewrites.
        # For lines that overwrite themselves (\r), keep only the final segment.
        ansi_escape = re.compile(r'\x1b\[[0-9;]*[A-Za-z]|\x1b\[[\d;]*m')
        raw = ansi_escape.sub('', raw)
        # Split on \r or \n; for each logical line keep the last \r-segment
        all_lines = []
        for line in raw.split('\n'):
            segments = line.split('\r')
            cleaned = segments[-1].rstrip()
            if cleaned:
                all_lines.append(cleaned)
        tail = all_lines[-lines:]
        return {"lines": tail, "exists": True, "total": len(all_lines)}

    @app.get("/api/finetune/status")
    async def get_finetune_status():
        """Return current fine-tune process status plus live state.json if available."""
        result = dict(finetune_process)
        output_dir = finetune_process["output_dir"]
        if not output_dir:
            # In-memory state is gone (e.g. server restart) — fall back to the
            # newest fine-tune directory on disk so the page isn't just empty.
            finetuned_path = Path("finetuned")
            if finetuned_path.exists():
                candidates = sorted(
                    (d for d in finetuned_path.iterdir()
                     if d.is_dir() and (d / "state.json").exists()),
                    key=lambda d: d.name, reverse=True,
                )
                if candidates:
                    output_dir = str(candidates[0])
                    result["output_dir"] = output_dir
                    result["running"] = False
        if output_dir:
            state_file = Path(output_dir) / "state.json"
            if state_file.exists():
                try:
                    with open(state_file) as f:
                        result["state"] = json.load(f)
                except (json.JSONDecodeError, ValueError):
                    pass  # file exists but is empty or mid-write — skip this poll
        return result

    @app.post("/api/finetune/start")
    async def start_finetune(background_tasks: BackgroundTasks, data: dict = Body(default={})):
        """Start a full fine-tuning run using the winning hyperparameters."""
        if finetune_process["running"]:
            raise HTTPException(400, "Fine-tuning already running")

        best_file = runs_path / "best_config.json"
        if not best_file.exists():
            raise HTTPException(404, "No best config found — complete a hyperparameter search first.")

        settings          = load_settings(config_path)

        missing = _missing_required_setting(settings)
        if missing:
            raise HTTPException(400, f"{missing} is required — set it on the Settings page.")

        min_score         = float(settings.get("min_finetune_score", 0.0))
        force             = bool(data.get("force", False))

        # Score gate — warn client if best score is below threshold, unless forced
        if min_score > 0 and not force:
            best_score = 0.0
            try:
                # Find the most recent completed session's best_score
                session_dirs = sorted(
                    [d for d in runs_path.iterdir() if d.is_dir()],
                    key=lambda d: d.name, reverse=True
                )
                for sd in session_dirs:
                    sf = sd / "state.json"
                    if sf.exists():
                        with open(sf) as f:
                            st = json.load(f)
                        best_score = float(st.get("best_score", 0.0))
                        break
            except Exception:
                pass
            if best_score < min_score:
                return {
                    "status": "score_below_threshold",
                    "best_score": best_score,
                    "min_score": min_score,
                }

        epochs            = _finetune_epochs(settings)
        max_steps         = _finetune_max_steps(settings)
        gguf_export       = bool(settings.get("gguf_export", False))
        gguf_quant_levels = settings.get("gguf_quant_levels", [])
        hf_upload         = bool(settings.get("hf_upload", True))
        output_dir        = f"finetuned/{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        finetune_process["running"]    = True
        finetune_process["output_dir"] = output_dir

        background_tasks.add_task(
            run_finetune_task, settings, str(best_file), epochs, output_dir, finetune_process,
            gguf_export=gguf_export, gguf_quant_levels=gguf_quant_levels, hf_upload=hf_upload,
            max_steps=max_steps,
        )
        return {"status": "started", "output_dir": output_dir}

    @app.post("/api/finetune/stop")
    async def stop_finetune():
        """Stop a running fine-tune by dropping a stop flag."""
        if not finetune_process["running"]:
            raise HTTPException(400, "No fine-tuning running")
        stop_flag = Path(finetune_process["output_dir"]) / "stop.flag"
        stop_flag.parent.mkdir(parents=True, exist_ok=True)
        stop_flag.touch()
        return {"status": "stopping"}

    @app.get("/api/merges")
    async def list_merges():
        """List all stored fine-tuned model runs with sizes."""
        finetuned_path = Path("finetuned")
        if not finetuned_path.exists():
            return {"merges": []}
        merges = []
        for run_dir in sorted(finetuned_path.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue
            state_file = run_dir / "state.json"
            state = {}
            if state_file.exists():
                with open(state_file) as f:
                    state = json.load(f)
            merged_dir = run_dir / "merged"
            merged_size = sum(f.stat().st_size for f in merged_dir.rglob("*") if f.is_file()) \
                          if merged_dir.exists() else 0
            zip_path = run_dir / "merged.zip"
            merges.append({
                "run_id":            run_dir.name,
                "status":            state.get("status", "unknown"),
                "completed_at":      state.get("completed_at"),
                "merged_size_bytes": merged_size,
                "has_merged":        merged_dir.exists(),
                "has_zip":           zip_path.exists(),
            })
        return {"merges": merges}

    @app.delete("/api/merges/{run_id}")
    async def delete_merge(run_id: str):
        """Delete a fine-tuned model run directory."""
        import re, shutil
        if not re.match(r"^\d{8}_\d{6}$", run_id):
            raise HTTPException(400, "Invalid run ID")
        run_dir = Path("finetuned") / run_id
        if not run_dir.exists():
            raise HTTPException(404, "Run not found")
        await asyncio.to_thread(shutil.rmtree, run_dir)
        return {"status": "deleted"}

    # API: Storage & Cleanup
    @app.get("/api/storage")
    async def get_storage():
        """Return disk usage for cached HF models and hyperparameter search sessions."""
        import re

        # HuggingFace model cache
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        cached_models = []
        if cache_dir.exists():
            for model_dir in sorted(cache_dir.iterdir()):
                if model_dir.is_dir() and model_dir.name.startswith("models--"):
                    model_id = model_dir.name[len("models--"):].replace("--", "/", 1)
                    size = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file())
                    cached_models.append({
                        "model_id": model_id,
                        "dir_name": model_dir.name,
                        "size_bytes": size,
                    })

        # Training sessions
        sessions = []
        if runs_path.exists():
            for session_dir in sorted(runs_path.iterdir(), reverse=True):
                if not session_dir.is_dir():
                    continue
                # Any directory holding a session belongs here, including the
                # custom --session-id names a timestamp pattern would exclude —
                # otherwise a stray session can't be found or cleaned up.
                if not (session_dir / "state.json").exists() \
                        and not re.match(r"^\d{8}_\d{6}", session_dir.name):
                    continue
                size = sum(f.stat().st_size for f in session_dir.rglob("*") if f.is_file())
                state = {}
                state_file = session_dir / "state.json"
                if state_file.exists():
                    try:
                        with open(state_file) as f:
                            state = json.load(f)
                        state = _reconcile_state(state, state_file, training_process["session_id"])
                    except (json.JSONDecodeError, ValueError):
                        pass
                sessions.append({
                    "session_id": session_dir.name,
                    "status": state.get("status", "unknown"),
                    "size_bytes": size,
                })

        return {"cached_models": cached_models, "sessions": sessions}

    @app.delete("/api/storage/cache/{dir_name}")
    async def delete_cached_model(dir_name: str):
        """Delete a specific model from the HuggingFace hub cache."""
        import re, shutil
        if not re.match(r"^models--[\w\-\.]+(--[\w\-\.]+)+$", dir_name):
            raise HTTPException(400, "Invalid cache directory name")
        model_dir = Path.home() / ".cache" / "huggingface" / "hub" / dir_name
        if not model_dir.exists():
            raise HTTPException(404, "Cached model not found")
        await asyncio.to_thread(shutil.rmtree, model_dir)
        return {"status": "deleted", "dir_name": dir_name}

    @app.delete("/api/storage/runs/{session_id}")
    async def delete_run_session(session_id: str):
        """Delete a hyperparameter search session directory."""
        import shutil
        # Accepts custom --session-id names as well as timestamps; the guard is
        # containment (no traversal), not a naming convention.
        session_dir = _safe_child_dir(runs_path, session_id)
        if not session_dir.exists():
            raise HTTPException(404, "Session not found")
        if training_process.get("session_id") == session_id:
            raise HTTPException(400, "Cannot delete the currently active training session")
        await asyncio.to_thread(shutil.rmtree, session_dir)
        return {"status": "deleted", "session_id": session_id}

    @app.get("/api/finetune/download/{run_id}")
    async def download_merge(run_id: str):
        """Zip the merged model directory and return it as a download."""
        import re, zipfile
        if not re.match(r"^\d{8}_\d{6}$", run_id):
            raise HTTPException(400, "Invalid run ID")
        merged_dir = Path("finetuned") / run_id / "merged"
        if not merged_dir.exists():
            raise HTTPException(404, "Merged model not found for this run")
        zip_path = Path("finetuned") / run_id / "merged.zip"
        if not zip_path.exists():
            def _make_zip():
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
                    for fpath in sorted(merged_dir.rglob("*")):
                        if fpath.is_file():
                            zf.write(fpath, arcname=fpath.relative_to(merged_dir.parent))
            await asyncio.to_thread(_make_zip)
        filename = f"model_{run_id}.zip"
        return FileResponse(
            str(zip_path),
            media_type="application/zip",
            filename=filename,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return app


async def run_training(settings: dict, session_id: str, runs_path: Path, training_process: dict, finetune_process: dict):
    """Run training in background."""
    import sys

    try:
        cmd = [
            sys.executable, "-m", "auto_sft.loop",
            "--model", settings["model"],
            "--train-data", settings["train_data"],
            "--run-time", str(settings["run_time_minutes"]),
            "--max-steps", str(int(settings.get("max_steps", 0) or 0)),
            "--max-runs", str(settings["max_runs"]),
            "--max-hours", str(settings["max_hours"]),
            "--seed", str(settings["seed"]),
            "--eval-criteria", settings.get("eval_criteria", "conversational"),
            "--eval-model", settings.get("eval_model", "anthropic/claude-haiku-4.5"),
            "--eval-samples", str(int(settings.get("eval_samples", 5))),
            "--early-stop-runs", str(int(settings.get("early_stop_runs", 12))),
            "--early-stop-hours", str(float(settings.get("early_stop_hours", 1.0))),
            "--session-id", session_id,
            # Without this the child writes its run data to the default "runs"
            # directory while the server reads the one it was started with, so a
            # server run with --runs-dir shows an empty, permanently "interrupted"
            # session. Identical paths in the default setup, which hid it.
            "--output", str(runs_path),
            "--no-web",
        ]
        # Only pass --eval-data if a path is configured; omitting it holds out
        # part of the training data instead
        if _text(settings, "eval_data"):
            cmd.extend(["--eval-data", _text(settings, "eval_data")])
        if _text(settings, "train_subset"):
            cmd.extend(["--train-subset", _text(settings, "train_subset")])
        if _text(settings, "eval_subset"):
            cmd.extend(["--eval-subset", _text(settings, "eval_subset")])
        # Deliberately NOT passing --eval-split-percent: that share is the
        # fine-tune's validation set. A search run is a short probe with no
        # validation curve to draw, so holding back thousands of rows from every
        # run would cost training data for nothing. The search holds out only the
        # handful of rows its judge scores.
        # Training engine + speed/VRAM tradeoffs
        if settings.get("engine") in ("peft", "unsloth"):
            cmd.extend(["--engine", settings["engine"]])
        if settings.get("gradient_checkpointing"):
            cmd.append("--gradient-checkpointing")
        # Pass custom criterion file if provided
        if settings.get("_custom_criterion_path"):
            cmd.extend(["--custom-criterion", settings["_custom_criterion_path"]])

        proc_env = _subprocess_env(settings)

        # Redirect output to a log file — using PIPE + wait() deadlocks when the
        # buffer fills up during long training runs.
        session_dir = runs_path / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        log_path = session_dir / "training.log"

        with open(log_path, "w", encoding="utf-8", errors="replace") as log_f:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                env=proc_env,
                stdout=log_f,
                stderr=log_f,
            )
            await process.wait()

        if process.returncode != 0:
            print(f"[web] Training subprocess exited with code {process.returncode}. "
                  f"See {log_path} for details.")
        else:
            # Clean exit — check whether the user manually stopped the search.
            # If they did, respect that decision and don't auto-launch fine-tune.
            was_manually_stopped = False
            try:
                state_file = runs_path / session_id / "state.json"
                if state_file.exists():
                    with open(state_file) as _sf:
                        _st = json.load(_sf)
                    was_manually_stopped = _st.get("status") == "stopped"
            except Exception:
                pass

            if not was_manually_stopped and settings.get("auto_finetune") and not finetune_process["running"]:
                # Auto-finetune enabled and search completed naturally — kick off fine-tune.
                # Read the score straight from best_config.json — the file that gates
                # (and feeds) the fine-tune below — rather than state.json, which may be
                # missing, mid-write, or unparseable at this exact moment.
                best_file = runs_path / "best_config.json"
                if best_file.exists():
                    best_score = None
                    try:
                        with open(best_file) as _bf:
                            best_score = json.load(_bf).get("score")
                    except Exception as e:
                        print(f"[web] Could not read best score from {best_file}: {e}")

                    min_score = float(settings.get("min_finetune_score", 0.0))
                    if min_score > 0 and best_score is not None and best_score < min_score:
                        print(f"[web] Auto fine-tune skipped: best score {best_score:.1f} "
                              f"is below minimum {min_score:.1f}")
                    else:
                        if min_score > 0 and best_score is None:
                            print(f"[web] Auto fine-tune proceeding without a minimum-score "
                                  f"check: best score could not be read from {best_file}")
                        epochs      = _finetune_epochs(settings)
                        output_dir  = f"finetuned/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        gguf_levels = settings.get("gguf_quant_levels", [])
                        finetune_process["running"]    = True
                        finetune_process["output_dir"] = output_dir
                        asyncio.create_task(
                            run_finetune_task(
                                settings, str(best_file), epochs, output_dir, finetune_process,
                                gguf_export=settings.get("gguf_export", False),
                                gguf_quant_levels=gguf_levels,
                                hf_upload=bool(settings.get("hf_upload", True)),
                                max_steps=_finetune_max_steps(settings),
                            )
                        )
        
    finally:
        training_process["running"] = False
        training_process["session_id"] = None


def _cleanup_old_merges(max_merges: int) -> None:
    """Delete the oldest completed merges when count exceeds max_merges. 0 = unlimited."""
    import shutil
    if max_merges <= 0:
        return
    finetuned_path = Path("finetuned")
    if not finetuned_path.exists():
        return
    completed = []
    for run_dir in finetuned_path.iterdir():
        if not run_dir.is_dir():
            continue
        state_file = run_dir / "state.json"
        if state_file.exists():
            with open(state_file) as f:
                state = json.load(f)
            if state.get("status") == "complete" and (run_dir / "merged").exists():
                completed.append(run_dir)
    completed.sort(key=lambda p: p.name)           # oldest first (timestamp names)
    for run_dir in completed[:-max_merges]:
        shutil.rmtree(run_dir, ignore_errors=True)
        print(f"[web] Removed old merge: {run_dir.name}")


async def run_finetune_task(
    settings: dict, best_config_path: str, epochs: int, output_dir: str,
    finetune_process: dict, gguf_export: bool = False, gguf_quant_levels: list = None,
    hf_upload: bool = True, max_steps: int = 0,
):
    """Run full fine-tuning in the background."""
    import sys

    try:
        cmd = [
            sys.executable, "-m", "auto_sft.finetune",
            "--model",        settings["model"],
            "--train-data",   settings["train_data"],
            "--best-config",  best_config_path,
            "--epochs",       str(epochs),
            "--max-steps",    str(int(max_steps or 0)),
            "--output-dir",   output_dir,
            "--eval-samples", str(int(settings.get("eval_samples", 5))),
        ]
        # Fine-tune with the same engine the search used — the winning
        # hyperparameters only map directly if the training stack matches.
        if settings.get("engine") in ("peft", "unsloth"):
            cmd.extend(["--engine", settings["engine"]])
        if settings.get("gradient_checkpointing"):
            cmd.append("--gradient-checkpointing")
        if settings.get("hf_token"):
            cmd.extend(["--hf-token", settings["hf_token"]])
        if settings.get("hf_username"):
            cmd.extend(["--hf-username", settings["hf_username"]])
        if settings.get("hf_model_name"):
            cmd.extend(["--hf-model-name", settings["hf_model_name"]])
        if gguf_export:
            cmd.append("--gguf-export")
        if gguf_quant_levels:
            cmd.extend(["--gguf-quant-levels", ",".join(gguf_quant_levels)])
        if not hf_upload:
            cmd.append("--no-hf-upload")
        if _text(settings, "eval_data"):
            cmd.extend(["--eval-data", _text(settings, "eval_data")])
        if _text(settings, "train_subset"):
            cmd.extend(["--train-subset", _text(settings, "train_subset")])
        if _text(settings, "eval_subset"):
            cmd.extend(["--eval-subset", _text(settings, "eval_subset")])
        # The validation set belongs to this phase: it drives validation loss,
        # overfitting detection and early stopping.
        cmd.extend(["--validation-rows", str(_validation_rows(settings))])
        if not settings.get("finetune_early_stop", True):
            cmd.append("--no-early-stop")
        cmd.extend(["--early-stop-patience",
                    str(max(1, int(settings.get("finetune_early_stop_patience", 3) or 3)))])

        proc_env = _subprocess_env(settings)

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        log_path = Path(output_dir) / "finetune.log"

        with open(log_path, "w", encoding="utf-8", errors="replace") as log_f:
            process = await asyncio.create_subprocess_exec(
                *cmd, env=proc_env, stdout=log_f, stderr=log_f,
            )
            await process.wait()

        if process.returncode != 0:
            state_file = Path(output_dir) / "state.json"
            state = {}
            if state_file.exists():
                with open(state_file) as f:
                    state = json.load(f)
            state["status"] = "error"
            state_file.write_text(json.dumps(state, indent=2))
            print(f"[web] Fine-tune subprocess failed (exit {process.returncode}). See {log_path}")
        else:
            _cleanup_old_merges(int(settings.get("max_merges", 3)))

    finally:
        finetune_process["running"] = False


def run_server(runs_dir: str = "runs", config_dir: str = "config", host: str = "0.0.0.0", port: int = 8765):
    """Run the web server."""
    app = create_app(runs_dir, config_dir)
    
    print(f"[web] Starting server on http://{host}:{port}")
    print(f"[web] Monitoring runs in: {runs_dir}")
    print(f"[web] Config directory: {config_dir}")
    
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Auto-SFT Web Monitor")
    parser.add_argument("--runs-dir", default="runs", help="Runs directory")
    parser.add_argument("--config-dir", default="config", help="Config directory")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8765, help="Port")
    
    args = parser.parse_args()
    run_server(args.runs_dir, args.config_dir, args.host, args.port)
