"""Data loading for Auto-SFT.

Reads a dataset from a local file or the Hugging Face Hub and normalises every
entry to one internal shape: {"instruction", "input", "output"}.

Local file formats: .jsonl / .ndjson, .json, .csv, .tsv, .parquet — plus a
transparent ".gz" layer on the text-based ones (e.g. train.jsonl.gz).
Entry formats: see `normalize_entry`.
"""

import csv
import gzip
import json
from pathlib import Path
from typing import Optional, Union
from datasets import Dataset, load_dataset


# Local file extensions this loader understands. A path with any other suffix
# (or no suffix) is treated as a Hugging Face dataset name.
SUPPORTED_SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".parquet")

# Text formats that can also be read through gzip.
_GZIPPABLE_SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv", ".tsv")

# Extensions accepted by the web UI's upload/file browser, ".gz" variants included.
UPLOAD_EXTENSIONS = SUPPORTED_SUFFIXES + tuple(s + ".gz" for s in _GZIPPABLE_SUFFIXES)


def data_suffix(path: Union[str, Path]) -> str:
    """The effective data extension of `path`, ignoring a trailing '.gz'.

    Returns "" when the path carries no recognised data extension — which is
    how a Hugging Face dataset name ("tatsu-lab/alpaca") is told apart from a
    local file.
    """
    p = Path(path)
    suffixes = [s.lower() for s in p.suffixes]
    if len(suffixes) >= 2 and suffixes[-1] == ".gz" and suffixes[-2] in _GZIPPABLE_SUFFIXES:
        suffixes = suffixes[:-1]
    suffix = suffixes[-1] if suffixes else ""
    return suffix if suffix in SUPPORTED_SUFFIXES else ""


def is_supported_data_file(path: Union[str, Path]) -> bool:
    """True when a filename looks like a local dataset file this loader can read."""
    return data_suffix(path) != ""


def _is_gzipped(path: Path) -> bool:
    return path.suffix.lower() == ".gz"


def _open_text(path: Path):
    """Open a text data file, transparently decompressing '.gz'.

    Explicit UTF-8 (with BOM tolerance): on Windows the default is cp1252,
    which crashes on UTF-8 data.
    """
    if _is_gzipped(path):
        return gzip.open(path, "rt", encoding="utf-8-sig")
    return open(path, encoding="utf-8-sig")


def load_training_data(
    source: str,
    max_length: int = 512,
    split: str = "train",
    cache_dir: Optional[str] = None,
    subset: Optional[str] = None,
) -> Dataset:
    """Load training data from local file or Hugging Face dataset.

    Args:
        source: Path to a local file (see SUPPORTED_SUFFIXES) or HF dataset name
        max_length: Reserved for future length filtering (currently unused)
        split: Dataset split (for HF datasets)
        cache_dir: Cache directory for HF datasets
        subset: HF dataset subset/config name (e.g. "main" for openai/gsm8k).
            Ignored for local files. Takes precedence over a "repo:config"
            suffix in `source`.

    Returns:
        Dataset in normalized format
    """
    source_path = Path(source)

    # Check if local file
    if source_path.exists() and source_path.is_file():
        return load_local_file(source_path, max_length)

    # Try as Hugging Face dataset
    return load_hf_dataset(source, split, max_length, cache_dir, subset)


def load_local_file(path: Path, max_length: int = 512) -> Dataset:
    """Load data from local file, dispatching on its extension."""
    suffix = data_suffix(path)

    if suffix in (".jsonl", ".ndjson"):
        return load_jsonl(path, max_length)
    if suffix == ".json":
        return load_json(path, max_length)
    if suffix in (".csv", ".tsv"):
        return load_delimited(path, "\t" if suffix == ".tsv" else ",", max_length)
    if suffix == ".parquet":
        return load_parquet(path, max_length)

    raise ValueError(
        f"Unsupported file format: {''.join(path.suffixes) or path.name}. "
        f"Supported: {', '.join(SUPPORTED_SUFFIXES)} "
        f"(and .gz variants of {', '.join(_GZIPPABLE_SUFFIXES)})"
    )


class _EntryCollector:
    """Accumulates normalised entries, tolerating rows that can't be read.

    A single malformed row in a large dataset should not abort the whole load,
    but silently dropping most of a file would hide a format mismatch — so
    skips are counted, sampled in the log, and shouted about when they stop
    being incidental.
    """

    def __init__(self, source: str, max_warnings: int = 5):
        self.source = source
        self.max_warnings = max_warnings
        self.rows: list = []
        self.skipped = 0
        self.first_error: Optional[str] = None

    def add(self, entry, where: str = "") -> None:
        try:
            self.rows.append(normalize_entry(entry))
        except ValueError as e:
            self.skipped += 1
            if self.first_error is None:
                self.first_error = str(e)
            if self.skipped <= self.max_warnings:
                loc = f" {where}" if where else ""
                print(f"[data] Warning: skipping unreadable entry{loc}: {e}")
            elif self.skipped == self.max_warnings + 1:
                print("[data] Warning: further skip messages suppressed")

    def finish(self) -> Dataset:
        total = len(self.rows) + self.skipped
        if self.rows:
            if self.skipped:
                pct = self.skipped / total * 100
                level = "WARNING" if pct > 10 else "Note"
                print(f"[data] {level}: skipped {self.skipped}/{total} entries "
                      f"({pct:.0f}%) from {self.source} — check the dataset format")
            print(f"[data] Loaded {len(self.rows)} samples from {self.source}")
            return Dataset.from_list(self.rows)

        if self.skipped:
            raise ValueError(
                f"No usable entries in {self.source}: all {self.skipped} were skipped. "
                f"First problem: {self.first_error}"
            )
        print(f"[data] Loaded 0 samples from {self.source}")
        return Dataset.from_list([])


def load_jsonl(path: Path, max_length: int = 512) -> Dataset:
    """Load data from a JSON Lines file (one JSON object per line)."""
    collector = _EntryCollector(str(path))
    with _open_text(path) as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                collector.skipped += 1
                print(f"[data] Warning: Skipping invalid JSON on line {line_num}: {e}")
                if collector.first_error is None:
                    collector.first_error = f"line {line_num}: {e}"
                continue
            collector.add(entry, where=f"on line {line_num}")
    return collector.finish()


def load_json(path: Path, max_length: int = 512) -> Dataset:
    """Load data from a JSON file.

    Accepts an array of entries, a single entry object, or a wrapper object
    whose payload is an array (e.g. {"data": [...]}).
    """
    with _open_text(path) as f:
        raw_data = json.load(f)

    rows = _rows_from_json_document(raw_data)
    if rows is None:
        raise ValueError(
            f"JSON file must contain an array of entries, a single entry object, "
            f"or an object with an array under one of "
            f"{', '.join(_JSON_PAYLOAD_KEYS)} — got {type(raw_data).__name__}"
        )

    collector = _EntryCollector(str(path))
    for i, entry in enumerate(rows):
        collector.add(entry, where=f"at index {i}")
    return collector.finish()


# Wrapper keys checked when a .json file holds an object instead of an array.
_JSON_PAYLOAD_KEYS = ("data", "train", "examples", "rows", "samples", "instances", "items")


def _rows_from_json_document(raw) -> Optional[list]:
    """Extract the list of entries from a parsed JSON document, or None."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in _JSON_PAYLOAD_KEYS:
            value = raw.get(key)
            if isinstance(value, list):
                return value
        # A lone entry saved without its enclosing array.
        if any(k in raw for k in ("instruction", "prompt", "messages", "conversations",
                                  "question", "input", "text")):
            return [raw]
    return None


def load_delimited(path: Path, delimiter: str, max_length: int = 512) -> Dataset:
    """Load data from a CSV/TSV file with a header row.

    Cell values that hold JSON (a `messages` column exported from a chat
    dataset, for instance) are parsed so the usual format detection applies.
    """
    collector = _EntryCollector(str(path))
    with _open_text(path) as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header row — CSV/TSV input needs column names")
        for row_num, row in enumerate(reader, 2):  # row 1 is the header
            if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
                continue  # blank line
            collector.add(
                {k: _maybe_json(v) for k, v in row.items() if k is not None},
                where=f"on row {row_num}",
            )
    return collector.finish()


def _maybe_json(value):
    """Parse a cell that contains a JSON array/object; otherwise return as-is."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if len(stripped) > 1 and stripped[0] in "[{":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def load_parquet(path: Path, max_length: int = 512) -> Dataset:
    """Load data from a Parquet file (the native format of most HF datasets)."""
    try:
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover — pyarrow ships with `datasets`
        raise ValueError(
            f"Reading .parquet files requires pyarrow: {e}. Install it with "
            f"`pip install pyarrow`, or convert the file to .jsonl."
        ) from e

    table = pq.read_table(str(path))
    collector = _EntryCollector(str(path))
    for i, entry in enumerate(table.to_pylist()):
        collector.add(entry, where=f"at row {i}")
    return collector.finish()


def load_hf_dataset(
    name: str,
    split: str = "train",
    max_length: int = 512,
    cache_dir: Optional[str] = None,
    subset: Optional[str] = None,
) -> Dataset:
    """Load data from Hugging Face dataset.

    The subset (what `datasets` calls a config) can be given three ways, in
    priority order: the `subset` argument, a "repo:subset" suffix on `name`,
    or — when the dataset refuses to load without one — the first available.
    """
    # An explicit subset wins; otherwise accept the "repo:config" shorthand.
    config_name = (subset or "").strip() or None
    if config_name is None and ":" in name:
        name, config_name = name.rsplit(":", 1)
    elif ":" in name:
        # Both given: the explicit argument is what the user just chose.
        name = name.rsplit(":", 1)[0]

    print(f"[data] Loading Hugging Face dataset: {name}"
          + (f" (subset: {config_name})" if config_name else "")
          + f" (split: {split})")

    try:
        # Load dataset (no auth for public datasets)
        load_kwargs = dict(split=split, trust_remote_code=False, cache_dir=cache_dir)
        if config_name:
            load_kwargs["name"] = config_name
        try:
            dataset = load_dataset(name, **load_kwargs)
        except ValueError as ve:
            err_str = str(ve)
            if "Config name is missing" in err_str or "pick one among" in err_str:
                # Dataset requires a config — auto-pick the first available one
                configs = list_hf_subsets(name)
                if configs:
                    print(f"[data] Dataset requires a subset; auto-selecting '{configs[0]}' "
                          f"(available: {', '.join(configs[:8])}"
                          f"{'…' if len(configs) > 8 else ''})")
                    load_kwargs["name"] = configs[0]
                    dataset = load_dataset(name, **load_kwargs)
                else:
                    raise
            elif "BuilderConfig" in err_str and "not found" in err_str:
                # The requested subset doesn't belong to this dataset — usually a
                # subset left over from a dataset that was configured earlier. If
                # this one has nothing to choose between, the subset is simply
                # meaningless here: say so and load the default rather than dying.
                configs = list_hf_subsets(name)
                if configs:
                    raise ValueError(
                        f"Subset '{config_name}' does not exist in '{name}'. "
                        f"Available: {', '.join(configs)}") from ve
                print(f"[data] WARNING: ignoring subset '{config_name}' — '{name}' has no "
                      f"subsets to choose from. Loading its default.")
                load_kwargs.pop("name", None)
                dataset = load_dataset(name, **load_kwargs)
            else:
                raise

        # Normalize entries
        collector = _EntryCollector(f"HF dataset {name}")
        for i, entry in enumerate(dataset):
            collector.add(entry, where=f"at row {i}")
        return collector.finish()

    except Exception as e:
        raise ValueError(f"Failed to load Hugging Face dataset '{name}': {e}")


# ── Dataset discovery (subsets, sizes) ─────────────────────────────────────────

def list_hf_subsets(name: str) -> list:
    """Subset (config) names a Hugging Face dataset offers.

    Returns [] when the dataset has no meaningful subsets, or when the Hub
    can't be reached — callers treat "no subsets" and "couldn't ask" the same
    way, since neither should block a load that might work anyway.
    """
    from datasets import get_dataset_config_names

    repo = name.rsplit(":", 1)[0].strip()
    if not repo:
        return []
    try:
        configs = list(get_dataset_config_names(repo))
    except Exception as e:
        print(f"[data] Could not list subsets for '{repo}': {e}")
        return []
    # A dataset with a single config called "default" has nothing to choose.
    if len(configs) <= 1 and (not configs or configs[0] == "default"):
        return []
    return configs


def describe_source(source: str, subset: Optional[str] = None, split: str = "train") -> dict:
    """Cheap metadata about a dataset without loading (or downloading) it.

    Used by the web UI to fill the subset dropdown and to show entry counts, so
    it deliberately avoids reading rows: line counts for text files, Parquet
    footer metadata, and the Hub's own split sizes for HF datasets.

    Returns {kind, rows, subsets, subset_required, splits, error}. `rows` is
    None when the count isn't knowable cheaply — a missing count is not an error.
    """
    info = {"kind": None, "rows": None, "subsets": [], "subset_required": False,
            "splits": {}, "error": None}
    source = (source or "").strip()
    if not source:
        return info

    path = Path(source)
    if path.exists() and path.is_file():
        info["kind"] = "local"
        try:
            info["rows"] = _count_local_rows(path)
        except Exception as e:
            info["error"] = f"Could not read {path.name}: {e}"
        return info

    if is_supported_data_file(source):
        # Looks like a file path, but isn't there — say so rather than trying
        # to resolve it as a dataset name on the Hub.
        info["kind"] = "local"
        info["error"] = f"File not found: {source}"
        return info

    info["kind"] = "hf"
    repo = source.rsplit(":", 1)[0].strip()
    inline_subset = source.rsplit(":", 1)[1].strip() if ":" in source else ""
    chosen = (subset or "").strip() or inline_subset or None

    info["subsets"] = list_hf_subsets(repo)

    from datasets import load_dataset_builder
    try:
        builder = load_dataset_builder(repo, name=chosen) if chosen \
                  else load_dataset_builder(repo)
    except Exception as e:
        msg = str(e)
        if "Config name is missing" in msg or "pick one among" in msg:
            info["subset_required"] = True
            info["error"] = "This dataset requires a subset — pick one."
        else:
            info["error"] = f"Could not read dataset info: {msg[:200]}"
        return info

    splits = getattr(builder.info, "splits", None) or {}
    for split_name, split_info in splits.items():
        n = getattr(split_info, "num_examples", None)
        info["splits"][str(split_name)] = n
    info["rows"] = info["splits"].get(split)
    if info["rows"] is None and len(info["splits"]) == 1:
        # Single split under a different name (some datasets ship only "test")
        info["rows"] = next(iter(info["splits"].values()))
    return info


def _count_local_rows(path: Path) -> Optional[int]:
    """Row count for a local dataset file, without parsing every row."""
    suffix = data_suffix(path)
    if suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(str(path)).metadata.num_rows
    if suffix == ".json":
        # No way around parsing a JSON document to count its entries.
        with _open_text(path) as f:
            rows = _rows_from_json_document(json.load(f))
        return len(rows) if rows is not None else None
    with _open_text(path) as f:
        if suffix in (".csv", ".tsv"):
            return max(0, sum(1 for line in f if line.strip()) - 1)  # minus header
        return sum(1 for line in f if line.strip())


# ── Train / eval split ─────────────────────────────────────────────────────────

def pick_spread_indices(total: int, n: int) -> list:
    """`n` indices spread evenly across `range(total)`, in ascending order.

    Picks are centred inside their stride, so a selection of 3 from 100 lands
    around 16/50/83 rather than 0/33/66 — no front- or back-loading.
    """
    if total <= 0 or n <= 0:
        return []
    if n >= total:
        return list(range(total))
    step = total / n
    return sorted({min(total - 1, int(step * (i + 0.5))) for i in range(n)})


def pick_spread(rows: list, n: int) -> list:
    """`n` rows spread evenly across `rows`, original order preserved."""
    return [rows[i] for i in pick_spread_indices(len(rows), n)]


# Never hand more than this share of the data to the holdout, whatever the
# configured ratio asks for — a search needs something left to train on.
MAX_HOLDOUT_FRACTION = 0.5


def split_holdout(rows: list, n: int) -> tuple[list, list]:
    """Split `rows` into (train, holdout) with `n` evenly-spread holdout rows.

    The holdout is what gets scored, so it must never also be trained on —
    scoring a model on rows it just memorised measures the wrong thing.

    Rows are picked at an even stride across the whole dataset rather than off
    the tail: a dataset ordered by topic, length, or source would otherwise
    yield a holdout that represents only its last slice.

    Both lists preserve the original order. `n` is capped at half the dataset,
    so a small dataset degrades gracefully instead of leaving nothing to train
    on.
    """
    total = len(rows)
    if total == 0 or n <= 0:
        return list(rows), []
    if total == 1:
        # Nothing to split. Caller decides whether that's fatal; returning the
        # single row on both sides is the least surprising thing we can do.
        return list(rows), list(rows)

    n_eff = max(1, min(n, int(total * MAX_HOLDOUT_FRACTION)))
    picked = pick_spread_indices(total, n_eff)
    holdout_idx = set(picked)
    train = [r for i, r in enumerate(rows) if i not in holdout_idx]
    holdout = [rows[i] for i in picked]
    return train, holdout


def resolve_holdout_size(
    total: int, eval_samples: int, split_percent: float = 0.0,
) -> tuple[int, str]:
    """How many rows to hold out, from the user's configured split ratio.

    `split_percent` is the share of the dataset to reserve for evaluation.
    0 means "just enough": hold out exactly the `eval_samples` rows the judge
    will score, which costs the least training data while still keeping the
    two sets disjoint.

    The holdout can never be smaller than `eval_samples` — the judge has to
    have that many unseen rows to score, and topping the holdout up is the only
    alternative to quietly scoring training rows again. It is also capped at
    half the dataset. Returns (n, note) where `note` explains any adjustment
    (empty when the request was honoured as asked).
    """
    eval_samples = max(1, int(eval_samples or 1))
    if total <= 0:
        return 0, ""

    ratio_n = int(round(total * (max(0.0, float(split_percent or 0.0)) / 100.0)))
    requested = ratio_n if split_percent and ratio_n > 0 else eval_samples

    n = requested
    notes = []
    if split_percent and requested < eval_samples:
        n = eval_samples
        notes.append(
            f"{split_percent:g}% of {total:,} entries is only {requested}, fewer than the "
            f"{eval_samples} samples per run the judge scores — holding out {n} instead"
        )
    cap = max(1, int(total * MAX_HOLDOUT_FRACTION))
    if n > cap:
        notes.append(
            f"holdout capped at {cap:,} ({MAX_HOLDOUT_FRACTION:.0%} of the dataset) "
            f"instead of {n:,}"
        )
        n = cap
    return n, "; ".join(notes)


def to_prompt_pairs(rows: list) -> list:
    """Turn normalized rows into the (input, expected_output) pairs eval uses."""
    pairs = []
    for entry in rows:
        instruction = entry.get("instruction", "")
        inp = entry.get("input", "")
        full_input = f"{instruction}\n{inp}".strip() if inp else instruction
        pairs.append((full_input, entry.get("output", "")))
    return pairs


# ── Entry normalisation ────────────────────────────────────────────────────────

# Chat-transcript containers, checked before flat field pairs.
_TRANSCRIPT_KEYS = ("conversations", "conversation", "messages", "chat", "dialog",
                    "dialogue", "turns")

_USER_ROLES      = {"human", "user", "prompter", "client", "customer"}
_ASSISTANT_ROLES = {"gpt", "assistant", "bot", "chatbot", "model", "ai", "answer"}
_SYSTEM_ROLES    = {"system", "system_prompt"}

# Flat field candidates, in priority order. The first non-empty match wins, so
# more specific names come before generic ones.
_INSTRUCTION_KEYS = ("instruction", "prompt", "question", "query", "inputs",
                     "input", "source", "article", "document", "text")
_OUTPUT_KEYS      = ("output", "response", "completion", "answer", "chosen",
                     "targets", "target", "summary", "highlights")
# Extra context that belongs alongside the instruction (Alpaca's `input` field).
_CONTEXT_KEYS     = ("input", "context", "additional_context", "passage")


def _as_text(value) -> str:
    """Coerce a scalar cell to text; anything structured becomes ''."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _turn_content(turn: dict) -> str:
    """Text of one chat turn, flattening OpenAI-style multipart content."""
    for key in ("value", "content", "text", "message"):
        if key in turn:
            content = turn[key]
            if isinstance(content, list):
                # Multipart content. OpenAI uses {"type": "text", "text": ...};
                # others use "content" or "value" for the same thing.
                parts = [_as_text(p.get("text") or p.get("content") or p.get("value"))
                         for p in content if isinstance(p, dict)]
                joined = " ".join(p for p in parts if p).strip()
                if joined:
                    return joined
                continue
            text = _as_text(content)
            if text:
                return text
    return ""


def _normalize_transcript(turns: list) -> Optional[dict]:
    """Collapse a chat transcript into one instruction/output pair.

    Anchors on the LAST assistant turn as the target output and pairs it with
    the user turn immediately before it, so a multi-turn transcript yields a
    matched exchange instead of the final user message glued to an earlier
    reply. System turns are skipped — the internal format has no system slot.
    """
    parsed = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or turn.get("role") or "").strip().lower()
        parsed.append((role, _turn_content(turn)))

    last_assistant = None
    for i in range(len(parsed) - 1, -1, -1):
        role, content = parsed[i]
        if role in _ASSISTANT_ROLES and content.strip():
            last_assistant = i
            break
    if last_assistant is None:
        return None

    instruction = ""
    for i in range(last_assistant - 1, -1, -1):
        role, content = parsed[i]
        if role in _USER_ROLES and content.strip():
            instruction = content
            break
    if not instruction:
        return None

    return {"instruction": instruction, "input": "", "output": parsed[last_assistant][1]}


def _pick_field(entry: dict, keys, exclude=()) -> tuple[Optional[str], str]:
    """First key in `keys` holding non-empty text. Returns (key, text)."""
    for key in keys:
        if key in exclude or key not in entry:
            continue
        text = _as_text(entry[key])
        if text.strip():
            return key, text
    return None, ""


def normalize_entry(entry: dict) -> dict:
    """Normalize entry to internal format.

    Internal format:
        {"instruction": str, "input": str (optional), "output": str}

    Supported formats:
        - Alpaca:           {"instruction", "input" (optional), "output"}
        - ShareGPT:         {"conversations": [{"from", "value"}, ...]}
        - OpenAI messages:  {"messages": [{"role", "content"}, ...]}
        - Simple:           {"prompt", "response"}
        - Q&A:              {"question", "answer"}
        - Completion:       {"prompt", "completion"}
        - Preference/DPO:   {"prompt", "chosen", "rejected"} — `chosen` is used
        - FLAN / seq2seq:   {"inputs", "targets"} or {"source", "target"}
        - Summarisation:    {"document"|"article", "summary"|"highlights"}
        - Input/output:     {"input", "output"}

    Field names are matched case-sensitively against the lists above, so most
    near-miss variants (`query`/`response`, `text`/`answer`, …) also work.
    """
    if not isinstance(entry, dict):
        raise ValueError(f"expected an object per entry, got {type(entry).__name__}")

    # 1. Chat transcripts — a list of turns takes precedence over flat fields,
    #    since datasets that carry both usually duplicate the conversation.
    for key in _TRANSCRIPT_KEYS:
        turns = entry.get(key)
        if isinstance(turns, list) and turns:
            transcript = _normalize_transcript(turns)
            if transcript:
                return transcript

    # 2. Flat field pairs.
    instr_key, instruction = _pick_field(entry, _INSTRUCTION_KEYS)
    out_key, output = _pick_field(entry, _OUTPUT_KEYS, exclude={instr_key})
    if instruction and output:
        _, context = _pick_field(entry, _CONTEXT_KEYS, exclude={instr_key, out_key})
        return {"instruction": instruction, "input": context, "output": output}

    missing = "output" if instruction else ("instruction" if output else "instruction/output")
    raise ValueError(
        f"could not normalize entry: missing {missing} fields. Keys: {list(entry.keys())}"
    )
