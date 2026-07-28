"""How much of the training data a run's budget actually covers.

A step budget and a dataset size are independent numbers, so a run can easily
see a fraction of the data — or the same rows a dozen times over. Neither is
wrong (a quick search run *wants* to be short), but both should be visible
rather than inferred, which is what this module is for.

Shared by the search loop, the full fine-tune, and the web UI so all three
phrase it the same way.
"""

from typing import Optional


def examples_per_step(batch_size: int, grad_accum: int) -> int:
    """Training examples consumed by one optimizer step."""
    return max(1, int(batch_size or 1)) * max(1, int(grad_accum or 1))


def examples_seen(steps: int, batch_size: int, grad_accum: int) -> int:
    """Total examples drawn over `steps` optimizer steps."""
    return max(0, int(steps or 0)) * examples_per_step(batch_size, grad_accum)


def coverage(steps: int, batch_size: int, grad_accum: int, n_rows: int) -> Optional[float]:
    """Average number of times each training row is seen. None if unknowable."""
    if not n_rows or n_rows <= 0 or not steps or steps <= 0:
        return None
    return examples_seen(steps, batch_size, grad_accum) / n_rows


def _fmt(n: float) -> str:
    """Up to two decimals, with trailing zeros trimmed: 3, 2.7, 0.13."""
    return f"{n:.2f}".rstrip("0").rstrip(".")


def coverage_phrase(cov: Optional[float]) -> str:
    """The metric itself, in words. Deliberately not alarmist either way."""
    if cov is None:
        return "coverage unknown"
    if cov < 0.005:
        return "each entry will be seen less than 0.01 times"  # never round to "0"
    if cov < 1:
        return f"each entry will be seen {_fmt(cov)} times"
    if abs(cov - 1.0) < 0.005:
        return "entries are seen once each"
    return f"entries are seen {_fmt(cov)} times each"


def coverage_range_phrase(lo: Optional[float], hi: Optional[float]) -> str:
    """Coverage as a range, for budgets whose batch size isn't decided yet.

    Batch size and gradient accumulation are sampled per run, so a fixed step
    budget covers anywhere between the smallest and largest combination.
    """
    if lo is None or hi is None:
        return "coverage unknown"
    if abs(hi - lo) < 0.005:
        return coverage_phrase(lo)
    # Don't let a small-but-real fraction print as a flat "0".
    lo_txt = "<0.01" if lo < 0.005 else _fmt(lo)
    return f"each entry seen {lo_txt}–{_fmt(hi)} times"


def coverage_note(
    steps: int,
    batch_size: int,
    grad_accum: int,
    n_rows: int,
    *,
    prefix: str = "",
    warn_below_one: bool = False,
) -> str:
    """One-line summary of a budget against a dataset size, for logs.

    `warn_below_one` adds a note when the budget doesn't complete a full pass.
    Off by default because whether that's worth saying is entirely contextual: a
    hyperparameter search run is *meant* to be a short probe over a slice of the
    data, so flagging it there is noise. It matters for the final fine-tune,
    where a full pass is usually the intent.
    """
    cov = coverage(steps, batch_size, grad_accum, n_rows)
    if cov is None:
        return f"{prefix}budget covers an unknown share of {n_rows or 'unknown'} entries"

    seen = examples_seen(steps, batch_size, grad_accum)
    line = (f"{prefix}{steps} steps x {batch_size} batch x {grad_accum} grad-accum "
            f"= {seen:,} examples over {n_rows:,} training entries "
            f"-> {coverage_phrase(cov)}")
    if warn_below_one and cov < 1:
        line += (" — under one full pass; examples are drawn at random across "
                 "the whole dataset")
    return line


def epoch_coverage_note(epochs: int, n_rows: int, *, prefix: str = "") -> str:
    """Same idea for an epoch budget, where coverage is the epoch count."""
    return (f"{prefix}{epochs} epoch(s) over {n_rows:,} training entries "
            f"-> {coverage_phrase(float(epochs))}")
