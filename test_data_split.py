#!/usr/bin/env python3
"""
Tests for the train/eval split, subset selection, and budget coverage.

Regression cover for the leakage bug found on 2026-07-26: evaluation prompts
were the tail of the *training* file and were also trained on, so every run was
scored partly on memorisation — and the configs that overfit hardest scored best,
which is the opposite of what a hyperparameter search should reward.

Run:  .venv/Scripts/python.exe test_data_split.py
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from auto_sft.budget import (
    coverage,
    coverage_phrase,
    coverage_range_phrase,
    examples_seen,
)
from auto_sft.data.loader import (
    MAX_HOLDOUT_FRACTION,
    describe_source,
    pick_spread,
    pick_spread_indices,
    resolve_holdout_size,
    split_holdout,
)


def rows(n):
    return [{"instruction": f"q{i}", "input": "", "output": f"a{i}"} for i in range(n)]


def names(entries):
    return [e["instruction"] for e in entries]


class TestSplitHoldout(unittest.TestCase):
    def test_holdout_is_removed_from_training(self):
        """The whole point: nothing scored may also be trained on."""
        train, holdout = split_holdout(rows(100), 10)
        self.assertEqual(len(train), 90)
        self.assertEqual(len(holdout), 10)
        self.assertEqual(set(names(train)) & set(names(holdout)), set())
        # Nothing lost either.
        self.assertEqual(len(set(names(train)) | set(names(holdout))), 100)

    def test_holdout_is_spread_not_tailed(self):
        """A dataset ordered by topic must not yield a holdout of one topic."""
        _, holdout = split_holdout(rows(100), 4)
        idx = [int(n[1:]) for n in names(holdout)]
        self.assertEqual(idx, sorted(idx))
        # Spread across the range rather than clustered at the end.
        self.assertLess(idx[0], 25)
        self.assertGreater(idx[-1], 75)

    def test_order_is_preserved(self):
        train, holdout = split_holdout(rows(50), 5)
        self.assertEqual(names(train), sorted(names(train), key=lambda s: int(s[1:])))
        self.assertEqual(names(holdout), sorted(names(holdout), key=lambda s: int(s[1:])))

    def test_never_starves_training(self):
        """A holdout bigger than the data can't leave nothing to train on."""
        for total in (2, 3, 5, 10):
            train, holdout = split_holdout(rows(total), 999)
            self.assertGreaterEqual(len(train), 1, f"total={total}")
            self.assertGreaterEqual(len(holdout), 1, f"total={total}")
            self.assertEqual(len(train) + len(holdout), total)
            self.assertLessEqual(len(holdout), max(1, int(total * MAX_HOLDOUT_FRACTION)))

    def test_single_row_dataset_does_not_crash(self):
        train, holdout = split_holdout(rows(1), 5)
        self.assertEqual(len(train), 1)
        self.assertEqual(len(holdout), 1)  # unavoidable overlap; the loop warns

    def test_empty_and_zero(self):
        self.assertEqual(split_holdout([], 5), ([], []))
        self.assertEqual(split_holdout(rows(3), 0), (rows(3), []))


class TestPickSpread(unittest.TestCase):
    def test_centred_in_strides(self):
        self.assertEqual(pick_spread_indices(100, 3), [16, 50, 83])

    def test_n_at_or_above_total_returns_everything(self):
        self.assertEqual(pick_spread_indices(4, 4), [0, 1, 2, 3])
        self.assertEqual(pick_spread_indices(4, 9), [0, 1, 2, 3])

    def test_degenerate(self):
        self.assertEqual(pick_spread_indices(0, 5), [])
        self.assertEqual(pick_spread_indices(5, 0), [])
        self.assertEqual(pick_spread(rows(10), 2), [rows(10)[2], rows(10)[7]])


class TestResolveHoldoutSize(unittest.TestCase):
    def test_zero_percent_holds_out_exactly_the_judged_samples(self):
        n, note = resolve_holdout_size(4652, 5, 0)
        self.assertEqual(n, 5)
        self.assertEqual(note, "")

    def test_percent_is_respected(self):
        n, note = resolve_holdout_size(4652, 5, 15)
        self.assertEqual(n, 698)          # 15% of 4652
        self.assertEqual(note, "")

    def test_percent_too_small_for_the_judge_is_topped_up(self):
        """A ratio yielding fewer rows than the judge scores would force reuse."""
        n, note = resolve_holdout_size(200, 5, 1)   # 1% = 2 rows
        self.assertEqual(n, 5)
        self.assertIn("holding out 5 instead", note)

    def test_capped_at_half_the_dataset(self):
        n, note = resolve_holdout_size(100, 5, 90)
        self.assertEqual(n, 50)
        self.assertIn("capped", note)

    def test_empty_dataset(self):
        self.assertEqual(resolve_holdout_size(0, 5, 10), (0, ""))


class TestLoopSplitIsLeakFree(unittest.TestCase):
    """End-to-end through AutoSFTLoop, which is where the bug actually lived."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data = self.tmp / "train.jsonl"
        self.data.write_text(
            "\n".join(json.dumps(r) for r in rows(200)), encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _loop(self, **kw):
        from auto_sft.loop import AutoSFTLoop, LoopConfig
        cfg = LoopConfig(
            train_data=str(self.data),
            output_dir=str(self.tmp / "runs"),
            # A custom criterion skips the judge call in __init__ — these tests
            # must not need network access.
            custom_criterion="Rate {input} then {response}",
            **kw,
        )
        return AutoSFTLoop(cfg)

    def test_judged_prompts_are_not_in_the_training_rows(self):
        loop = self._loop(eval_samples=5, eval_split_percent=10)
        loop._prepare_data()
        training = set(names(loop._train_rows))
        judged = {p for p, _ in loop._eval_prompts}
        self.assertEqual(training & judged, set(), "eval prompt leaked into training")
        self.assertEqual(len(loop._eval_prompts), 5)
        self.assertEqual(len(loop._train_rows), 180)   # 10% of 200 held out

    def test_split_is_stable_across_calls(self):
        """Every run in a session must train on the same rows."""
        loop = self._loop(eval_samples=4)
        loop._prepare_data()
        first_train, first_eval = list(loop._train_rows), list(loop._eval_prompts)
        loop._prepare_data()   # a later run asking again
        self.assertEqual(names(loop._train_rows), names(first_train))
        self.assertEqual(loop._eval_prompts, first_eval)

    def test_separate_eval_file_leaves_training_data_whole(self):
        eval_file = self.tmp / "eval.jsonl"
        eval_file.write_text(
            "\n".join(json.dumps({"instruction": f"e{i}", "input": "", "output": "x"})
                      for i in range(9)), encoding="utf-8")
        loop = self._loop(eval_data=str(eval_file), eval_samples=3)
        loop._prepare_data()
        self.assertEqual(len(loop._train_rows), 200)   # nothing held back
        self.assertTrue(all(p.startswith("e") for p, _ in loop._eval_prompts))

    def test_tokenized_dataset_matches_the_split(self):
        loop = self._loop(eval_samples=5, eval_split_percent=25)
        loop._prepare_data()

        class FakeTok:
            chat_template = None
            def __call__(self, text, **kw):
                n = len(text) if isinstance(text, str) else [len(t) for t in text]
                return {"input_ids": n, "attention_mask": n}

        ds = loop._load_dataset(FakeTok(), 128)
        self.assertEqual(len(ds), len(loop._train_rows))
        self.assertEqual(len(ds), 150)   # 25% of 200 held out


class TestCoverage(unittest.TestCase):
    def test_examples_and_coverage(self):
        self.assertEqual(examples_seen(75, 1, 8), 600)
        self.assertAlmostEqual(coverage(75, 1, 8, 4647), 600 / 4647)
        self.assertIsNone(coverage(75, 1, 8, 0))
        self.assertIsNone(coverage(0, 1, 8, 100))

    def test_phrasing_matches_the_two_requested_forms(self):
        self.assertEqual(coverage_phrase(0.6449), "each entry will be seen 0.64 times")
        self.assertEqual(coverage_phrase(2.7), "entries are seen 2.7 times each")
        self.assertEqual(coverage_phrase(1.0), "entries are seen once each")
        self.assertEqual(coverage_phrase(3.0), "entries are seen 3 times each")
        # A tiny fraction must not round to a flat "0 times".
        self.assertEqual(coverage_phrase(0.001),
                         "each entry will be seen less than 0.01 times")
        self.assertEqual(coverage_phrase(None), "coverage unknown")

    def test_range_phrasing(self):
        self.assertEqual(coverage_range_phrase(0.02, 0.52), "each entry seen 0.02–0.52 times")
        self.assertEqual(coverage_range_phrase(2.0, 2.0), "entries are seen 2 times each")
        self.assertEqual(coverage_range_phrase(None, 1.0), "coverage unknown")
        # A tiny lower bound must not collapse to "0".
        self.assertEqual(coverage_range_phrase(0.0003, 0.01),
                         "each entry seen <0.01–0.01 times")


class TestDescribeSource(unittest.TestCase):
    """Local-file metadata only — no network in the test suite."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_counts_rows_without_parsing_every_row(self):
        p = self.tmp / "d.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows(42)), encoding="utf-8")
        info = describe_source(str(p))
        self.assertEqual(info["kind"], "local")
        self.assertEqual(info["rows"], 42)
        self.assertIsNone(info["error"])
        self.assertEqual(info["subsets"], [])

    def test_counts_csv_without_the_header(self):
        p = self.tmp / "d.csv"
        p.write_text("prompt,response\na,b\nc,d\n", encoding="utf-8")
        self.assertEqual(describe_source(str(p))["rows"], 2)

    def test_missing_file_reports_instead_of_guessing_a_dataset_name(self):
        info = describe_source(str(self.tmp / "gone.jsonl"))
        self.assertEqual(info["kind"], "local")
        self.assertIn("not found", info["error"])

    def test_blank_source(self):
        self.assertIsNone(describe_source("")["kind"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
