#!/usr/bin/env python3
"""
Tests for the scoring-criterion mismatch guard.

Regression cover for the 2026-07-25 failure: a rubric generated 11 days
earlier for a different category *and* a different dataset sat in browser
localStorage, was submitted as a custom criterion, and silently overrode
the configured eval_criteria for an entire 23-run search.

Run:  .venv/Scripts/python.exe test_criterion_guard.py
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from auto_sft.eval import (
    CRITERIA_DISPLAY_NAMES,
    criterion_category,
    criterion_header,
    criterion_matches,
)
from auto_sft.web import _criterion_conflicts


# The actual rubric that ran against the wrong dataset on 2026-07-25.
STALE_RUBRIC = """Rate this response on a scale of 1-10 for Helpfulness.

Criteria:
- Response employs a clear structured format matching the instructional style
  of the example survival/preparedness answers.
- Content delivers domain-specific thoroughness: practical guidance on kits,
  tools, sanitization, or planning.

User input: {input}

Model response: {response}

Reply with ONLY a number from 1-10, nothing else."""

COHERENCE_RUBRIC = """Rate this response on a scale of 1-10 for Coherence & Clarity.

Criteria:
- Logical flow: follows a clear structure

User input: {input}

Model response: {response}

Reply with ONLY a number from 1-10, nothing else."""


class TestCriterionCategory(unittest.TestCase):
    """The rubric header is the signal that survives caching, editing, and
    round-tripping through the browser."""

    def test_every_category_round_trips(self):
        for key in CRITERIA_DISPLAY_NAMES:
            header = criterion_header(key)
            self.assertEqual(criterion_category(header), key, f"failed for {key}")

    def test_detects_helpfulness_in_stale_rubric(self):
        self.assertEqual(criterion_category(STALE_RUBRIC), "helpful")

    def test_detects_coherence_with_ampersand(self):
        self.assertEqual(criterion_category(COHERENCE_RUBRIC), "coherence")

    def test_ampersand_and_the_word_and_are_equivalent(self):
        spelled = COHERENCE_RUBRIC.replace("Coherence & Clarity", "Coherence and Clarity")
        self.assertEqual(criterion_category(spelled), "coherence")

    def test_case_insensitive(self):
        lowered = "rate this response on a scale of 1-10 for task accuracy.\n\nUser input: x"
        self.assertEqual(criterion_category(lowered), "task_accuracy")

    def test_unknown_header_returns_none(self):
        self.assertIsNone(criterion_category("Score this reply for vibes.\n\nUser input: x"))

    def test_empty_and_none_are_safe(self):
        self.assertIsNone(criterion_category(""))
        self.assertIsNone(criterion_category(None))

    def test_only_the_header_is_inspected(self):
        """A rubric that merely *discusses* helpfulness further down is not
        reclassified — otherwise every rubric would trip the guard."""
        text = (
            "Rate this response on a scale of 1-10 for Coherence & Clarity.\n\n"
            "Criteria:\n- Ignore whether the answer is Helpfulness-oriented\n"
            "- Judge only structure\n\nUser input: {input}\n"
        )
        self.assertEqual(criterion_category(text), "coherence")


class TestCriterionMatches(unittest.TestCase):
    def test_mismatch_is_detected(self):
        self.assertFalse(criterion_matches(STALE_RUBRIC, "coherence"))

    def test_match_passes(self):
        self.assertTrue(criterion_matches(COHERENCE_RUBRIC, "coherence"))
        self.assertTrue(criterion_matches(STALE_RUBRIC, "helpful"))

    def test_hand_written_rubric_is_not_blocked(self):
        """No recognisable header means no claim to contradict — a user who
        writes their own rubric must not be locked out."""
        self.assertTrue(criterion_matches("Score 1-10 on vibes.\n{input}", "coherence"))


class TestConflictReport(unittest.TestCase):
    def test_the_exact_2026_07_25_failure(self):
        conflicts = _criterion_conflicts(
            STALE_RUBRIC,
            "coherence",
            stamped_criteria="helpful",
            stamped_train_data="theprint/survival-guide",
            configured_train_data="theprint/GeneralChat-GPT",
        )
        kinds = {c["kind"] for c in conflicts}
        self.assertEqual(kinds, {"category", "dataset"})
        cat = next(c for c in conflicts if c["kind"] == "category")
        self.assertEqual(cat["expected"], "Coherence & Clarity")
        self.assertEqual(cat["actual"], "Helpfulness")

    def test_header_alone_catches_it_without_provenance(self):
        """The browser sends no provenance for a legacy cached criterion, so
        the header check has to stand on its own."""
        conflicts = _criterion_conflicts(STALE_RUBRIC, "coherence")
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["kind"], "category")

    def test_dataset_change_alone_is_a_conflict(self):
        conflicts = _criterion_conflicts(
            COHERENCE_RUBRIC, "coherence",
            stamped_criteria="coherence",
            stamped_train_data="theprint/old-data",
            configured_train_data="theprint/new-data",
        )
        self.assertEqual([c["kind"] for c in conflicts], ["dataset"])

    def test_consistent_criterion_has_no_conflicts(self):
        self.assertEqual(_criterion_conflicts(
            COHERENCE_RUBRIC, "coherence",
            stamped_criteria="coherence",
            stamped_train_data="theprint/GeneralChat-GPT",
            configured_train_data="theprint/GeneralChat-GPT",
        ), [])

    def test_category_is_not_double_reported(self):
        """Header and provenance both disagree — report it once, not twice."""
        conflicts = _criterion_conflicts(
            STALE_RUBRIC, "coherence", stamped_criteria="helpful"
        )
        self.assertEqual(len([c for c in conflicts if c["kind"] == "category"]), 1)

    def test_missing_dataset_info_does_not_invent_a_conflict(self):
        self.assertEqual(_criterion_conflicts(
            COHERENCE_RUBRIC, "coherence",
            stamped_criteria="coherence",
            stamped_train_data="",
            configured_train_data="theprint/GeneralChat-GPT",
        ), [])


class TestStartEndpointGuard(unittest.TestCase):
    """End-to-end through the real FastAPI route."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import auto_sft.web as web

        cls.web = web
        cls.tmp = Path(tempfile.mkdtemp(prefix="autosft-guard-"))
        (cls.tmp / "config").mkdir()
        (cls.tmp / "runs").mkdir()
        (cls.tmp / "data").mkdir()

        # A real dataset file so the pre-flight existence check passes.
        train_file = cls.tmp / "data" / "train.jsonl"
        train_file.write_text(json.dumps({"instruction": "hi", "output": "hello"}) + "\n")

        settings = dict(web.DEFAULT_SETTINGS)
        settings.update({"eval_criteria": "coherence", "train_data": str(train_file)})
        (cls.tmp / "config" / "settings.json").write_text(json.dumps(settings))

        # Never actually spawn a training subprocess from a test.
        cls.launched = []

        async def fake_run_training(settings, session_id, runs_path, tp, fp):
            cls.launched.append(session_id)
            tp["running"] = False

        cls.real_run_training = web.run_training
        web.run_training = fake_run_training

        cls.app = web.create_app(runs_dir=str(cls.tmp / "runs"), config_dir=str(cls.tmp / "config"))
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        cls.web.run_training = cls.real_run_training
        cls.client.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.__class__.launched = []

    def _sessions(self):
        return sorted(p.name for p in (self.tmp / "runs").iterdir() if p.is_dir())

    def test_mismatched_criterion_is_refused(self):
        before = self._sessions()
        res = self.client.post("/api/runs/start", json={
            "custom_criterion": STALE_RUBRIC,
            "criterion_criteria": "helpful",
            "criterion_train_data": "theprint/survival-guide",
        })
        self.assertEqual(res.status_code, 409)
        detail = res.json()["detail"]
        self.assertEqual(detail["error"], "criterion_mismatch")
        self.assertTrue(detail["conflicts"])
        # Nothing was started and no session directory was left behind.
        self.assertEqual(self._sessions(), before)
        self.assertEqual(self.launched, [])

    def test_matching_criterion_starts(self):
        res = self.client.post("/api/runs/start", json={
            "custom_criterion": COHERENCE_RUBRIC,
            "criterion_criteria": "coherence",
        })
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["status"], "started")
        session_id = res.json()["session_id"]
        written = (self.tmp / "runs" / session_id / "custom_criterion.txt").read_text()
        self.assertIn("Coherence & Clarity", written)
        state = json.loads((self.tmp / "runs" / session_id / "state.json").read_text())
        self.assertEqual(state["configured_category"], "coherence")

    def test_force_overrides_the_guard(self):
        res = self.client.post("/api/runs/start", json={
            "custom_criterion": STALE_RUBRIC,
            "criterion_criteria": "helpful",
            "force_criterion": True,
        })
        self.assertEqual(res.status_code, 200, res.text)

    def test_empty_criterion_is_unaffected(self):
        """Blank criterion means auto-generate — the guard must not fire."""
        res = self.client.post("/api/runs/start", json={"custom_criterion": ""})
        self.assertEqual(res.status_code, 200, res.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
