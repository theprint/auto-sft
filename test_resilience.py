#!/usr/bin/env python3
"""
Tests for judge resilience, run logging, and session robustness.

Regression cover for the top-5 issues fixed on 2026-07-26:
  1. CLI ignored AUTO_SFT_EVAL_API_KEY, so every CLI run scored 0.0
  2. non-ASCII model output killed a run on a cp1252 console
  3. an exception after a run was logged recorded that run a second time
  4. one oddly-named session directory 500'd the whole session list
  5. (covered by inspection — see test_lm_eval_frees_model_before_benchmark)
plus the retry/empty-reply handling requested alongside them.

Run:  .venv/Scripts/python.exe test_resilience.py
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import httpx
from openai import APIConnectionError, AuthenticationError, RateLimitError

from auto_sft import eval as ev
from auto_sft.eval import (
    JUDGE_BASE_ENV_VARS,
    JUDGE_KEY_ENV_VARS,
    JudgeAuthError,
    JudgeEmptyReply,
    chat_with_retries,
    mask_secret,
    resolve_judge_credentials,
)


# ── Fakes ──────────────────────────────────────────────────────────────────────

def reply(content, finish_reason="stop"):
    """A scripted successful completion."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                 finish_reason=finish_reason)])


NO_CHOICES = SimpleNamespace(choices=None)   # error payload in a success costume


# The SDK's exceptions want real request/response objects, not stand-ins.
def _http_response(status: int) -> httpx.Response:
    request = httpx.Request("POST", "http://judge.test/v1/chat/completions")
    return httpx.Response(status_code=status, request=request)


def auth_error():
    return AuthenticationError("invalid api key", response=_http_response(401), body=None)


def rate_limit():
    return RateLimitError("slow down", response=_http_response(429), body=None)


def connection_error():
    return APIConnectionError(request=httpx.Request("POST", "http://judge.test/v1"))


class FakeClient:
    """Replays a script of responses/exceptions and records the calls made."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        outer = self

        def create(**kwargs):
            outer.calls.append(kwargs)
            item = outer.script.pop(0) if outer.script else reply("7")
            if isinstance(item, BaseException):
                raise item
            return item

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


class NoSleep:
    """Retry backoff is real time; tests shouldn't spend it."""

    def __enter__(self):
        self.patch = mock.patch.object(ev.time, "sleep", lambda *_: None)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()
        return False


# ── 1. Credentials ─────────────────────────────────────────────────────────────

class TestJudgeCredentials(unittest.TestCase):
    """The bug: eval.py read only OPENAI_API_KEY while the docs said
    AUTO_SFT_EVAL_API_KEY, so a documented CLI setup scored every run 0.0."""

    def setUp(self):
        self._saved = {v: os.environ.get(v)
                       for v in JUDGE_KEY_ENV_VARS + JUDGE_BASE_ENV_VARS}
        for v in self._saved:
            os.environ.pop(v, None)

    def tearDown(self):
        for var, value in self._saved.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value

    def test_documented_env_var_is_used(self):
        os.environ["AUTO_SFT_EVAL_API_KEY"] = "sk-documented"
        key, _, source = resolve_judge_credentials()
        self.assertEqual(key, "sk-documented")
        self.assertIn("AUTO_SFT_EVAL_API_KEY", source)

    def test_documented_var_wins_over_openai_var(self):
        """The exact live failure: both set, and the AUTO_SFT one is the right one."""
        os.environ["AUTO_SFT_EVAL_API_KEY"] = "sk-or-correct"
        os.environ["OPENAI_API_KEY"] = "sk-wrong-provider"
        key, _, _ = resolve_judge_credentials()
        self.assertEqual(key, "sk-or-correct")

    def test_openai_var_still_works_alone(self):
        os.environ["OPENAI_API_KEY"] = "sk-legacy"
        key, _, source = resolve_judge_credentials()
        self.assertEqual(key, "sk-legacy")
        self.assertIn("OPENAI_API_KEY", source)

    def test_explicit_argument_beats_the_environment(self):
        os.environ["AUTO_SFT_EVAL_API_KEY"] = "sk-env"
        key, _, source = resolve_judge_credentials(api_key="sk-explicit")
        self.assertEqual(key, "sk-explicit")
        self.assertIn("explicit", source)

    def test_base_url_precedence_and_default(self):
        _, base, _ = resolve_judge_credentials()
        self.assertEqual(base, ev.DEFAULT_JUDGE_BASE)
        os.environ["OPENAI_BASE_URL"] = "http://localhost:1234/v1"
        self.assertEqual(resolve_judge_credentials()[1], "http://localhost:1234/v1")
        os.environ["AUTO_SFT_EVAL_API_BASE"] = "https://openrouter.ai/api/v1"
        self.assertEqual(resolve_judge_credentials()[1], "https://openrouter.ai/api/v1")

    def test_missing_key_is_reported_not_invented(self):
        key, _, source = resolve_judge_credentials()
        self.assertEqual(key, "")
        self.assertEqual(source, "none found")

    def test_web_ui_and_cli_share_one_lookup_order(self):
        from auto_sft.web import _SECRET_ENV_FALLBACKS
        self.assertEqual(_SECRET_ENV_FALLBACKS["eval_api_key"], JUDGE_KEY_ENV_VARS)

    def test_mask_never_prints_a_usable_key(self):
        masked = mask_secret("sk-or-v1-0123456789abcdef")
        self.assertNotIn("0123456789", masked)
        self.assertTrue(masked.startswith("sk-or-"))
        self.assertEqual(mask_secret(""), "(none)")
        self.assertTrue(masked.isascii())


# ── 2. Retries and empty replies ───────────────────────────────────────────────

class TestChatWithRetries(unittest.TestCase):
    def _call(self, client, **kw):
        return chat_with_retries(client, model="m", messages=[], max_tokens=100,
                                 timeout=5, base_delay=0, **kw)

    def test_plain_success(self):
        client = FakeClient([reply("8")])
        self.assertEqual(self._call(client), "8")
        self.assertEqual(len(client.calls), 1)

    def test_retries_a_transient_error_then_succeeds(self):
        client = FakeClient([rate_limit(), connection_error(), reply("6")])
        with NoSleep():
            self.assertEqual(self._call(client), "6")
        self.assertEqual(len(client.calls), 3)

    def test_retries_an_empty_reply(self):
        """An empty reply is a hiccup, not an opinion — try again."""
        client = FakeClient([reply(""), reply("   "), reply("9")])
        with NoSleep():
            self.assertEqual(self._call(client), "9")
        self.assertEqual(len(client.calls), 3)

    def test_missing_choices_is_treated_as_empty(self):
        """The crash behind the lost end-of-session analysis."""
        client = FakeClient([NO_CHOICES, reply("5")])
        with NoSleep():
            self.assertEqual(self._call(client), "5")

    def test_token_limit_retry_gets_more_room(self):
        """A reasoning model can spend its whole budget before answering."""
        client = FakeClient([reply("", finish_reason="length"), reply("7")])
        with NoSleep():
            self.assertEqual(self._call(client), "7")
        self.assertEqual(client.calls[0]["max_tokens"], 100)
        self.assertEqual(client.calls[1]["max_tokens"], 200)

    def test_gives_up_after_attempts_with_a_typed_error(self):
        client = FakeClient([reply(""), reply(""), reply("")])
        with NoSleep(), self.assertRaises(JudgeEmptyReply):
            self._call(client, attempts=3)
        self.assertEqual(len(client.calls), 3)

    def test_auth_failure_is_fatal_and_not_retried(self):
        client = FakeClient([auth_error(), reply("9")])
        with NoSleep(), self.assertRaises(JudgeAuthError):
            self._call(client)
        self.assertEqual(len(client.calls), 1, "a bad key must not be retried")

    def test_transient_error_that_never_clears_raises(self):
        client = FakeClient([rate_limit(), rate_limit()])
        with NoSleep(), self.assertRaises(JudgeEmptyReply):
            self._call(client, attempts=2)


class TestScoreSingle(unittest.TestCase):
    def _evaluator(self, script):
        e = ev.Evaluator(ev.EvalConfig(base_url="http://x/v1", api_key="k",
                                       model="m", criteria="conversational"))
        e.client = FakeClient(script)
        return e

    def test_scores_a_normal_reply(self):
        e = self._evaluator([reply("8")])
        score, raw = e.score_single("in", "out")
        self.assertEqual(score, 8.0)
        self.assertEqual(raw, "8")

    def test_unscoreable_sample_costs_the_sample_not_the_run(self):
        e = self._evaluator([reply(""), reply(""), reply(""), reply("")])
        with NoSleep():
            score, raw = e.score_single("in", "out")
        self.assertEqual(score, 0.0)
        self.assertIn("no usable content", raw)

    def test_auth_failure_propagates(self):
        """A whole session of zeroes looks like a bad model; this doesn't."""
        e = self._evaluator([auth_error()])
        with self.assertRaises(JudgeAuthError):
            e.score_single("in", "out")

    def test_batch_average_ignores_failed_samples(self):
        e = self._evaluator([reply("8"), reply(""), reply(""), reply(""), reply(""), reply("6")])
        with NoSleep(), mock.patch.object(ev.time, "sleep", lambda *_: None):
            avg, details = e.score_batch([("a", "b"), ("c", "d"), ("e", "f")])
        self.assertEqual([d[0] for d in details], [8.0, 0.0, 6.0])
        self.assertEqual(avg, 7.0)   # mean of the two that answered


# ── 3. Run logging ─────────────────────────────────────────────────────────────

class TestRunLogging(unittest.TestCase):
    """The bug: `_run_single`, `log_run` and `print_run_summary` shared one
    try/except, so a failure while *printing* logged the run a second time."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        data = self.tmp / "train.jsonl"
        data.write_text("\n".join(
            json.dumps({"instruction": f"q{i}", "input": "", "output": f"a{i}"})
            for i in range(20)), encoding="utf-8")
        self.data = data

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _loop(self, **kw):
        from auto_sft.loop import AutoSFTLoop, LoopConfig
        kw.setdefault("max_runs", 1)
        cfg = LoopConfig(train_data=str(self.data), output_dir=str(self.tmp / "runs"),
                         eval_samples=2, session_id="s",
                         custom_criterion="Rate {input} and {response}", **kw)
        loop = AutoSFTLoop(cfg)
        loop._generate_analysis = lambda *a, **k: None   # no network in tests
        return loop

    def _rows(self):
        path = self.tmp / "runs" / "s" / "runs.jsonl"
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _result(self, run_id=1):
        from auto_sft.logger import EvalSample, RunResult
        return RunResult(
            run_id=run_id, config_hash="h", config={"lora": {"r": 8, "target_modules": ["q"]}},
            score=7.0, score_details=[[7.0, "raw"], [7.0, "raw"]],
            samples=[EvalSample("p", "b", "t", 7.0, "raw")], timestamp="now")

    def test_a_reporting_failure_does_not_duplicate_the_run(self):
        import auto_sft.loop as loop_mod
        loop = self._loop()
        loop._run_single = lambda run_id, cfg: self._result(run_id)
        with mock.patch.object(loop_mod, "print_run_summary",
                               side_effect=RuntimeError("charmap can't encode")):
            loop.run(lambda: __import__("auto_sft.params", fromlist=["x"]).generate_random_config())
        rows = self._rows()
        self.assertEqual(len(rows), 1, f"run logged {len(rows)} times")
        self.assertEqual(rows[0]["score"], 7.0)
        self.assertIsNone(rows[0]["error"])

    def test_a_training_failure_is_still_logged_once(self):
        loop = self._loop()
        def boom(run_id, cfg):
            raise RuntimeError("CUDA out of memory")
        loop._run_single = boom
        loop.run(lambda: __import__("auto_sft.params", fromlist=["x"]).generate_random_config())
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["score"], 0.0)
        self.assertIn("CUDA out of memory", rows[0]["error"])

    def test_judge_auth_failure_stops_the_search(self):
        loop = self._loop(max_runs=5)
        calls = []
        def boom(run_id, cfg):
            calls.append(run_id)
            raise JudgeAuthError("endpoint rejected the request")
        loop._run_single = boom
        loop.run(lambda: __import__("auto_sft.params", fromlist=["x"]).generate_random_config())
        self.assertEqual(calls, [1], "should stop after the first auth failure")
        self.assertEqual(len(self._rows()), 1)

    def test_lm_eval_frees_model_before_benchmark(self):
        """Issue 5, by structure: the merge is a separate step from the scoring,
        so the caller can free VRAM between them."""
        from auto_sft.loop import AutoSFTLoop
        import inspect
        src = inspect.getsource(AutoSFTLoop._run_single)
        merge_at = src.index("_export_merged_for_eval")
        free_at = src.index("del model, trainer")
        score_at = src.index("_score_lm_eval")
        self.assertLess(merge_at, free_at, "merge must happen while the model is alive")
        self.assertLess(free_at, score_at, "VRAM must be freed before benchmarking")
        # _score_lm_eval must no longer receive the model at all.
        params = inspect.signature(AutoSFTLoop._score_lm_eval).parameters
        self.assertNotIn("model", params)

    def test_lm_eval_fallback_judges_the_real_samples(self):
        """It used to score an empty batch — a silent 0.0 dressed as a fallback."""
        loop = self._loop()
        loop.evaluator.client = FakeClient([reply("8"), reply("6")])
        samples = [("prompt a", "response a"), ("prompt b", "response b")]
        with NoSleep():
            score, details, eval_samples = loop._score_lm_eval(None, samples)
        self.assertEqual(score, 7.0)
        self.assertEqual(len(eval_samples), 2)
        self.assertEqual(eval_samples[0].tuned_response, "response a")


# ── 4. Session robustness ──────────────────────────────────────────────────────

class TestSessionRobustness(unittest.TestCase):
    """The bug: one session directory not named like a timestamp 500'd
    /api/sessions, taking the whole dashboard down with it."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runs = self.tmp / "runs"
        self.runs.mkdir()
        (self.tmp / "config").mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _session(self, name, state):
        d = self.runs / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "state.json").write_text(json.dumps(state), encoding="utf-8")
        return d

    def _client(self):
        from fastapi.testclient import TestClient
        from auto_sft.web import create_app
        return TestClient(create_app(str(self.runs), str(self.tmp / "config")))

    def test_custom_session_id_does_not_break_the_list(self):
        self._session("my_experiment", {"session_id": "my_experiment", "status": "complete",
                                        "run_count": 3, "elapsed_hours": 1.5})
        self._session("20260726_120000", {"session_id": "20260726_120000", "status": "complete"})
        res = self._client().get("/api/sessions")
        self.assertEqual(res.status_code, 200)
        ids = [s["id"] for s in res.json()["sessions"]]
        self.assertIn("my_experiment", ids)
        self.assertIn("20260726_120000", ids)

    def test_custom_session_detail_still_loads(self):
        self._session("my_experiment", {"session_id": "my_experiment", "status": "complete",
                                        "elapsed_hours": 2.0})
        res = self._client().get("/api/sessions/my_experiment")
        self.assertEqual(res.status_code, 200)
        self.assertAlmostEqual(res.json()["state"]["elapsed_hours"], 2.0)

    def test_elapsed_falls_back_when_the_name_is_not_a_timestamp(self):
        from auto_sft.web import _session_elapsed_hours
        d = self._session("weird", {})
        # No name, no recorded elapsed: mtime is the last resort, so ~0 not a crash.
        self.assertGreaterEqual(_session_elapsed_hours(d, {}), 0.0)
        # An ISO stamp beats mtime.
        stamp = (datetime.now() - timedelta(hours=2)).isoformat()
        self.assertAlmostEqual(
            _session_elapsed_hours(d, {"updated_at": stamp}), 2.0, places=1)

    def test_recorded_elapsed_is_preferred_over_the_directory_name(self):
        """The name carries the training process's clock, which may not be ours —
        and for a finished session it would keep growing forever."""
        from auto_sft.web import _session_elapsed_hours
        name = (datetime.now() - timedelta(hours=5)).strftime("%Y%m%d_%H%M%S")
        d = self._session(name, {})
        self.assertAlmostEqual(_session_elapsed_hours(d, {"elapsed_hours": 0.7}), 0.7)

    def test_name_is_used_when_nothing_was_recorded(self):
        from auto_sft.web import _session_elapsed_hours
        name = (datetime.now() - timedelta(hours=5)).strftime("%Y%m%d_%H%M%S")
        d = self._session(name, {})
        self.assertAlmostEqual(_session_elapsed_hours(d, {}), 5.0, places=1)

    def test_a_clock_ahead_of_ours_never_yields_negative_elapsed(self):
        """A container an hour ahead of the host used to show a negative duration."""
        from auto_sft.web import _session_elapsed_hours
        future = (datetime.now() + timedelta(hours=4)).strftime("%Y%m%d_%H%M%S")
        d = self._session(future, {})
        self.assertGreaterEqual(_session_elapsed_hours(d, {}), 0.0)

    def test_custom_session_is_listed_in_storage_so_it_can_be_deleted(self):
        self._session("my_experiment", {"status": "complete"})
        data = self._client().get("/api/storage").json()
        self.assertIn("my_experiment", [s["session_id"] for s in data["sessions"]])

    def test_delete_rejects_path_traversal(self):
        from auto_sft.web import _safe_child_dir
        from fastapi import HTTPException
        for bad in ("..", "../outside", "a/b", "", "."):
            with self.assertRaises(HTTPException, msg=bad):
                _safe_child_dir(self.runs, bad)
        self.assertEqual(_safe_child_dir(self.runs, "ok").name, "ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
