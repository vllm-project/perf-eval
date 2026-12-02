#!/usr/bin/env python3
"""Stdlib-only tests for lib/run_kvv.py scoring and the kvv workload block.

Run with ``python3 .buildkite/test_run_kvv.py``. KVV's outputs are built here
in the shapes KVV writes them; no checkout, GPU or network is needed.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "lib" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_kvv, run_deepswe, parse_workload = load("run_kvv"), load("run_deepswe"), load("parse_workload")


class CollectTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.out = Path(tmp.name) / "kvv", Path(tmp.name) / "out"
        (self.root / "beam").mkdir(parents=True)
        (self.out / "inspect").mkdir(parents=True)

    def test_verify_scores_passed_over_ran(self):
        (self.root / "params-report.xml").write_text(
            '<testsuites><testsuite><testcase classname="t" name="a"/>'
            '<testcase classname="t" name="b"><failure/></testcase>'
            '<testcase classname="t" name="c"><skipped/></testcase></testsuite></testsuites>')
        result, problems = run_kvv.collect("verify_parameters", self.root, self.out, [])
        self.assertEqual((result["score"], result["skipped"], result["failures"]), (0.5, 1, ["t::b"]))
        self.assertEqual(problems, ["1 test(s) failed"])
        self.assertTrue((self.out / "params-report.xml").is_file())

    def write_eval(self, completed):
        with zipfile.ZipFile(self.out / "inspect" / "x.eval", "w") as zf:
            zf.writestr("header.json", json.dumps({"status": "success", "results": {
                "total_samples": 10, "completed_samples": completed,
                "scores": [{"metrics": {"accuracy": {"value": 0.8}, "stderr": {"value": 0.05}}}]}}))

    def test_inspect_score_and_incomplete_samples(self):
        self.write_eval(10)
        result, problems = run_kvv.collect("ocrbench_thinking_effort:max", self.root, self.out, [])
        self.assertEqual((result["score"], result["stderr"], problems), (0.8, 0.05, []))
        self.write_eval(9)
        _, problems = run_kvv.collect("ocrbench_thinking_effort:max", self.root, self.out, [])
        self.assertEqual(problems, ["9/10 samples completed"])

    def test_beam(self):
        rows = [{"chat_id": c, "question_type": t, "question_index": 0, "error": e}
                for c, t, e in [("1", "abstention", None), ("2", "abstention", None),
                                ("3", "summarization", "timeout")]]
        (self.root / "beam" / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        result, problems = run_kvv.collect("beam_generate", self.root, self.out, ["loaded 4 questions"])
        self.assertEqual((result["answers"], result["errors"]), (3, 1))
        self.assertEqual(len(problems), 2)

        (self.root / "beam" / "scores.jsonl").write_text("".join(
            json.dumps({**r, "score": s}) + "\n" for r, s in zip(rows, [1.0, 0.5, 0.0])))
        lines = ["  judge attempt 8 failed: timeout"]
        result, problems = run_kvv.collect("beam_judge", self.root, self.out, lines)
        self.assertEqual(result["score"], 0.5)
        self.assertEqual(result["per_type"], {"abstention": 0.75, "summarization": 0.0})
        self.assertEqual(problems, ["1 judge call(s) gave up and scored 0"])
        self.assertTrue((self.out / "scores.jsonl").is_file())


class DeepSWEScoreTest(unittest.TestCase):
    """run_deepswe.score over trials in the layout Pier writes: <job>/<trial>/result.json."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)

    def trial(self, task, rewards=None, exception=None, summary=None):
        d = self.job / f"{task}__abc123"
        (d / "agent").mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({
            "task_name": f"deep-swe/{task}",
            "verifier_result": {"rewards": rewards} if rewards is not None else None,
            "exception_info": exception,
            "agent_execution": {"started_at": "2026-11-30T10:00:00", "finished_at": "2026-11-30T10:42:30"},
        }))
        if summary:
            (d / "agent" / "kimi-summary.json").write_text(json.dumps(summary))

    def test_resolve_rate(self):
        self.trial("a", {"reward": 1, "f2p_passed": 3, "f2p_total": 3, "p2p_passed": 9, "p2p_total": 9},
                   summary={"assistant_turns": 40, "tool_calls": 55, "rg_missing_errors": 0})
        self.trial("b", {"reward": 0, "f2p_passed": 1, "f2p_total": 3, "p2p_passed": 9, "p2p_total": 9})
        self.trial("c", {"reward": 1})
        result, problems = run_deepswe.score(self.job, 3)
        self.assertEqual((result["resolved"], result["tasks_run"]), (2, 3))
        self.assertAlmostEqual(result["score"], 2 / 3)
        self.assertAlmostEqual(result["stderr"], (2 / 3 * 1 / 3 / 2) ** 0.5)
        self.assertEqual(result["tasks"]["a"]["f2p"], "3/3")
        self.assertEqual(result["tasks"]["a"]["agent_minutes"], 42.5)
        self.assertEqual(result["tasks"]["a"]["tool_calls"], 55)
        self.assertEqual(problems, [])

    def test_incomplete(self):
        self.trial("a", {"reward": 1}, summary={"rg_missing_errors": 2})
        self.trial("b", exception={"exception_type": "RuntimeError",
                                   "exception_message": "Docker compose command failed: exit 1"})
        result, problems = run_deepswe.score(self.job, 113)
        self.assertEqual((result["resolved"], result["tasks_run"], result["score"]), (1, 2, 0.5))
        self.assertIn("(infra)", result["no_verifier_result"]["b"])
        self.assertEqual(problems, ["2/113 tasks ran",
                                    "1 task(s) have no verifier result and scored as unresolved",
                                    "2 kimi-code Grep/Glob call(s) failed for want of ripgrep"])

    def test_no_trials(self):
        result, problems = run_deepswe.score(self.job, 113)
        self.assertIsNone(result["score"])
        self.assertEqual(problems, ["0/113 tasks ran"])


class WorkloadTest(unittest.TestCase):
    def test_kvv_jobs(self):
        ref = "7b938c38bbd89c2404a9ed5e7cb40da8079206b4"
        judge = {"model": "org/judge", "serve_args": "-tp 8", "env": {"A": 1}}
        beam = ["beam_generate", "beam_judge"]
        parse_workload.validate_kvv(
            {"ref": ref, "jobs": ["beam_generate", "verify_k3_features",
                                  "MMMU_pro_thinking_effort:max", "deepswe", "beam_judge"],
             "judge": judge}, "w")
        parse_workload.validate_kvv({"ref": ref, "jobs": beam, "judge": {"model": "org/judge"}}, "w")
        for bad in ({"ref": ref, "jobs": ["all"]}, {"ref": ref, "jobs": ["MMMU_pro_thinking_effort"]},
                    {"ref": "main", "jobs": ["beam_generate"]}, {"ref": ref, "jobs": []},
                    {"ref": ref, "jobs": ["beam_judge"], "judge": judge},
                    {"ref": ref, "jobs": ["beam_judge", "beam_generate"], "judge": judge},
                    # The judge replaces the server, so nothing may follow it.
                    {"ref": ref, "jobs": [*beam, "deepswe"], "judge": judge},
                    {"ref": ref, "jobs": beam},
                    {"ref": ref, "jobs": ["beam_generate"], "judge": judge},
                    {"ref": ref, "jobs": beam, "judge": {"serve_args": "-tp 8"}},
                    {"ref": ref, "jobs": beam, "judge": {**judge, "image": "x"}},
                    {"ref": ref, "jobs": beam, "judge": {**judge, "env": ["A=1"]}},
                    {"ref": ref, "jobs": beam, "judge": {**judge, "serve_args": "--served-model-name j"}},
                    {"ref": ref, "jobs": beam, "judge": {**judge, "serve_args": "--served-model-name=j"}}):
            with self.assertRaises(SystemExit, msg=bad):
                parse_workload.validate_kvv(bad, "w")


if __name__ == "__main__":
    unittest.main()
