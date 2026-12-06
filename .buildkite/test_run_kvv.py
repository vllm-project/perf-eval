#!/usr/bin/env python3
"""Stdlib-only tests for lib/run_kvv.py scoring and the kvv workload block.

Run with ``python3 .buildkite/test_run_kvv.py``. KVV's outputs are built here
in the shapes KVV writes them; no checkout, GPU or network is needed.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
import zipfile
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "lib" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_kvv, parse_workload = load("run_kvv"), load("parse_workload")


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
        self.assertEqual((result["score"], result["failed_requests"]), (0.5, 1))
        self.assertEqual(result["per_type"], {"abstention": 0.75, "summarization": 0.0})
        self.assertEqual(problems, ["1 judge call(s) gave up and scored 0"])
        self.assertTrue((self.out / "scores.jsonl").is_file())


class WorkloadTest(unittest.TestCase):
    def emit(self, step):
        """parse_workload.py's output for the kvv workload's step $KVV_STEP."""
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"KVV_STEP": step}), contextlib.redirect_stdout(out):
            parse_workload.main(str(ROOT / "workloads" / "kimi_k3_1_pro_mi355x_kvv.yaml"))
        return out.getvalue()

    def test_kvv_steps(self):
        self.assertIn("WORKLOAD_KVV_JOBS='verify_parameters verify_tool_call_json_schema", self.emit(""))
        self.assertIn("WORKLOAD_KVV_JOBS=MMMU_pro_thinking_effort:max\n", self.emit("mmmu_pro"))
        out = self.emit("beam_judge")
        self.assertIn("WORKLOAD_KVV_JOBS=beam_judge\n", out)
        # The judge gets the profile's env and its own, not the served model's.
        self.assertIn("WORKLOAD_KVV_JUDGE_SERVE_ARGS='--served-model-name kimi-k2.6 ", out)
        self.assertNotIn("SITUV2", out.split("WORKLOAD_KVV_JUDGE_ENV=")[1].split("WORKLOAD_")[0])
        with self.assertRaises(SystemExit):
            self.emit("missing")

    def test_rejects_bad_kvv(self):
        ref = "7b938c38bbd89c2404a9ed5e7cb40da8079206b4"
        judge = {"model": "org/judge"}
        gen, verify = ["beam_generate"], ["verify_parameters"]
        parse_workload.validate_kvv({"ref": ref, "steps": {"a": [*verify, *gen, "beam_judge"]},
                                     "judge": judge}, "w")
        for steps, judge_ in (
                ({"a": [*gen, "beam_judge", *verify]}, judge),  # the judge replaces the server
                ({"a": ["beam_judge", *gen]}, judge),
                ({"gen": gen, "judge": [*verify, "beam_judge"]}, judge),
                ({"gen": gen, "judge": ["beam_judge"], "verify": verify}, judge),
                ({"a": [*gen, "beam_judge"]}, None),
                ({"a": [*gen, "beam_judge"]}, {"model": "j", "serve_args": "--served-model-name=j"}),
                ({"a": ["all"]}, None), ({"a b": verify}, None), ({"a": []}, None)):
            with self.assertRaises(SystemExit, msg=steps):
                parse_workload.validate_kvv({"ref": ref, "steps": steps, "judge": judge_}, "w")
        with self.assertRaises(SystemExit):
            parse_workload.validate_kvv({"ref": "main", "steps": {"a": verify}}, "w")
        # Each kvv step is a copy of the workload's step; other tasks would run in each.
        with self.assertRaises(SystemExit):
            parse_workload.kvv_step_jobs({"kvv": {"steps": {"a": verify, "b": gen}},
                                          "vllm_bench": {"configs": [{}]}}, "w")


if __name__ == "__main__":
    unittest.main()
