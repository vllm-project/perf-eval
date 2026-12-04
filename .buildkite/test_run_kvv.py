#!/usr/bin/env python3
"""Stdlib-only tests for lib/run_kvv.py scoring and the kvv workload block.

Run with ``python3 .buildkite/test_run_kvv.py``. KVV's outputs are built here
in the shapes KVV writes them; no checkout, GPU or network is needed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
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
        self.assertEqual(result["score"], 0.5)
        self.assertEqual(result["per_type"], {"abstention": 0.75, "summarization": 0.0})
        self.assertEqual(problems, ["1 judge call(s) gave up and scored 0"])
        self.assertTrue((self.out / "scores.jsonl").is_file())


class BeamAnswersTest(unittest.TestCase):
    """beam_judge scores the answers $KVV_BEAM_ANSWERS names, from another step."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.ref = "7b938c38bbd89c2404a9ed5e7cb40da8079206b4"
        root = self.tmp / "cache" / self.ref
        (root / "beam").mkdir(parents=True)
        (root / run_kvv.DONE).write_text(self.ref + "\n")
        # Scores each answer 1.0, as BEAM's judge writes scores.jsonl.
        (root / "run_eval.sh").write_text(
            "python3 -c 'import json\n"
            "rows = [json.loads(l) for l in open(\"beam/answers.jsonl\")]\n"
            "open(\"beam/scores.jsonl\", \"w\").writelines(json.dumps({**r, \"score\": 1.0}) + \"\\n\" for r in rows)'\n")
        (root / "beam" / "answers.jsonl").write_text("stale\n")
        (self.tmp / "bin").mkdir()
        (self.tmp / "bin" / "uv").write_text("")
        (self.tmp / "bin" / "uv").chmod(0o755)

    def run_judge(self, answers):
        env = {**os.environ, "KVV_CACHE_DIR": str(self.tmp / "cache"), "KVV_BEAM_ANSWERS": str(answers),
               "PATH": f"{self.tmp / 'bin'}{os.pathsep}{os.environ['PATH']}"}
        return subprocess.run(
            [sys.executable, str(ROOT / "lib" / "run_kvv.py"), "org/m", "http://x", "beam_judge",
             self.ref, str(self.tmp / "out"), "kvv_beam_judge"],
            env=env, capture_output=True, text=True)

    def test_judges_given_answers(self):
        answers = self.tmp / "answers.jsonl"
        answers.write_text(json.dumps({"chat_id": "1", "question_type": "abstention",
                                       "question_index": 0, "error": None}) + "\n")
        proc = self.run_judge(answers)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        summary = json.loads((self.tmp / "out" / "summary.json").read_text())
        self.assertEqual(summary["score"], 1.0)

    def test_missing_answers(self):
        proc = self.run_judge(self.tmp / "missing.jsonl")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no beam_generate answers", proc.stderr)


class WorkloadTest(unittest.TestCase):
    def test_kvv_steps(self):
        ref = "7b938c38bbd89c2404a9ed5e7cb40da8079206b4"
        judge = {"model": "org/judge", "serve_args": "-tp 8", "env": {"A": 1}}
        beam = {"beam": ["beam_generate", "beam_judge"]}

        def kvv(steps, **extra):
            return {"ref": ref, "steps": steps, **extra}

        parse_workload.validate_kvv(
            kvv({"all": ["beam_generate", "verify_k3_features",
                         "MMMU_pro_thinking_effort:max", "beam_judge"]}, judge=judge), "w")
        parse_workload.validate_kvv(kvv(beam, judge={"model": "org/judge"}), "w")
        # beam_judge in beam_generate's step, or alone in the last step.
        for steps in ({"verify": ["verify_parameters"], "gen": ["beam_generate"],
                       "judge": ["beam_judge"]},
                      {"verify": ["verify_parameters"], **beam}):
            parse_workload.validate_kvv(kvv(steps, judge=judge), "w")
        for bad in (kvv({"gen": ["beam_generate"], "judge": ["verify_parameters", "beam_judge"]},
                        judge=judge),
                    kvv({"gen": ["beam_generate"], "judge": ["beam_judge"],
                         "verify": ["verify_parameters"]}, judge=judge),
                    kvv({"judge": ["beam_judge"], "gen": ["beam_generate"]}, judge=judge),
                    kvv({"verify": ["verify_parameters"], "empty": []}),
                    kvv({"bad name": ["verify_parameters"]}),
                    kvv(["verify_parameters"]), kvv({}),
                    {"ref": ref, "jobs": ["verify_parameters"]},
                    kvv({"a": ["all"]}), kvv({"a": ["MMMU_pro_thinking_effort"]}),
                    {"ref": "main", "steps": {"a": ["beam_generate"]}},
                    kvv({"a": ["beam_judge"]}, judge=judge),
                    kvv({"a": ["beam_judge", "beam_generate"]}, judge=judge),
                    # The judge replaces the server, so nothing may follow it.
                    kvv({"a": ["beam_generate", "beam_judge", "verify_parameters"]}, judge=judge),
                    kvv(beam),
                    kvv({"a": ["beam_generate"]}, judge=judge),
                    kvv(beam, judge={"serve_args": "-tp 8"}),
                    kvv(beam, judge={**judge, "image": "x"}),
                    kvv(beam, judge={**judge, "env": ["A=1"]}),
                    kvv(beam, judge={**judge, "serve_args": "--served-model-name j"}),
                    kvv(beam, judge={**judge, "serve_args": "--served-model-name=j"})):
            with self.assertRaises(SystemExit, msg=bad):
                parse_workload.validate_kvv(bad, "w")


if __name__ == "__main__":
    unittest.main()
