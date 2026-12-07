#!/usr/bin/env python3
"""Stdlib-only tests for lib/run_kvv.py scoring and the kvv workload block.

Run with ``python3 .buildkite/test_run_kvv.py``. KVV's outputs are built here
in the shapes KVV writes them; no checkout, GPU or network is needed.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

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

    def collect(self, job, lines=()):
        return run_kvv.collect(job, self.root, self.out, list(lines))

    def test_inspect(self):
        job = "ocrbench_thinking_effort:max"
        self.assertEqual(self.collect(job), ({}, ["no results in an inspect log"]))
        metrics = {"accuracy": {"value": 0.8}, "stderr": {"value": 0.05}}
        for completed, problems in ((10, []), (9, ["9/10 samples completed"])):
            with zipfile.ZipFile(self.out / "inspect" / "x.eval", "w") as zf:
                zf.writestr("header.json", json.dumps({"results": {
                    "total_samples": 10, "completed_samples": completed,
                    "scores": [{"metrics": metrics}]}}))
            self.assertEqual(self.collect(job), (
                {"score": 0.8, "stderr": 0.05, "samples": f"{completed}/10"}, problems))

    def test_beam(self):
        rows = [{"chat_id": c, "question_type": t, "question_index": 0, "error": e}
                for c, t, e in [("1", "abstention", None), ("2", "abstention", None),
                                ("3", "summarization", "timeout")]]
        (self.root / "beam" / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        result, problems = self.collect("beam_generate", ["loaded 4 questions"])
        self.assertEqual((result["answers"], result["errors"]), (3, 1))
        self.assertEqual(len(problems), 2)

        (self.root / "beam" / "scores.jsonl").write_text("".join(
            json.dumps({**r, "score": s}) + "\n" for r, s in zip(rows, [1.0, 0.5, 0.0])))
        result, problems = self.collect("beam_judge", ["  judge attempt 8 failed: timeout"])
        self.assertEqual((result["score"], result["failed_requests"]), (0.5, 1))
        self.assertEqual(result["per_type"], {"abstention": 0.75, "summarization": 0.0})
        self.assertEqual(problems, ["1 judge call(s) gave up and scored 0"])
        self.assertTrue((self.out / "scores.jsonl").is_file())


class FetchLfsTest(unittest.TestCase):
    def test_fetch_lfs(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root, content = Path(tmp.name), b"lfs content\n"
        oid = hashlib.sha256(content).hexdigest()
        a, b = root / "a.jsonl", root / "d" / "b.jsonl"
        b.parent.mkdir()
        pointers = {a: (oid, len(content)), b: (oid, len(content))}
        requests = []

        def urlopen(req, timeout):
            requests.append(req)
            if req.full_url == run_kvv.LFS_BATCH:
                obj = {"oid": oid, "size": len(content), **response}
                return io.BytesIO(json.dumps({"objects": [obj]}).encode())
            return io.BytesIO(served)

        response = {"actions": {"download": {"href": "https://lfs/x", "header": {"H": "1"}}}}
        served = content
        with mock.patch.object(run_kvv.urllib.request, "urlopen", urlopen):
            run_kvv.fetch_lfs(root, pointers)
            self.assertEqual((a.read_bytes(), b.read_bytes()), (content, content))
            # One object asked for once; each file downloaded with the given header.
            self.assertEqual(json.loads(requests[0].data)["objects"], [{"oid": oid, "size": len(content)}])
            self.assertEqual([r.get_header("H") for r in requests[1:]], ["1", "1"])
            served = b"other"
            with self.assertRaisesRegex(SystemExit, "does not match"):
                run_kvv.fetch_lfs(root, pointers)
            response = {"error": {"code": 404, "message": "Object does not exist"}}
            with self.assertRaisesRegex(SystemExit, "Object does not exist"):
                run_kvv.fetch_lfs(root, pointers)


class WorkloadTest(unittest.TestCase):
    def emit(self, step):
        """parse_workload.py's output for the kvv workload's step $KVV_STEP."""
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"KVV_STEP": step}), contextlib.redirect_stdout(out):
            parse_workload.main(str(ROOT / "workloads" / "kimi_k3_1_pro_kvv_mi355x.yaml"))
        return out.getvalue()

    def test_kvv_steps(self):
        self.assertIn("WORKLOAD_KVV_JOBS='ocrbench_thinking_effort:max MMMU_pro_thinking_effort:max", self.emit(""))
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
        gen, ocr = ["beam_generate"], ["ocrbench_thinking_effort:max"]
        parse_workload.validate_kvv({"ref": ref, "steps": {"a": [*ocr, *gen, "beam_judge"]},
                                     "judge": judge}, "w")
        for kvv in (
                {"steps": {"a": [*gen, "beam_judge", *ocr]}, "judge": judge},  # judge not last
                {"steps": {"a": ["beam_judge", *gen]}, "judge": judge},
                {"steps": {"gen": gen, "judge": [*ocr, "beam_judge"]}, "judge": judge},
                {"steps": {"a": [*gen, "beam_judge"]}},
                {"steps": {"a": ["all"]}},
                {"steps": {"a": ocr}, "ref": "main"}):
            with self.assertRaises(SystemExit, msg=kvv):
                parse_workload.validate_kvv({"ref": ref, **kvv}, "w")
        # Each kvv step is a copy of the workload's step; other tasks would run in each.
        with self.assertRaises(SystemExit):
            parse_workload.kvv_step_jobs({"kvv": {"steps": {"a": ocr, "b": gen}},
                                          "vllm_bench": {"configs": [{}]}}, "w")


if __name__ == "__main__":
    unittest.main()
