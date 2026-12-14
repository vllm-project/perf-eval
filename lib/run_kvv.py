"""Run one Kimi Vendor Verifier (KVV) job against the running vLLM server.

Usage: python3 lib/run_kvv.py <model> <base_url> <job> <ref> <out_dir> <task>
       python3 lib/run_kvv.py fetch <ref>    (only clone KVV at <ref>)

Runs KVV's own `run_eval.sh <job>` from a checkout of
https://github.com/MoonshotAI/Kimi-Vendor-Verifier at <ref>. <out_dir> gets the
job's log and outputs, a summary.json and, if it has a score, a
results_<ts>.json for ingest.py; <out_dir>/../kvv-summary.md gets a row for the
build annotation. Exits non-zero if the job failed or its result is incomplete.
The `deepswe` job, or its shard `deepswe_<i>of<n>`, is not a run_eval.sh job;
run_deepswe.py runs it on Pier.

beam_judge judges the answers beam_generate saved in
<out_dir>/../kvv-beam_generate/; run.sh serves the judge at <base_url>.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

KVV_REPO = "MoonshotAI/Kimi-Vendor-Verifier"
# git-lfs's batch API: https://github.com/git-lfs/git-lfs/blob/main/docs/api/batch.md
LFS_BATCH = f"https://github.com/{KVV_REPO}.git/info/lfs/objects/batch"
LFS_JSON = "application/vnd.git-lfs+json"
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"
DONE = ".perf-eval-complete"
INSPECT_JOBS = ("ocrbench_", "MMMU_pro_", "AIME_", "toolcall_")
# beam_judge.py's default --max-retries; a call failing that often scores 0.
JUDGE_GAVE_UP = re.compile(r"judge attempt 8 failed")


def log(msg: str) -> None:
    print(f"[kvv] {msg}", flush=True)


def fetch_kvv(ref: str, cache: Path) -> Path:
    """KVV at ref, cloned once into cache. Its git-lfs files are fetched with
    git-lfs's batch API, so the image needs no git-lfs."""
    root = cache / ref
    if (root / DONE).is_file():
        return root
    shutil.rmtree(root, ignore_errors=True)
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
    subprocess.run(["git", "clone", "-q", f"https://github.com/{KVV_REPO}.git", str(root)],
                   check=True, env=env)
    subprocess.run(["git", "-C", str(root), "checkout", "-q", ref], check=True, env=env)
    pointers = {}
    for p in sorted(root.rglob("*")):
        if ".git" in p.parts or not p.is_file() or p.stat().st_size > 1024:
            continue
        data = p.read_bytes()
        if data.startswith(LFS_POINTER):
            fields = dict(line.split(" ", 1) for line in data.decode().splitlines())
            pointers[p] = (fields["oid"].strip().removeprefix("sha256:"), int(fields["size"]))
    fetch_lfs(root, pointers)
    (root / DONE).write_text(ref + "\n")
    return root


def fetch_lfs(root: Path, pointers: dict[Path, tuple[str, int]]) -> None:
    """Replace each git-lfs pointer file with the (oid, size) object it names."""
    if not pointers:
        return
    body = {"operation": "download", "transfers": ["basic"], "hash_algo": "sha256",
            "objects": [{"oid": oid, "size": size} for oid, size in dict.fromkeys(pointers.values())]}
    req = urllib.request.Request(LFS_BATCH, json.dumps(body).encode(),
                                 {"Accept": LFS_JSON, "Content-Type": LFS_JSON})
    with urllib.request.urlopen(req, timeout=300) as r:
        objects = {o["oid"]: o for o in json.load(r)["objects"]}
    for p, (oid, _) in pointers.items():
        rel, obj = p.relative_to(root).as_posix(), objects.get(oid, {})
        if "download" not in obj.get("actions", {}):
            sys.exit(f"[kvv] LFS file {rel}: {obj.get('error') or 'no download in the batch response'}")
        download = obj["actions"]["download"]
        req = urllib.request.Request(download["href"], headers=download.get("header", {}))
        with urllib.request.urlopen(req, timeout=300) as r:
            content = r.read()
        if hashlib.sha256(content).hexdigest() != oid:
            sys.exit(f"[kvv] LFS file {rel} does not match its pointer")
        p.write_bytes(content)
        log(f"fetched LFS file {rel}")


def kvv_env(model: str, base_url: str, out_dir: Path) -> dict:
    api = base_url.rstrip("/") + "/v1"
    # perf-eval's venv is active in CI; run_eval.sh must use KVV's own uv venv.
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "CONDA_PREFIX")}
    return {
        **env,
        # vLLM is served without --api-key, but run_eval.sh requires one.
        "KIMI_BASE_URL": api, "KIMI_API_KEY": "EMPTY", "MODEL_NAME": model,
        "JUDGE_BASE_URL": api, "JUDGE_API_KEY": "EMPTY",
        # KVV's settings for an open-source server and a K3-series model.
        "THINK_MODE": "opensource", "ENABLE_THINKING_EFFORT": "true",
        "INSPECT_LOG_DIR": str(out_dir / "inspect"),
    }


def run_job(cmd: list[str], cwd: Path, env: dict, log_path: Path) -> tuple[int, list[str]]:
    """Run cmd, teeing its output to stdout and log_path."""
    lines = []
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
            lines.append(line.rstrip("\n"))
    return proc.wait(), lines


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def inspect_result(log_dir: Path) -> tuple[dict, list[str]]:
    """The score in the job's inspect log. KVV's eval.py drops a sample that
    still errors after its retries and scores the rest, so a score counts
    only if every sample completed."""
    try:
        (log,) = log_dir.glob("*.eval")
        with zipfile.ZipFile(log) as zf:
            results = json.loads(zf.read("header.json"))["results"]
        metrics = results["scores"][0]["metrics"]
        result = {"score": metrics["accuracy"]["value"], "stderr": metrics["stderr"]["value"],
                  "samples": f"{results['completed_samples']}/{results['total_samples']}"}
    except (ValueError, KeyError, IndexError, TypeError, zipfile.BadZipFile):
        return {}, ["no results in an inspect log"]
    if results["completed_samples"] != results["total_samples"]:
        return result, [f"{result['samples']} samples completed"]
    return result, []


def beam_generate_result(answers: list[dict], lines: list[str]) -> tuple[dict, list[str]]:
    loaded = [int(m[1]) for line in lines if (m := re.match(r"loaded (\d+) questions", line))]
    result = {"questions": loaded[-1] if loaded else None, "answers": len(answers),
              "errors": sum(1 for a in answers if a.get("error"))}
    problems = []
    if result["errors"]:
        problems.append(f"{result['errors']} request(s) failed all retries")
    if result["answers"] != result["questions"]:
        problems.append(f"{result['answers']}/{result['questions']} questions answered")
    return result, problems


def beam_judge_result(answers: list[dict], scores: list[dict],
                      lines: list[str]) -> tuple[dict, list[str]]:
    """The BEAM score as beam_judge.py's print_summary computes it: the mean
    over judged answers, overall and per question type."""
    def key(r):
        return r["chat_id"], r["question_type"], r["question_index"]

    score_of = {key(r): float(r["score"]) for r in scores}
    per_type = {}
    for a in answers:
        if key(a) in score_of:
            per_type.setdefault(a["question_type"], []).append(score_of[key(a)])
    values = [v for vs in per_type.values() for v in vs]
    n = len(values)
    result = {
        "score": statistics.fmean(values) if n else None,
        "stderr": statistics.stdev(values) / math.sqrt(n) if n > 1 else 0.0,
        "judged": n, "answers": len(answers),
        "failed_requests": sum(1 for a in answers if a.get("error")),
        "per_type": {qt: statistics.fmean(vs) for qt, vs in sorted(per_type.items())},
        "judge_calls_gave_up": sum(1 for line in lines if JUDGE_GAVE_UP.search(line)),
    }
    problems = []
    if n != len(answers):
        problems.append(f"{n}/{len(answers)} answers judged")
    if result["judge_calls_gave_up"]:
        problems.append(f"{result['judge_calls_gave_up']} judge call(s) gave up and scored 0")
    return result, problems


def job_outputs(root: Path) -> list[Path]:
    """The files run_eval.sh leaves in its checkout, other than BEAM's answers."""
    return [root / "logs" / "kimi_retry.log", root / "beam" / "scores.jsonl"]


def collect(job: str, root: Path, out_dir: Path, lines: list[str]) -> tuple[dict, list[str]]:
    """Copy the job's outputs to out_dir; return its result and why it is incomplete."""
    for p in job_outputs(root):
        if p.is_file():
            shutil.copy2(p, out_dir)
    if job.startswith(INSPECT_JOBS):
        return inspect_result(out_dir / "inspect")
    answers = read_jsonl(root / "beam" / "answers.jsonl")
    if job == "beam_generate":
        return beam_generate_result(answers, lines)
    if job == "beam_judge":
        return beam_judge_result(answers, read_jsonl(root / "beam" / "scores.jsonl"), lines)
    return {}, []


def add_table_row(out_dir: Path, job: str, score: float | None, minutes: float, status: str) -> None:
    table = out_dir.parent / "kvv-summary.md"
    if not table.exists():
        table.write_text("| job | score | time | status |\n|---|---|---|---|\n")
    with table.open("a") as f:
        f.write(f"| {job} | {'-' if score is None else f'{score:.4f}'} | {minutes:.1f} min | {status} |\n")


def write_results(out_dir: Path, task: str, model: str, result: dict) -> None:
    """The score in lm_eval's results format, which ingest.py reads."""
    (out_dir / f"results_{time.strftime('%Y-%m-%dT%H-%M-%S')}.json").write_text(json.dumps({
        "results": {task: {"acc,none": result["score"], "acc_stderr,none": result.get("stderr") or 0.0,
                           "alias": task}},
        "configs": {task: {"task": task, "num_fewshot": 0}},
        "versions": {task: 1}, "n-shot": {task: 0},
        "config": {"model": "local-chat-completions", "model_args": f"model={model}"},
    }, indent=2))


def main() -> None:
    cache = Path(os.environ.get("KVV_CACHE_DIR") or ".kvv").resolve()
    if len(sys.argv) == 3 and sys.argv[1] == "fetch":
        fetch_kvv(sys.argv[2], cache)
        return
    if len(sys.argv) != 7:
        sys.exit("usage: run_kvv.py <model> <base_url> <job> <ref> <out_dir> <task>\n"
                 "       run_kvv.py fetch <ref>")
    model, base_url, job, ref = sys.argv[1:5]
    out_dir, task = Path(sys.argv[5]).resolve(), sys.argv[6]
    out_dir.mkdir(parents=True, exist_ok=True)
    if not shutil.which("uv"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    log(f"{job}: model={model} kvv={ref}")
    if deepswe := re.fullmatch(r"deepswe(?:_(\d+)of(\d+))?", job):
        # Not a run_eval.sh job: KVV runs DeepSWE on Pier (see run_deepswe.py).
        import run_deepswe
        # perf-eval's venv is active in CI; Pier must use its own.
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "CONDA_PREFIX")}
        start = time.monotonic()
        shard = (int(deepswe[1]), int(deepswe[2])) if deepswe[1] else (1, 1)
        rc, lines, result, problems = run_deepswe.run(model, base_url, out_dir, cache / "deepswe",
                                                      env, run_job, shard)
        minutes = (time.monotonic() - start) / 60
    else:
        root = fetch_kvv(ref, cache)

        # Remove what an earlier job or run left. BEAM resumes from its output
        # files, so beam_generate starts from no answers.
        answers = root / "beam" / "answers.jsonl"
        saved = out_dir.parent / "kvv-beam_generate" / "answers.jsonl"
        for p in [*job_outputs(root), answers, *([saved] if job == "beam_generate" else [])]:
            p.unlink(missing_ok=True)
        shutil.rmtree(out_dir / "inspect", ignore_errors=True)
        if job == "beam_judge":
            if not saved.is_file():
                sys.exit(f"[kvv] beam_judge: no answers at {saved}; beam_generate failed or did not run")
            shutil.copy2(saved, answers)

        start = time.monotonic()
        rc, lines = run_job(["bash", "run_eval.sh", job], root, kvv_env(model, base_url, out_dir),
                            out_dir / "run_eval.log")
        minutes = (time.monotonic() - start) / 60
        # Saved for beam_judge only if run_eval.sh exited 0: after a crash the
        # answers are partial, and their mean is not the BEAM score.
        if job == "beam_generate" and rc == 0 and answers.is_file():
            shutil.copy2(answers, out_dir)

        result, problems = collect(job, root, out_dir, lines)
    summary = {"job": job, "task": task, "model": model, "kvv_ref": ref, "exit_code": rc,
               "minutes": round(minutes, 1), "problems": problems, **result}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    score = result.get("score")
    status = "; ".join(([f"exit {rc}"] if rc else []) + problems) or "ok"
    if result.get("failed_requests"):
        # KVV scores a failed request 0, so server errors lower the BEAM score.
        status += f"; {result['failed_requests']} of {result['answers']} answers are failed requests, scored 0"
    add_table_row(out_dir, job, score, minutes, status)
    if score is not None:
        write_results(out_dir, task, model, result)
    log(f"{job}: score={score} ({status}) in {minutes:.1f} min")
    sys.exit(1 if rc or problems else 0)


if __name__ == "__main__":
    main()
