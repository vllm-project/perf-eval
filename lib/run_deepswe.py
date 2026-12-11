"""Run DeepSWE (https://github.com/datacurve-ai/deep-swe) against a running server.

Usage: python3 lib/run_deepswe.py run --model <served model> --base-url <url> --out <dir> [--config <json>]
       python3 lib/run_deepswe.py prepare [--config <json>]

--config is the workload's deepswe: block as JSON (see README). Needs docker
on this host. Exits non-zero if any task hit an infrastructure error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "https://github.com/datacurve-ai/deep-swe.git"
MINI_SWE_AGENT = "2.4.6"
DONE = ".perf-eval-complete"
DEFAULTS = {"ref": "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea", "tasks": None, "n_tasks": None,
            "seed": 0, "concurrency": 8, "step_limit": 0, "timeout_minutes": None, "model_kwargs": {}}
# Anything else, e.g. a request that failed all retries, is an infrastructure error.
AGENT_OK = {"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError",
            "ContextWindowExceededError"}
CACHE = Path(os.environ.get("DEEPSWE_CACHE_DIR") or ".deepswe").resolve()


def docker(*args: str, timeout: float | None = None, check: bool = False):
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=check)


def prepare(ref: str) -> tuple[Path, Path]:
    """deep-swe's tasks/ at ref and a mini-swe-agent venv, both cached."""
    if docker("info").returncode != 0:
        sys.exit("[deepswe] needs a Docker daemon on this host for the task containers")
    root, venv = CACHE / ref, CACHE / f"mini-swe-agent-{MINI_SWE_AGENT}"
    if not (root / DONE).is_file():
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        for cmd in (["init", "-q"], ["fetch", "-q", "--depth", "1", REPO, ref], ["checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(root), *cmd], check=True)
        (root / DONE).touch()
    python = venv / "bin" / "python"
    if not (venv / DONE).is_file():
        shutil.rmtree(venv, ignore_errors=True)
        # Ubuntu's python3 may have no ensurepip.
        if subprocess.run([sys.executable, "-m", "venv", str(venv)]).returncode != 0:
            subprocess.run([sys.executable, "-m", "venv", "--clear", "--without-pip", str(venv)], check=True)
            with urllib.request.urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=300) as r:
                subprocess.run([str(python), "-", "-q"], input=r.read(), check=True)
        subprocess.run([str(python), "-m", "pip", "install", "-q", f"mini-swe-agent=={MINI_SWE_AGENT}"], check=True)
        (venv / DONE).touch()
    return root / "tasks", python


def agent(spec_path: str) -> None:
    """One task's agent, run under the venv's python: mini-swe-agent as Pier
    runs it (mini.yaml, no cost limit), with its commands in a no-network
    container of the task image, then the task's commits collected."""
    import litellm
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.models import get_model

    litellm.suppress_debug_info = True
    spec = json.loads(Path(spec_path).read_text())
    out, cfg = Path(spec["out"]), get_config_from_spec("mini.yaml")
    model = get_model(config={**cfg["model"], "model_name": spec["model"], "model_class": "litellm",
                              "cost_tracking": "ignore_errors",
                              "model_kwargs": {**cfg["model"]["model_kwargs"], **spec["model_kwargs"]}})
    env = DockerEnvironment(image=spec["image"], cwd="/app", env=cfg["environment"]["env"], timeout=30,
                            run_args=["--rm", "--network", "none", "--label", spec["label"], *spec["limits"]],
                            container_timeout=f"{spec['wall_s'] + 3600}s", pull_timeout=3600)
    a = DefaultAgent(model, env, **{**cfg["agent"], "cost_limit": 0, "step_limit": spec["step_limit"],
                                    "wall_time_limit_seconds": spec["wall_s"], "output_path": out / "trajectory.json"})
    try:
        try:
            info = a.run(spec["instruction"])
        except Exception as e:  # noqa: BLE001  the trajectory is saved; still collect
            info = {"exit_status": type(e).__name__}
        collected = env.execute({"command": spec["collect"]}, timeout=600)
        subprocess.run(["docker", "cp", f"{env.container_id}:/logs/artifacts/model.patch", str(out)],
                       capture_output=True)
    finally:
        env.cleanup()
    (out / "agent.json").write_text(json.dumps({"exit_status": info.get("exit_status"), "steps": a.n_calls,
                                                "collect_rc": collected["returncode"]}))


def run_task(task_dir: Path, cfg: dict, python: Path, args, label: str) -> dict:
    meta = tomllib.loads((task_dir / "task.toml").read_text())
    env = meta["environment"]
    image = env["docker_image"]
    limits = ["--cpus", str(env["cpus"]), "--memory", f"{env['memory_mb']}m"]
    out = Path(args.out).resolve() / task_dir.name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    row, start = {"task": task_dir.name, "language": meta["metadata"]["language"], "reward": None}, time.monotonic()
    try:
        if docker("image", "inspect", image).returncode != 0:
            docker("pull", "-q", image, timeout=3600, check=True)
        wall = cfg["timeout_minutes"] * 60 if cfg["timeout_minutes"] else int(meta["agent"]["timeout_sec"])
        (out / "spec.json").write_text(json.dumps({
            "out": str(out), "instruction": (task_dir / "instruction.md").read_text(), "image": image,
            "label": label, "limits": limits, "model": f"hosted_vllm/{args.model}",
            "model_kwargs": {"api_base": args.base_url.rstrip("/") + "/v1", "api_key": "EMPTY",
                             "timeout": 3600, **cfg["model_kwargs"]},
            "step_limit": cfg["step_limit"], "wall_s": wall, "collect": meta["verifier"]["collect"][0]["command"],
        }))
        env_vars = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | {
            "MSWEA_CONFIGURED": "true", "MSWEA_SILENT_STARTUP": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "MSWEA_GLOBAL_CONFIG_DIR": str(python.parents[1] / "config")}
        with (out / "agent.log").open("w") as f:
            subprocess.run([str(python), __file__, "agent", str(out / "spec.json")], env=env_vars,
                           stdout=f, stderr=subprocess.STDOUT, timeout=wall + 3600)
        row |= json.loads((out / "agent.json").read_text())
        row["reward"] = grade(task_dir, image, limits, label, out, int(meta["verifier"]["timeout_sec"]))
        row["problems"] = ([f"agent exited {row['exit_status']}"] if row["exit_status"] not in AGENT_OK else []) + \
            (["collect failed"] if row["collect_rc"] else []) + (["grader crashed"] if row["reward"] not in (0, 1) else [])
    except Exception as e:  # noqa: BLE001  a task's failure is its row
        row["problems"] = [f"{type(e).__name__}: {e}"]
    row["minutes"] = round((time.monotonic() - start) / 60, 1)
    print(f"[deepswe] {json.dumps(row)}", flush=True)
    return row


def grade(task_dir: Path, image: str, limits: list, label: str, out: Path, timeout: int):
    """The task's tests/test.sh in a fresh no-network container, as Harbor's
    separate verifier runs it. Files go through docker cp, not bind mounts."""
    stage = out / ".stage"
    shutil.copytree(task_dir / "tests", stage / "tests", ignore=shutil.ignore_patterns("Dockerfile"))
    (stage / "logs" / "verifier").mkdir(parents=True)
    (stage / "logs" / "artifacts").mkdir()
    if (out / "model.patch").is_file():
        shutil.copy2(out / "model.patch", stage / "logs" / "artifacts")
    name = f"deepswe-verify-{uuid.uuid4().hex[:8]}"
    docker("create", "--name", name, "--label", label, "--network", "none", *limits, "-w", "/app",
           image, "bash", "/tests/test.sh", check=True)
    try:
        docker("cp", f"{stage}/.", f"{name}:/", check=True)
        with (out / "verifier.log").open("w") as f:
            try:
                subprocess.run(["docker", "start", "-a", name], stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            except subprocess.TimeoutExpired:
                docker("kill", name)
        docker("cp", f"{name}:/logs/verifier", str(out))
    finally:
        docker("rm", "-f", name)
        shutil.rmtree(stage)
    reward = out / "verifier" / "reward.json"
    return json.loads(reward.read_text())["reward"] if reward.is_file() else None


def run(args, cfg: dict) -> None:
    tasks_dir, python = prepare(cfg["ref"])
    available = sorted(p.name for p in tasks_dir.iterdir() if (p / "task.toml").is_file())
    ids = cfg["tasks"] or (sorted(random.Random(cfg["seed"]).sample(available, min(cfg["n_tasks"], len(available))))
                           if cfg["n_tasks"] else available)
    if unknown := set(ids) - set(available):
        sys.exit(f"[deepswe] unknown tasks: {sorted(unknown)}")
    label = f"perf-eval-deepswe={uuid.uuid4().hex[:12]}"

    def cleanup(signum=None, _frame=None):
        if leftover := docker("ps", "-aq", "--filter", f"label={label}").stdout.split():
            docker("rm", "-f", *leftover)
        if signum:
            os._exit(128 + signum)

    signal.signal(signal.SIGTERM, cleanup)
    signal.signal(signal.SIGINT, cleanup)
    print(f"[deepswe] {len(ids)} tasks, model {args.model}, deep-swe {cfg['ref'][:12]}", flush=True)
    try:
        with ThreadPoolExecutor(cfg["concurrency"]) as pool:
            rows = list(pool.map(lambda t: run_task(tasks_dir / t, cfg, python, args, label), ids))
    finally:
        cleanup()
    n, passed = len(rows), sum(r["reward"] == 1 for r in rows)
    score, errors = passed / n, sum(bool(r["problems"]) for r in rows)
    stderr = math.sqrt(score * (1 - score) / n)
    out = Path(args.out)
    (out / "summary.json").write_text(json.dumps({"score": score, "stderr": stderr, "passed": passed, "tasks": n,
                                                  "errors": errors, "config": cfg, "results": rows}, indent=2))
    # lm_eval's results format, for ingest.py.
    (out / f"results_{time.strftime('%Y-%m-%dT%H-%M-%S')}.json").write_text(json.dumps({
        "results": {"deepswe": {"acc,none": score, "acc_stderr,none": stderr, "alias": "deepswe"}},
        "configs": {"deepswe": {"task": "deepswe", "num_fewshot": 0}}, "versions": {"deepswe": 1},
        "n-shot": {"deepswe": 0}, "config": {"model": "local-chat-completions", "model_args": f"model={args.model}"},
    }))
    print(f"[deepswe] {passed}/{n} passed ({score:.3f} ± {stderr:.3f}), {errors} with errors", flush=True)
    sys.exit(1 if errors else 0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "prepare", "agent"])
    p.add_argument("spec", nargs="?", help=argparse.SUPPRESS)
    p.add_argument("--config", default="{}")
    p.add_argument("--model")
    p.add_argument("--base-url")
    p.add_argument("--out")
    args = p.parse_args()
    cfg = DEFAULTS | json.loads(args.config)
    if args.cmd == "agent":
        agent(args.spec)
    elif args.cmd == "prepare":
        prepare(cfg["ref"])
    else:
        if not (args.model and args.base_url and args.out):
            p.error("run needs --model, --base-url and --out")
        Path(args.out).mkdir(parents=True, exist_ok=True)
        run(args, cfg)


if __name__ == "__main__":
    main()
