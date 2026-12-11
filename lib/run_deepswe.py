"""Run DeepSWE (https://github.com/datacurve-ai/deep-swe) against a running server.

Usage: python3 lib/run_deepswe.py run --model <served model> --base-url <url> --out <dir> [--config <json>]
       python3 lib/run_deepswe.py prepare [--config <json>]

--config is the workload's deepswe: block as JSON (see README). Task images are
pulled from their registry and run under proot, so no Docker daemon is needed.
Exits non-zero if any task hit an infrastructure error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "https://github.com/datacurve-ai/deep-swe.git"
MINI_SWE_AGENT = "2.4.6"
PROOT = ("https://github.com/proot-me/proot/releases/download/v5.5.0/proot",
         "db185300a9daabbce86aca7632d8c7fdc4249f6f153171954013b70c5f491ec0")
DONE = ".perf-eval-complete"
DEFAULTS = {"ref": "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea", "tasks": None, "n_tasks": None,
            "seed": 0, "concurrency": 8, "step_limit": 0, "timeout_minutes": None, "model_kwargs": {}}
# Anything else, e.g. a request that failed all retries, is an infrastructure error.
AGENT_OK = {"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError",
            "ContextWindowExceededError"}
CACHE = Path(os.environ.get("DEEPSWE_CACHE_DIR") or ".deepswe").resolve()
MANIFESTS = ", ".join(f"application/vnd.{t}+json" for t in (
    "oci.image.index.v1", "docker.distribution.manifest.list.v2",
    "oci.image.manifest.v1", "docker.distribution.manifest.v2"))


def prepare(ref: str) -> tuple[Path, Path, Path]:
    """deep-swe's tasks/ at ref, a mini-swe-agent venv and proot, all cached."""
    root, venv, proot = CACHE / ref, CACHE / f"mini-swe-agent-{MINI_SWE_AGENT}", CACHE / "proot-5.5.0"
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
        if subprocess.run([sys.executable, "-m", "venv", str(venv)], capture_output=True).returncode != 0:
            subprocess.run([sys.executable, "-m", "venv", "--clear", "--without-pip", str(venv)], check=True)
            with urllib.request.urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=300) as r:
                subprocess.run([str(python), "-", "-q"], input=r.read(), check=True)
        subprocess.run([str(python), "-m", "pip", "install", "-q", f"mini-swe-agent=={MINI_SWE_AGENT}"], check=True)
        (venv / DONE).touch()
    if not proot.is_file():
        with urllib.request.urlopen(PROOT[0], timeout=300) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != PROOT[1]:
            sys.exit(f"[deepswe] {PROOT[0]} does not match its pinned sha256")
        tmp = proot.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.chmod(0o755)
        tmp.rename(proot)
    return root / "tasks", python, proot


def remove(path: Path) -> None:
    """rm -rf, including the read-only trees Go's module cache leaves."""
    subprocess.run(["chmod", "-R", "u+w", str(path)], stderr=subprocess.DEVNULL)
    shutil.rmtree(path, ignore_errors=True)


class _NoAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Blob downloads redirect to presigned URLs that reject our bearer token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def pull(image: str) -> tuple[Path, list[str]]:
    """The image's root filesystem and env, extracted once into the cache via the
    registry API, as docker pull would lay it out."""
    dest = CACHE / "images" / re.sub(r"[^\w.-]", "_", image)
    root, env_file = dest / "rootfs", dest / "env.json"
    if (dest / DONE).is_file():
        return root, json.loads(env_file.read_text())
    remove(dest)
    root.mkdir(parents=True)
    opener = urllib.request.build_opener(_NoAuthOnRedirect)
    ref, tag = image.rsplit(":", 1)
    host, repo = ref.split("/", 1)
    base, headers = f"https://{host}/v2/{repo}", {}

    def get(path: str, accept: str | None = None):
        h = headers | ({"Accept": accept} if accept else {})
        return opener.open(urllib.request.Request(f"{base}/{path}", headers=h), timeout=600)

    try:
        get(f"manifests/{tag}", MANIFESTS).close()
    except urllib.error.HTTPError as e:
        if e.code != 401:
            raise
        auth = dict(re.findall(r'(\w+)="([^"]*)"', e.headers["WWW-Authenticate"]))
        with opener.open(f"{auth['realm']}?service={auth.get('service', '')}&scope=repository:{repo}:pull",
                         timeout=600) as r:
            headers["Authorization"] = f"Bearer {json.load(r)['token']}"
    with get(f"manifests/{tag}", MANIFESTS) as r:
        manifest = json.load(r)
    if "manifests" in manifest:
        digest = next(m["digest"] for m in manifest["manifests"]
                      if m.get("platform", {}).get("architecture") == "amd64")
        with get(f"manifests/{digest}", MANIFESTS) as r:
            manifest = json.load(r)
    with get(f"blobs/{manifest['config']['digest']}") as r:
        env = json.load(r).get("config", {}).get("Env") or []
    blob = dest / "layer"
    for layer in manifest["layers"]:
        with get(f"blobs/{layer['digest']}") as r, blob.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        mt = layer["mediaType"]
        tar = ["tar", *(["--zstd"] if "zstd" in mt else ["-z"] if "gzip" in mt else []), "-f", str(blob)]
        # Whiteouts delete what lower layers put there; apply them before extracting.
        for name in subprocess.run([*tar, "-t"], capture_output=True, text=True, check=True).stdout.splitlines():
            parent, _, leaf = name.removeprefix("./").rstrip("/").rpartition("/")
            target = root / parent
            if not leaf.startswith(".wh.") or not os.path.realpath(target).startswith(str(root)):
                continue
            for p in (list(target.iterdir()) if leaf == ".wh..wh..opq" and target.is_dir() else [target / leaf[4:]]):
                p.unlink(missing_ok=True) if p.is_symlink() or not p.is_dir() else remove(p)
        subprocess.run([*tar, "-x", "-C", str(root), "--exclude=.wh.*"], check=True)
    blob.unlink()
    (root / "etc" / "hosts").write_text("127.0.0.1 localhost\n::1 localhost ip6-localhost ip6-loopback\n")
    env_file.write_text(json.dumps(env))
    (dest / DONE).touch()
    return root, env


def sandboxed(spec: dict, rootfs: str, argv: list[str]) -> list[str]:
    """argv run as root in rootfs under proot, as docker exec would: the image's
    env, cwd /app, and no network when this host allows user namespaces.
    --kill-on-exit stops a command's leftover background processes with it."""
    env = ["env", "-i", *spec["env"], "HOME=/root"]
    cmd = [spec["proot"], "--kill-on-exit", "-0", "-r", rootfs, "-b", "/proc", "-b", "/dev", "-b", "/sys",
           "-w", "/app", *env, *argv]
    return ["unshare", "-Urn", sys.executable, __file__, "exec", *cmd] if spec["no_network"] else cmd


def exec_with_loopback(argv: list[str]) -> None:
    """In unshare -n's fresh network namespace, bring lo up like docker
    --network none does, then exec argv."""
    import fcntl
    import socket
    import struct

    with socket.socket() as s:  # SIOCSIFFLAGS with IFF_UP | IFF_LOOPBACK | IFF_RUNNING
        fcntl.ioctl(s, 0x8914, struct.pack("16sH22x", b"lo", 0x1 | 0x8 | 0x40))
    os.execvp(argv[0], argv)


def run_group(argv: list[str], log: Path, timeout: float) -> int | None:
    """subprocess.run, killing the whole process group on timeout."""
    with log.open("w") as f:
        p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return None


def agent(spec_path: str) -> None:
    """One task's agent, run under the venv's python: mini-swe-agent as Pier
    runs it (mini.yaml, no cost limit), with its commands sandboxed in a copy
    of the task image, then the task's commits collected."""
    import platform

    import litellm
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models import get_model
    from minisweagent.utils.serialize import recursive_merge

    class SandboxEnvironment(LocalEnvironment):
        def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
            argv = sandboxed(spec, spec["rootfs"], ["bash", "-lc", action.get("command", "")])
            return super().execute({"command": shlex.join(argv)}, "/", timeout=timeout)

        def get_template_vars(self, **kwargs) -> dict:
            return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), kwargs)

    litellm.suppress_debug_info = True
    spec = json.loads(Path(spec_path).read_text())
    out, cfg = Path(spec["out"]), get_config_from_spec("mini.yaml")
    spec["env"] += [f"{k}={v}" for k, v in cfg["environment"]["env"].items()]
    model = get_model(config={**cfg["model"], "model_name": spec["model"], "model_class": "litellm",
                              "cost_tracking": "ignore_errors",
                              "model_kwargs": {**cfg["model"]["model_kwargs"], **spec["model_kwargs"]}})
    env = SandboxEnvironment(cwd="/app", timeout=30)
    a = DefaultAgent(model, env, **{**cfg["agent"], "cost_limit": 0, "step_limit": spec["step_limit"],
                                    "wall_time_limit_seconds": spec["wall_s"], "output_path": out / "trajectory.json"})
    try:
        info = a.run(spec["instruction"])
    except Exception as e:  # noqa: BLE001  the trajectory is saved; still collect
        info = {"exit_status": type(e).__name__}
    artifacts = Path(spec["rootfs"]) / "logs" / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    collected = env.execute({"command": spec["collect"]}, timeout=600)
    if (artifacts / "model.patch").is_file():
        shutil.copy2(artifacts / "model.patch", out)
    (out / "agent.json").write_text(json.dumps({"exit_status": info.get("exit_status"), "steps": a.n_calls,
                                                "collect_rc": collected["returncode"]}))


def run_task(task_dir: Path, cfg: dict, python: Path, args, sandbox: dict) -> dict:
    meta = tomllib.loads((task_dir / "task.toml").read_text())
    out = Path(args.out).resolve() / task_dir.name
    work = CACHE / "work" / f"{task_dir.name}-{uuid.uuid4().hex[:8]}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    row, start = {"task": task_dir.name, "language": meta["metadata"]["language"], "reward": None}, time.monotonic()
    try:
        image, env = pull(meta["environment"]["docker_image"])
        work.mkdir(parents=True)
        subprocess.run(["cp", "-a", str(image), str(work / "agent")], check=True)
        wall = cfg["timeout_minutes"] * 60 if cfg["timeout_minutes"] else int(meta["agent"]["timeout_sec"])
        spec = sandbox | {"env": env}
        (out / "spec.json").write_text(json.dumps(spec | {
            "out": str(out), "instruction": (task_dir / "instruction.md").read_text(), "rootfs": str(work / "agent"),
            "model": f"hosted_vllm/{args.model}",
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
        remove(work / "agent")
        row["reward"] = grade(task_dir, image, spec, work / "verify", out, int(meta["verifier"]["timeout_sec"]))
        row["problems"] = ([f"agent exited {row['exit_status']}"] if row["exit_status"] not in AGENT_OK else []) + \
            (["collect failed"] if row["collect_rc"] else []) + (["grader crashed"] if row["reward"] not in (0, 1) else [])
    except Exception as e:  # noqa: BLE001  a task's failure is its row
        row["problems"] = [f"{type(e).__name__}: {e}"]
    finally:
        remove(work)
    row["minutes"] = round((time.monotonic() - start) / 60, 1)
    print(f"[deepswe] {json.dumps(row)}", flush=True)
    return row


def grade(task_dir: Path, image: Path, spec: dict, root: Path, out: Path, timeout: int):
    """The task's tests/test.sh in a fresh copy of the image, as Harbor's
    separate verifier runs it."""
    subprocess.run(["cp", "-a", str(image), str(root)], check=True)
    shutil.copytree(task_dir / "tests", root / "tests", ignore=shutil.ignore_patterns("Dockerfile"),
                    dirs_exist_ok=True)
    (root / "logs" / "verifier").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "artifacts").mkdir(exist_ok=True)
    if (out / "model.patch").is_file():
        shutil.copy2(out / "model.patch", root / "logs" / "artifacts")
    run_group(sandboxed(spec, str(root), ["bash", "/tests/test.sh"]), out / "verifier.log", timeout)
    shutil.copytree(root / "logs" / "verifier", out / "verifier", dirs_exist_ok=True)
    reward = out / "verifier" / "reward.json"
    return json.loads(reward.read_text())["reward"] if reward.is_file() else None


def run(args, cfg: dict) -> None:
    tasks_dir, python, proot = prepare(cfg["ref"])
    available = sorted(p.name for p in tasks_dir.iterdir() if (p / "task.toml").is_file())
    ids = cfg["tasks"] or (sorted(random.Random(cfg["seed"]).sample(available, min(cfg["n_tasks"], len(available))))
                           if cfg["n_tasks"] else available)
    if unknown := set(ids) - set(available):
        sys.exit(f"[deepswe] unknown tasks: {sorted(unknown)}")
    no_network = subprocess.run(["unshare", "-Urn", "true"], capture_output=True).returncode == 0
    sandbox = {"proot": str(proot), "no_network": no_network}
    print(f"[deepswe] {len(ids)} tasks, model {args.model}, deep-swe {cfg['ref'][:12]}"
          f"{'' if no_network else ', WITH network access (no user namespaces here)'}", flush=True)
    with ThreadPoolExecutor(cfg["concurrency"]) as pool:
        rows = list(pool.map(lambda t: run_task(tasks_dir / t, cfg, python, args, sandbox), ids))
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
    if sys.argv[1:2] == ["exec"]:
        exec_with_loopback(sys.argv[2:])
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
