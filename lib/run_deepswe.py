"""Run KVV's DeepSWE benchmark against the running vLLM server.

run_kvv.py calls this for the `deepswe` job. KVV runs DeepSWE
(https://github.com/datacurve-ai/deep-swe, 113 coding-agent tasks) on the Pier
platform with kimi-code as the agent, not through run_eval.sh, and publishes
neither its Pier adapter nor its Pier settings; deepswe/kimi_code_agent.py is
ours. WORKLOAD_DEEPSWE_AGENT=mini-swe-agent (kvv.deepswe_agent) runs Pier's
mini-swe-agent instead, the model-agnostic harness of DeepSWE's leaderboard,
over the server's chat completions. Pier runs every task as a Docker compose
project (task sandbox, verifier and an egress proxy), so the job needs a Docker
daemon with compose v2, and:

- the model server on port 443: the agent reaches it through Pier's squid
  proxy, which allows CONNECT only to 443. parse_workload.py serves a workload
  with DeepSWE there.
- the server addressed by IP: compose networks resolve the host's own name
  through the host's resolver, which on Ubuntu maps it to 127.0.1.1.
- the daemon seeing the trial directory at the same path: Pier bind-mounts
  each trial's verifier directory into its containers. With a remote daemon
  ($DOCKER_HOST) the trials run in a directory under $DEEPSWE_SHARED_DIR, a
  volume the daemon mounts at the same path; what scoring reads and each trial's
  logs go to out_dir/pier/deepswe.tar.gz. Without $DEEPSWE_SHARED_DIR they run
  in out_dir/pier.

A preflight checks all three before any task starts. Job deepswe_<i>of<n> runs
every n-th task from the i-th. DEEPSWE_TASKS=a,b runs a subset, reported incomplete.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

PIER_VERSION = "0.3.1"
DEEPSWE_REPO = "datacurve-ai/deep-swe"
DEEPSWE_SHA = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
DEEPSWE_TASKS = 113
# A same-digest copy: the cluster exceeds public.ecr.aws's anonymous pull limit.
# A new DEEPSWE_SHA needs its images copied too.
IMAGE_MIRROR = ("public.ecr.aws/d3j8x8q7/swe-bench-202605:", "rocm/vllm-dev:deepswe-")
# KVV requires kimi-code >= 0.29.0; 0.29.0 drops vLLM's `reasoning` field.
# Moonshot publishes no checksum; this is the binary the n12 trials ran.
KIMI_VERSION = "0.29.1"
KIMI_SHA256 = "17bbd64d3f652b4a2cefe708265829ef184df05af133330744667e809aded31a"
MINI_SWE_AGENT_VERSION = "2.4.6"
# Per job. KVV doesn't say; above about 20, Kimi-K3.1-Pro at effort max overflows
# an MI355X node's KV cache. Tasks take up to 2 CPUs and 8 GB, as do verifiers.
N_CONCURRENT = 16
PREFLIGHT_IMAGE = "ubuntu:24.04"
# The vLLM image has no Docker client. The dockerd pod puts its own docker CLI and
# compose plugin in this directory of the shared volume (rocOps: dockerd/deployment.yaml).
DOCKER_CLI_DIR = "docker-cli"
INFRA = ("Docker compose command failed", "429 Too Many Requests")
DONE = ".perf-eval-complete"
ADAPTER_DIR = Path(__file__).resolve().parent / "deepswe"


class SetupError(Exception):
    pass


def log(msg: str) -> None:
    print(f"[deepswe] {msg}", flush=True)


def check(cmd: list[str], what: str, **kw) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if proc.returncode:
        # stdout last: the preflight container reports what failed there.
        raise SetupError(f"{what}: {(proc.stderr + proc.stdout).strip()[-500:]}")
    return proc.stdout.strip()


def use_shared_docker_cli(shared: str | None, env: dict) -> None:
    """Put the dockerd pod's docker CLI and compose plugin on PATH unless the host has docker.

    The CLI finds plugins in <config dir>/cli-plugins, so DOCKER_CONFIG points at
    the directory that holds the compose plugin.
    """
    if shutil.which("docker"):
        return
    cli = Path(shared or "") / DOCKER_CLI_DIR
    if not shared or not (cli / "docker").is_file():
        raise SetupError(f"no docker CLI on PATH or in {cli}, where the dockerd pod installs one")
    env["PATH"] = f"{cli}{os.pathsep}{env.get('PATH', os.environ['PATH'])}"
    env["DOCKER_CONFIG"] = str(cli / "config")
    os.environ["PATH"], os.environ["DOCKER_CONFIG"] = env["PATH"], env["DOCKER_CONFIG"]


def use_docker_hub_login(cache: Path, env: dict) -> None:
    """Pull with the cluster's Docker Hub credentials ($DEEPSWE_DOCKER_AUTH, a
    docker config.json), in a config directory that keeps the CLI's plugins."""
    auth = os.environ.get("DEEPSWE_DOCKER_AUTH")
    if not auth:
        return
    config = cache / "docker-config"
    config.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(auth, config / "config.json")
    plugins = Path(env.get("DOCKER_CONFIG") or Path.home() / ".docker") / "cli-plugins"
    if plugins.is_dir() and not (config / "cli-plugins").exists():
        (config / "cli-plugins").symlink_to(plugins)
    env["DOCKER_CONFIG"] = os.environ["DOCKER_CONFIG"] = str(config)


def install_pier(cache: Path, env: dict) -> Path:
    """Pier in its own Python 3.12 (uv tool), under the cache; returns the pier binary."""
    home = cache / f"pier-{PIER_VERSION}"
    uv_env = {**env, "UV_TOOL_DIR": str(home / "tools"), "UV_TOOL_BIN_DIR": str(home / "bin"),
              "UV_PYTHON_INSTALL_DIR": str(home / "python")}
    check(["uv", "tool", "install", "--python", "3.12", f"datacurve-pier=={PIER_VERSION}"],
          "installing Pier", env=uv_env)
    # The adapter must import with Pier's own interpreter.
    check([str(home / "tools" / "datacurve-pier" / "bin" / "python"), "-c", "import kimi_code_agent"],
          "importing the kimi-code adapter", env={**env, "PYTHONPATH": str(ADAPTER_DIR)})
    return home / "bin" / "pier"


def fetch_deepswe(cache: Path) -> Path:
    root = cache / f"deep-swe-{DEEPSWE_SHA}"
    if not (root / DONE).is_file():
        shutil.rmtree(root, ignore_errors=True)
        check(["git", "clone", "-q", f"https://github.com/{DEEPSWE_REPO}.git", str(root)], "cloning deep-swe")
        check(["git", "-C", str(root), "checkout", "-q", DEEPSWE_SHA], "checking out deep-swe")
        for toml in root.glob("tasks/*/task.toml"):
            toml.write_text(toml.read_text().replace(*IMAGE_MIRROR))
        (root / DONE).write_text(DEEPSWE_SHA + "\n")
    tasks = root / "tasks"
    n = len(list(tasks.glob("*/task.toml")))
    if n != DEEPSWE_TASKS:
        raise SetupError(f"deep-swe {DEEPSWE_SHA[:12]} has {n} tasks, expected {DEEPSWE_TASKS}")
    return tasks


def host_ip() -> str:
    """The address this host routes out of (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("1.1.1.1", 53))
        return s.getsockname()[0]


def archive_results(job_dir: Path, dest: Path) -> None:
    """Pack what scoring reads, and each trial's logs, into one tarball when
    trials ran outside out_dir: as files they are over a thousand artifacts.
    run.log is left out; test.sh copies it into test-stdout.txt."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        for pattern in ("*/result.json", "*/trial.log", "*/exception.txt", "**/agent/kimi-summary.json",
                        "**/agent/kimi.jsonl", "**/agent/kimi.stderr", "**/agent/kimi-logs/**/*",
                        "**/agent/mini-swe-agent.*", "**/verifier/*"):
            for src in job_dir.glob(pattern):
                if src.is_file() and src.name != "run.log":
                    tar.add(src, arcname=src.relative_to(job_dir))


def served_context(base_url: str, model: str) -> int:
    with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=30) as r:
        models = {m["id"]: m for m in json.load(r)["data"]}
    if model not in models:
        raise SetupError(f"server does not serve {model} (has {', '.join(models)})")
    return int(models[model]["max_model_len"])


def preflight(host: str, port: int, jobs: Path) -> None:
    """From a container on a user-defined network, as Pier's squid runs: the
    server resolves to a non-loopback address and accepts connections, and the
    daemon bind-mounts `jobs` with this host's view of it."""
    if port != 443:
        raise SetupError(f"server on port {port}: Pier's proxy allows CONNECT only to 443")
    token = f"perf-eval-{os.getpid()}"
    (jobs / ".preflight").write_text(token)
    net = f"perf-eval-preflight-{os.getpid()}"
    script = (f"ip=$(getent ahostsv4 {host} | awk 'NR == 1 {{print $1}}'); "
              f"[[ -n $ip && $ip != 127.* ]] || {{ echo \"{host} resolves to ${{ip:-nothing}}\"; exit 1; }}; "
              f"timeout 5 bash -c '</dev/tcp/{host}/{port}' || {{ echo '{host}:{port} unreachable'; exit 1; }}; "
              "cat /probe/.preflight 2>/dev/null || echo 'job directory not visible'")
    check(["docker", "network", "create", net], "creating a Docker network")
    try:
        out = check(["docker", "run", "--rm", "--network", net, "-v", f"{jobs}:/probe:ro",
                     PREFLIGHT_IMAGE, "bash", "-c", script], "preflight container")
    finally:
        subprocess.run(["docker", "network", "rm", net], capture_output=True)
    if out.splitlines()[-1:] != [token]:
        raise SetupError(f"the Docker daemon does not see {jobs} as this host does; Pier's bind mounts "
                         "need the job directory at the same path on both")
    (jobs / ".preflight").unlink()


def minutes(timing: dict | None) -> float | None:
    if not timing or not timing.get("started_at") or not timing.get("finished_at"):
        return None
    t0, t1 = (datetime.fromisoformat(timing[k]) for k in ("started_at", "finished_at"))
    return round((t1 - t0).total_seconds() / 60, 1)


def score(job_dir: Path, expected: int) -> tuple[dict, list[str]]:
    """Resolve rate over the job's trials, as InferenceX's score_jobs.py: a task
    is resolved when its verifier reward is 1 (every fail-to-pass and
    pass-to-pass test passes); a trial without a reward counts as unresolved
    and, unless its verifier timed out, is a problem."""
    tasks, no_result = {}, {}
    for path in sorted(job_dir.glob("*/result.json")):
        r = json.loads(path.read_text())
        task = (r.get("task_name") or path.parent.name).split("/")[-1]
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        e = r.get("exception_info")
        exception = None
        if e:
            msg = str(e.get("exception_message") or "")
            infra = " (infra)" if any(s in msg for s in INFRA) else ""
            exception = f"{e.get('exception_type', 'exception')}{infra}: {msg[:160]}"
        summary = {}
        for s in sorted(path.parent.glob("**/agent/kimi-summary.json")):
            summary = json.loads(s.read_text())
        tasks[task] = {
            "reward": rewards.get("reward", 0),
            "f2p": f"{rewards.get('f2p_passed', '-')}/{rewards.get('f2p_total', '-')}",
            "p2p": f"{rewards.get('p2p_passed', '-')}/{rewards.get('p2p_total', '-')}",
            "agent_minutes": minutes(r.get("agent_execution")),
            "exception": exception, **summary,
        }
        if "reward" not in rewards and (e or {}).get("exception_type") != "VerifierTimeoutError":
            no_result[task] = exception or "no verifier result"
    n = len(tasks)
    resolved = sum(1 for t in tasks.values() if t["reward"] == 1)
    rate = resolved / n if n else None
    rg_missing = sum(t.get("rg_missing_errors", 0) for t in tasks.values())
    result = {
        "score": rate,
        "stderr": math.sqrt(rate * (1 - rate) / (n - 1)) if n > 1 else 0.0,
        "resolved": resolved, "tasks_run": n, "tasks_expected": expected,
        "no_verifier_result": no_result, "rg_missing_errors": rg_missing,
        "tasks": dict(sorted(tasks.items())),
    }
    problems = []
    if n != expected:
        problems.append(f"{n}/{expected} tasks ran")
    if no_result:
        problems.append(f"{len(no_result)} task(s) have no verifier result and scored as unresolved")
    if rg_missing:
        problems.append(f"{rg_missing} kimi-code Grep/Glob call(s) failed for want of ripgrep")
    return result, problems


def remove_containers(jobs: Path) -> None:
    """Force-remove the containers bind-mounting from jobs, and their compose networks.
    Pier's own teardown gives each container 10 s, more than a cancelled step has."""
    def docker(*args: str) -> list[str]:
        out = subprocess.run(["docker", *args], capture_output=True, text=True).stdout
        return [line for line in out.splitlines() if line]

    fmt = '{{.Id}}|{{index .Config.Labels "com.docker.compose.project"}}|{{range .Mounts}}{{.Source}} {{end}}'
    ids = docker("ps", "-aq")
    ours = [r for r in (line.split("|") for line in (docker("inspect", "--format", fmt, *ids) if ids else []))
            if any(s.startswith(f"{jobs}/") for s in r[2].split())]
    if ours:
        docker("rm", "-f", *(r[0] for r in ours))
    for project in {r[1] for r in ours if r[1]}:
        nets = docker("network", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}")
        if nets:
            docker("network", "rm", *nets)


def run(model: str, base_url: str, out_dir: Path, cache: Path, env: dict,
        run_job, shard: tuple[int, int] = (1, 1)) -> tuple[int, list[str], dict, list[str]]:
    """Set up, preflight, run shard (i, n)'s tasks, every n-th from the i-th,
    with Pier, score. Returns (exit code, output lines, result, problems)."""
    subset = [t.strip() for t in os.environ.get("DEEPSWE_TASKS", "").split(",") if t.strip()]
    shared = os.environ.get("DEEPSWE_SHARED_DIR")
    jobs = (Path(shared) / f"deepswe-{os.environ.get('BUILDKITE_JOB_ID') or os.getpid()}"
            if shared else out_dir / "pier")
    shutil.rmtree(jobs, ignore_errors=True)
    jobs.mkdir(parents=True)
    # The shared volume's cleaner removes deepswe-* directories idle ~5 minutes.
    done = threading.Event()

    def heartbeat():
        while not done.wait(60):
            try:
                os.utime(jobs)
            except OSError:
                pass

    if shared:
        threading.Thread(target=heartbeat, daemon=True).start()

    def on_sigterm(signum, frame):
        try:
            remove_containers(jobs.resolve())
        except OSError:
            pass
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, on_sigterm)
    try:
        return run_trials(model, base_url, out_dir, cache, env, run_job, jobs, subset, shard)
    finally:
        signal.signal(signal.SIGTERM, previous)
        done.set()
        if shared:
            shutil.rmtree(jobs, ignore_errors=True)


def run_trials(model, base_url, out_dir, cache, env, run_job, jobs, subset, shard):
    try:
        cache.mkdir(parents=True, exist_ok=True)
        use_shared_docker_cli(os.environ.get("DEEPSWE_SHARED_DIR"), env)
        use_docker_hub_login(cache, env)
        check(["docker", "compose", "version"], "docker compose v2")
        pier = install_pier(cache, env)
        tasks_dir = fetch_deepswe(cache)
        missing = [t for t in subset if not (tasks_dir / t / "task.toml").is_file()]
        if missing:
            raise SetupError(f"DEEPSWE_TASKS names unknown tasks: {', '.join(missing)}")
        i, n = shard
        if not 1 <= i <= n:
            raise SetupError(f"no shard {i} of {n}")
        tasks = (subset or sorted(p.parent.name for p in tasks_dir.glob("*/task.toml")))[i - 1::n]
        if not tasks:
            # Pier given no -i runs every task.
            raise SetupError(f"shard {i} of {n} gets none of DEEPSWE_TASKS' {len(subset)} tasks")
        port = urllib.parse.urlparse(base_url).port
        max_len = served_context(base_url, model)
        host = host_ip()
        preflight(host, port, jobs)
    except (SetupError, OSError) as e:
        log(f"setup failed: {e}")
        return 1, [], {}, [f"setup: {e}"]

    api = f"http://{host}:{port}/v1"
    if os.environ.get("WORKLOAD_DEEPSWE_AGENT") == "mini-swe-agent":
        agent = f"mini-swe-agent {MINI_SWE_AGENT_VERSION}"
        # model_class: chat completions, not the Responses API Pier picks for openai/ models.
        agent_args = ["--agent", "mini-swe-agent", "--model", f"openai/{model}",
                      "--ak", f"version={MINI_SWE_AGENT_VERSION}", "--ak", "model_class=litellm",
                      "--ae", f"OPENAI_API_BASE={api}", "--ae", f"OPENAI_BASE_URL={api}",
                      "--ae", "OPENAI_API_KEY=EMPTY"]
    else:
        agent = f"kimi-code {KIMI_VERSION}"
        agent_args = ["--agent-import-path", "kimi_code_agent:KimiCode",
                      "--ak", f"base_url={api}", "--ak", f"model={model}", "--ak", f"max_context_size={max_len}",
                      "--ak", f"kimi_version={KIMI_VERSION}", "--ak", f"kimi_sha256={KIMI_SHA256}"]
    log(f"pier {PIER_VERSION}, deep-swe {DEEPSWE_SHA[:12]}, {agent}, "
        f"{len(tasks)} tasks (shard {i} of {n}) at {N_CONCURRENT} concurrent, model at {api}")
    inc = [a for t in tasks for a in ("-i", t)] if subset or n > 1 else []
    cmd = [str(pier), "run", "-p", str(tasks_dir), *inc, *agent_args,
           "--n-concurrent", str(N_CONCURRENT), "-o", str(jobs), "--job-name", "deepswe",
           # Pier's own failures, e.g. an agent image build's download dropping, before the agent
           # has worked. Not NonZeroAgentExitCodeError: that trial ran, and is graded.
           "--max-retries", "2", "--retry-include", "RuntimeError"]
    rc, lines = run_job(cmd, out_dir, {**env, "PYTHONPATH": str(ADAPTER_DIR)}, out_dir / "pier.log")
    result, problems = score(jobs / "deepswe", len(tasks))
    if jobs != out_dir / "pier":
        archive_results(jobs / "deepswe", out_dir / "pier" / "deepswe.tar.gz")
    if subset:
        problems.insert(0, f"DEEPSWE_TASKS ran {len(subset)} of {DEEPSWE_TASKS} tasks")
    result.update(pier=PIER_VERSION, deepswe=DEEPSWE_SHA, agent=agent, n_concurrent=N_CONCURRENT,
                  shard=f"{i}/{n}")
    return rc, lines, result, problems


if __name__ == "__main__":
    # Re-score an earlier run: run_deepswe.py <directory deepswe.tar.gz was extracted to>
    res, probs = score(Path(sys.argv[1]), DEEPSWE_TASKS)
    print(json.dumps({**res, "problems": probs}, indent=2))
