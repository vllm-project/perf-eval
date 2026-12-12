"""Run DeepSWE (https://github.com/datacurve-ai/deep-swe) against a running server.

Usage: python3 lib/run_deepswe.py run --model <served model> --base-url <url> --out <dir> [--config <json>]
       python3 lib/run_deepswe.py prepare [--config <json>]

--config is the workload's deepswe: block as JSON (see README). The agent is
kimi-code, as in the Kimi Vendor Verifier. Task images are pulled from their
registry and run under proot, so no Docker daemon is needed. Exits non-zero if
any task hit an infrastructure error.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "https://github.com/datacurve-ai/deep-swe.git"
PROOT = ("https://github.com/proot-me/proot/releases/download/v5.5.0/proot",
         "db185300a9daabbce86aca7632d8c7fdc4249f6f153171954013b70c5f491ec0")
# KVV requires kimi-code >= 0.29.0, and 0.29.0 drops vLLM's `reasoning` field.
KIMI = ("https://code.kimi.com/kimi-code/binaries/0.29.1/kimi-code-linux-x64",
        "17bbd64d3f652b4a2cefe708265829ef184df05af133330744667e809aded31a")
# kimi-code's Grep and Glob need rg and otherwise download it, which fails with
# no network. This is the archive kimi-code itself pins (rgLocator.ts).
RG = ("https://github.com/BurntSushi/ripgrep/releases/download/15.0.0/ripgrep-15.0.0-x86_64-unknown-linux-musl.tar.gz",
      "253ad0fd5fef0d64cba56c70dccdacc1916d4ed70ad057cc525fcdb0c3bbd2a7")
RG_MISSING = re.compile(r"ripgrep \(rg\) is not available|Failed to download ripgrep|ripgrep was installed to")
KIMI_HOME = "/installed-agent/kimi-home"
DONE = ".perf-eval-complete"
DEFAULTS = {"ref": "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea", "tasks": None, "n_tasks": None,
            "seed": 0, "concurrency": 8, "timeout_minutes": None, "effort": "max"}
# Their reference solutions fail under proot on the MI355X pods: go segfaults
# building or testing the first four, with or without PROOT_NO_SECCOMP, and a
# timing test (eicrud) and a GOGC test (prometheus) fail. Left out unless
# listed in tasks.
EXCLUDED = {"arcane-drift-detection-baselines", "goreleaser-retry-publish-auditing",
            "kgateway-consistent-hash-policy", "ytt-jsonpath-query-api",
            "eicrud-keyset-pagination-cursor", "prometheus-transactional-reload-status"}
CACHE = Path(os.environ.get("DEEPSWE_CACHE_DIR") or ".deepswe").resolve()
PULLS = threading.BoundedSemaphore(8)
MANIFESTS = ", ".join(f"application/vnd.{t}+json" for t in (
    "oci.image.index.v1", "docker.distribution.manifest.list.v2",
    "oci.image.manifest.v1", "docker.distribution.manifest.v2"))


def download(url: str, sha256: str) -> bytes:
    with urllib.request.urlopen(url, timeout=600) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        sys.exit(f"[deepswe] {url} does not match its pinned sha256")
    return data


def install(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.chmod(0o755)
    tmp.rename(path)


def prepare(ref: str) -> tuple[Path, dict]:
    """deep-swe's tasks/ at ref, and proot, kimi-code and rg, all cached."""
    root = CACHE / ref
    if not (root / DONE).is_file():
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        for cmd in (["init", "-q"], ["fetch", "-q", "--depth", "1", REPO, ref], ["checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(root), *cmd], check=True)
        (root / DONE).touch()
    tools = {"proot": CACHE / "proot-5.5.0", "kimi": CACHE / "kimi-0.29.1", "rg": CACHE / "rg-15.0.0"}
    for name, (url, sha) in (("proot", PROOT), ("kimi", KIMI)):
        if not tools[name].is_file():
            install(tools[name], download(url, sha))
    if not tools["rg"].is_file():
        with tarfile.open(fileobj=io.BytesIO(download(*RG))) as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("/rg"))
            install(tools["rg"], tar.extractfile(member).read())
    return root / "tasks", {k: str(v) for k, v in tools.items()}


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
        # Anonymous pulls are rate limited (ECR Public answers 429), so back off.
        for attempt in range(8):
            try:
                return opener.open(urllib.request.Request(f"{base}/{path}", headers=h), timeout=600)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 7:
                    raise
                wait = e.headers.get("Retry-After", "")
                time.sleep(int(wait) if wait.isdigit() else min(300, 5 * 2 ** attempt) * random.uniform(0.5, 1.5))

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


def relay(listener: socket.socket, connect) -> None:
    """Forward each connection to listener to a new connect(), in background threads."""
    def pump(src, dst, done):
        try:
            while data := src.recv(1 << 16):
                dst.sendall(data)
        except OSError:
            pass
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        if done.acquire(blocking=False):
            return
        src.close()
        dst.close()

    def accept():
        while True:
            client, _ = listener.accept()
            try:
                upstream = connect()
            except OSError:
                client.close()
                continue
            done = threading.Lock()
            for a, b in ((client, upstream), (upstream, client)):
                threading.Thread(target=pump, args=(a, b, done), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()


def sandboxed(spec: dict, rootfs: Path, argv: list[str], bridge: str = "-") -> list[str]:
    """argv run as root in rootfs under proot, as docker exec would: the image's
    env, cwd /app, kimi-code and rg in /usr/local/bin, and no network when this
    host allows user namespaces, except for bridge (see sandbox_exec).
    --kill-on-exit stops a command's leftover background processes with it."""
    cmd = [spec["proot"], "--kill-on-exit", "-0", "-r", str(rootfs), "-b", "/proc", "-b", "/dev", "-b", "/sys",
           "-b", f"{spec['kimi']}:/usr/local/bin/kimi", "-b", f"{spec['rg']}:/usr/local/bin/rg", "-w", "/app",
           "env", "-i", *spec["env"], "HOME=/root", *argv]
    return ["unshare", "-Urn", sys.executable, __file__, "exec", bridge, *cmd] if spec["no_network"] else cmd


def sandbox_exec(bridge: str, argv: list[str]) -> None:
    """Inside unshare -n's fresh network namespace: bring lo up as docker
    --network none does and, given bridge <unix socket>:<port>, relay
    127.0.0.1:<port> to that socket, the sandbox's one way out. Then run argv."""
    import fcntl
    import struct

    with socket.socket() as s:  # SIOCSIFFLAGS with IFF_UP | IFF_LOOPBACK | IFF_RUNNING
        fcntl.ioctl(s, 0x8914, struct.pack("16sH22x", b"lo", 0x1 | 0x8 | 0x40))
    if bridge != "-":
        path, _, port = bridge.rpartition(":")
        listener = socket.create_server(("127.0.0.1", int(port)))

        def connect():
            s = socket.socket(socket.AF_UNIX)
            s.connect(path)
            return s

        relay(listener, connect)
    sys.exit(subprocess.call(argv))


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


def kimi_config(model: str, port: int, max_context: int, effort: str) -> str:
    """kimi-code's config.toml, as KVV runs it: thinking at `effort`, set only
    as default_effort; with `[thinking] effort` also set, 0.29.1 sends "high"."""
    return "\n".join([
        'default_model = "k3"', 'default_permission_mode = "yolo"', "telemetry = false", "",
        "[providers.server]", 'type = "kimi"', f'base_url = "http://127.0.0.1:{port}/v1"', 'api_key = "EMPTY"', "",
        '[models."k3"]', 'provider = "server"', f"model = {json.dumps(model)}", f"max_context_size = {max_context}",
        'capabilities = ["thinking", "always_thinking", "image_in", "tool_use"]',
        'support_efforts = ["low", "high", "max"]', f'default_effort = "{effort}"', "",
        "[thinking]", "enabled = true", 'keep = "all"', ""])


def agent(task_dir: Path, meta: dict, spec: dict, root: Path, out: Path, wall: int) -> dict:
    """kimi-code on the task's instruction in root, as KVV's Pier adapter runs
    it, then the task's commits collected into out/model.patch."""
    home = root / KIMI_HOME.lstrip("/")
    home.mkdir(parents=True)
    (home / "config.toml").write_text(spec["kimi_config"])
    (home.parent / "instruction.md").write_text((task_dir / "instruction.md").read_text())
    (root / "logs" / "agent").mkdir(parents=True)
    (root / "logs" / "artifacts").mkdir()
    rc = run_group(sandboxed(spec, root, [f"KIMI_CODE_HOME={KIMI_HOME}", "bash", "-c",
                                          'kimi -p "$(cat /installed-agent/instruction.md)" --output-format stream-json'
                                          " </dev/null >/logs/agent/kimi.jsonl 2>/logs/agent/kimi.stderr"],
                             spec["bridge"]), out / "agent.log", wall)
    shutil.copytree(root / "logs" / "agent", out / "agent")
    if (home / "logs").is_dir():  # kimi.stderr only names an error class; its cause is logged here
        shutil.copytree(home / "logs", out / "agent" / "kimi-logs")
    turns = tool_calls = rg_missing = 0
    transcript = out / "agent" / "kimi.jsonl"
    for line in (transcript.read_text(errors="replace") if transcript.is_file() else "").splitlines():
        rg_missing += bool(RG_MISSING.search(line))
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("role") == "assistant":
            turns += 1
            tool_calls += len(msg.get("tool_calls") or [])
    collect = run_group(sandboxed(spec, root, ["bash", "-c", meta["verifier"]["collect"][0]["command"]]),
                        out / "collect.log", 600)
    if (root / "logs" / "artifacts" / "model.patch").is_file():
        shutil.copy2(root / "logs" / "artifacts" / "model.patch", out)
    problems = ([] if rc in (0, None) else [f"kimi-code exited {rc}"]) + \
        ([] if turns or rc is None else ["kimi-code gave no answer"]) + \
        ([] if collect == 0 else ["collect failed"]) + \
        ([f"{rg_missing} Grep/Glob call(s) failed for want of rg"] if rg_missing else [])
    return {"agent": "timeout" if rc is None else f"exit {rc}", "turns": turns, "tool_calls": tool_calls,
            "problems": problems}


def grade(task_dir: Path, image: Path, spec: dict, root: Path, out: Path, timeout: int) -> dict:
    """The task's tests/test.sh in a fresh copy of the image, as Harbor's
    separate verifier runs it. Returns its reward.json."""
    subprocess.run(["cp", "-a", str(image), str(root)], check=True)
    shutil.copytree(task_dir / "tests", root / "tests", ignore=shutil.ignore_patterns("Dockerfile"),
                    dirs_exist_ok=True)
    (root / "logs" / "verifier").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "artifacts").mkdir(exist_ok=True)
    if (out / "model.patch").is_file():
        shutil.copy2(out / "model.patch", root / "logs" / "artifacts")
    run_group(sandboxed(spec, root, ["bash", "/tests/test.sh"]), out / "verifier.log", timeout)
    shutil.copytree(root / "logs" / "verifier", out / "verifier", dirs_exist_ok=True)
    reward = out / "verifier" / "reward.json"
    return json.loads(reward.read_text()) if reward.is_file() else {}


def run_task(task_dir: Path, cfg: dict, spec: dict) -> dict:
    meta = tomllib.loads((task_dir / "task.toml").read_text())
    out = Path(spec["out"]) / task_dir.name
    work = CACHE / "work" / f"{task_dir.name}-{uuid.uuid4().hex[:8]}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    row, start = {"task": task_dir.name, "language": meta["metadata"]["language"], "reward": None}, time.monotonic()
    try:
        with PULLS:
            image, env = pull(meta["environment"]["docker_image"])
        spec = spec | {"env": env}
        work.mkdir(parents=True)
        subprocess.run(["cp", "-a", str(image), str(work / "agent")], check=True)
        wall = cfg["timeout_minutes"] * 60 if cfg["timeout_minutes"] else int(meta["agent"]["timeout_sec"])
        row |= agent(task_dir, meta, spec, work / "agent", out, wall)
        remove(work / "agent")
        reward = grade(task_dir, image, spec, work / "verify", out, int(meta["verifier"]["timeout_sec"]))
        row |= {"reward": reward.get("reward"), "f2p": f"{reward.get('f2p_passed')}/{reward.get('f2p_total')}",
                "p2p": f"{reward.get('p2p_passed')}/{reward.get('p2p_total')}", "f2p_rate": reward.get("f2p")}
        row["problems"] += [] if row["reward"] in (0, 1) else ["grader crashed"]
    except Exception as e:  # noqa: BLE001  a task's failure is its row
        row["problems"] = [f"{type(e).__name__}: {e}"]
    finally:
        remove(work)
    row["minutes"] = round((time.monotonic() - start) / 60, 1)
    print(f"[deepswe] {json.dumps(row)}", flush=True)
    return row


def run(args, cfg: dict) -> None:
    tasks_dir, tools = prepare(cfg["ref"])
    available = sorted(p.name for p in tasks_dir.iterdir() if (p / "task.toml").is_file())
    usable = [t for t in available if t not in EXCLUDED]
    ids = cfg["tasks"] or (sorted(random.Random(cfg["seed"]).sample(usable, min(cfg["n_tasks"], len(usable))))
                           if cfg["n_tasks"] else usable)
    if unknown := set(ids) - set(available):
        sys.exit(f"[deepswe] unknown tasks: {sorted(unknown)}")
    url = urllib.parse.urlparse(args.base_url)
    with urllib.request.urlopen(f"{args.base_url.rstrip('/')}/v1/models", timeout=60) as r:
        max_context = next(m["max_model_len"] for m in json.load(r)["data"] if m["id"] == args.model)
    no_network = subprocess.run(["unshare", "-Urn", "true"], capture_output=True).returncode == 0
    bridge = "-"
    if no_network:
        sock = Path(tempfile.mkdtemp(prefix="deepswe-")) / "server.sock"
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(sock))
        listener.listen(64)
        relay(listener, lambda: socket.create_connection((url.hostname, url.port)))
        bridge = f"{sock}:{url.port}"
    spec = tools | {"no_network": no_network, "bridge": bridge, "out": str(Path(args.out).resolve()),
                    "kimi_config": kimi_config(args.model, url.port, max_context, cfg["effort"])}
    print(f"[deepswe] {len(ids)} tasks, model {args.model} at effort {cfg['effort']}, deep-swe {cfg['ref'][:12]}"
          f"{'' if no_network else ', WITH network access (no user namespaces here)'}", flush=True)
    with ThreadPoolExecutor(cfg["concurrency"]) as pool:
        rows = list(pool.map(lambda t: run_task(tasks_dir / t, cfg, spec), ids))
    n, passed = len(rows), sum(r["reward"] == 1 for r in rows)
    score, errors = passed / n, sum(bool(r["problems"]) for r in rows)
    stderr = math.sqrt(score * (1 - score) / n)
    # Pass-to-pass tests outnumber fail-to-pass ones, often 100 to 1, so this
    # tracks progress on what each task asks for, not the grader's "partial".
    f2p = sum(r.get("f2p_rate") or 0 for r in rows) / n
    out = Path(args.out)
    (out / "summary.json").write_text(json.dumps({"score": score, "stderr": stderr, "passed": passed, "tasks": n,
                                                  "f2p_rate": f2p, "errors": errors, "config": cfg,
                                                  "results": rows}, indent=2))
    # lm_eval's results format, for ingest.py.
    (out / f"results_{time.strftime('%Y-%m-%dT%H-%M-%S')}.json").write_text(json.dumps({
        "results": {"deepswe": {"acc,none": score, "acc_stderr,none": stderr, "alias": "deepswe"}},
        "configs": {"deepswe": {"task": "deepswe", "num_fewshot": 0}}, "versions": {"deepswe": 1},
        "n-shot": {"deepswe": 0}, "config": {"model": "local-chat-completions", "model_args": f"model={args.model}"},
    }))
    print(f"[deepswe] {passed}/{n} passed ({score:.3f} ± {stderr:.3f}), mean fail-to-pass rate {f2p:.3f}, "
          f"{errors} with errors", flush=True)
    sys.exit(1 if errors else 0)


def main() -> None:
    if sys.argv[1:2] == ["exec"]:
        sandbox_exec(sys.argv[2], sys.argv[3:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "prepare"])
    p.add_argument("--config", default="{}")
    p.add_argument("--model")
    p.add_argument("--base-url")
    p.add_argument("--out")
    args = p.parse_args()
    cfg = DEFAULTS | json.loads(args.config)
    if args.cmd == "prepare":
        prepare(cfg["ref"])
    else:
        if not (args.model and args.base_url and args.out):
            p.error("run needs --model, --base-url and --out")
        Path(args.out).mkdir(parents=True, exist_ok=True)
        run(args, cfg)


if __name__ == "__main__":
    main()
