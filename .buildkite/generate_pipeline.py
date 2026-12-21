#!/usr/bin/env python3
"""Generate Buildkite pipeline steps from workload YAML files.

Always emits one GPU-profiled step per selected workload. Selection rules:

  WORKLOADS env var set?  → run exactly those paths (comma- or newline-
                             separated; resolved against workloads/*.yaml)
  Otherwise               → run every workload with ``nightly: true``

Override env vars are propagated to each step:
  VLLM_IMAGE   full docker image URI; overrides workload's vllm.image
  VLLM_IMAGE_CUDA / VLLM_IMAGE_ROCM
               that platform's image URI; overrides everything below, for a
               build whose CUDA and ROCm images are unrelated artifacts. A
               platform with no pin of its own and no VLLM_IMAGE to fall back
               on has its workloads emitted as skipped steps.
  VLLM_COMMIT  commit SHA → vllm/vllm-openai:nightly-<sha> (Docker Hub)
  BENCH_ONLY   when truthy, run vllm bench configs and skip lm_eval tasks
  NSYS_PROFILE truthy/falsy forces nsys tracing on/off for NVIDIA workloads
               (default: the GPU profile's `nsys`); NSYS_MAX_ITERATIONS and
               NSYS_DELAY_ITERATIONS tune the traced window

Workloads can also set ``bench_only: true`` to apply BENCH_ONLY to that step
without forcing the whole build to skip lm_eval.

A workload with several ``kvv.steps`` gets a step for each, running its KVV
jobs (see make_steps).

Writes pipeline YAML to stdout for ``buildkite-agent pipeline upload``.
"""

import copy
import glob
import os
import re
import sys

import yaml

def setup_command(packages):
    return (
        "if python3 -m venv .venv; then\n"
        "  . .venv/bin/activate\n"
        "  (python -m ensurepip --upgrade --default-pip 2>/dev/null"
        " || curl -fsSL https://bootstrap.pypa.io/get-pip.py | python)\n"
        f"  python -m pip install --upgrade {packages}\n"
        "else\n"
        "  rm -rf .venv\n"
        "  (python3 -m ensurepip --user --upgrade --default-pip 2>/dev/null"
        " || curl -fsSL https://bootstrap.pypa.io/get-pip.py | python3 - --user)\n"
        f"  PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install --user --upgrade {packages}\n"
        "fi"
    )


# [ruler] + transformers: RULER builds its prompts with the model's tokenizer.
FULL_SETUP_COMMANDS = [setup_command("'lm-eval[api,ruler]' transformers pyyaml")]

BENCH_ONLY_SETUP_COMMANDS = [setup_command("pyyaml")]

RUN_TEMPLATE = (
    'INGEST_BEARER_TOKEN="$(buildkite-agent secret get INGEST_BEARER_TOKEN)"'
    " && export INGEST_BEARER_TOKEN"
    ' && export HF_HOME="$(pwd)/.hf-cache" PATH="$(pwd)/.venv/bin:$HOME/.local/bin:$PATH"'
    " && ./lib/run.sh {path}"
)

# Where run.sh saves a beam_generate job's answers, from the step that ran it.
BEAM_ANSWERS_DOWNLOAD = (
    "buildkite-agent artifact download 'results/*/kvv-beam_generate/answers.jsonl'"
    " . --step {key}"
)

DEFAULT_TIMEOUT = 120
PROFILES_PATH = os.path.join(os.path.dirname(__file__), "..", "lib", "gpu_profiles.yaml")
DEFAULT_IMAGE_REPO = "vllm/vllm-openai"

GPU_EMOJI = {
    "H200": ":h200:",
    "B200": ":b200:",
    "A100": ":a100:",
    "MI355X": ":amd:",
    "MI300X": ":amd:",
}

ECR_PUBLIC_PREFIX = "public.ecr.aws/"
ECR_PULL_THROUGH_CACHE = (
    "936637512419.dkr.ecr.us-west-2.amazonaws.com/vllm-ci-pull-through-cache/"
)


def ecr_pull_through(image):
    """Rewrite public ECR URLs to the private pull-through cache."""
    if image.startswith(ECR_PUBLIC_PREFIX):
        return ECR_PULL_THROUGH_CACHE + image[len(ECR_PUBLIC_PREFIX):]
    return image


def route_ecr_image(image, profile):
    """Use the pull-through cache only on clusters configured for it."""
    if profile.get("ecr_pull_through_cache", True):
        return ecr_pull_through(image)
    return image


def is_truthy(value):
    return str(value or "").lower() in {"1", "true", "yes"}


def commit_from_image(image):
    """Extract a commit SHA from an image tag, if one is embedded."""
    _, sep, tag = image.rpartition(":")
    if not sep:
        return ""
    tag = tag.split("@", 1)[0]
    m = (re.match(r"nightly-([0-9a-f]{7,40})(?:[-_.].*)?$", tag, re.IGNORECASE)
         or re.search(r"(?:^|[-_.])([0-9a-f]{12,40})(?:$|[-_.])", tag, re.IGNORECASE))
    return m.group(1) if m else ""


def platform_of(profile):
    """The platform a profile runs, from the repo its images come from."""
    repo = (profile.get("image_repo") or "").strip() or DEFAULT_IMAGE_REPO
    return "ROCM" if "rocm" in repo.lower() else "CUDA"


def platform_image(profile):
    return (os.environ.get(f"VLLM_IMAGE_{platform_of(profile)}") or "").strip()


def pins_only_other_platforms(profile):
    """True when the build pins per-platform images, but not this platform's."""
    mine = f"VLLM_IMAGE_{platform_of(profile)}"
    return any(
        (os.environ.get(k) or "").strip()
        for k in ("VLLM_IMAGE_CUDA", "VLLM_IMAGE_ROCM")
        if k != mine
    )


def resolved_image(data, profile):
    """This workload's image, or "" if its platform has none in this build."""
    vllm = data.get("vllm") or {}
    override_image = (os.environ.get("VLLM_IMAGE") or "").strip()
    override_commit = (os.environ.get("VLLM_COMMIT") or "").strip()
    custom_repo = (profile.get("image_repo") or "").strip()
    repo = custom_repo or DEFAULT_IMAGE_REPO
    # A workload that sets pin_image: true keeps its own vllm.image even when
    # VLLM_IMAGE / VLLM_COMMIT or a platform pin are set: the model exists only
    # in that image, so the build's own image could not serve it at all.
    if vllm.get("pin_image") is True and vllm.get("image"):
        return vllm["image"]
    platform_pin = platform_image(profile)
    if platform_pin:
        return platform_pin
    # A build pinning images per platform names every platform it wants run, so
    # with no pin of ours and no VLLM_IMAGE to fall back on there is nothing
    # representative to benchmark: the caller skips this workload.
    if pins_only_other_platforms(profile) and not override_image:
        return ""
    # Don't use VLLM_IMAGE for AMD workloads unless it is a ROCm image.
    # A CUDA release image may embed a commit in its tag, but that must not
    # implicitly select an unrelated ROCm nightly for AMD jobs.
    if override_image:
        if not custom_repo or "rocm" in override_image.lower():
            return override_image
        if not override_commit:
            return vllm.get("image", f"{repo}:nightly")
    commit = override_commit
    if commit:
        return f"{repo}:nightly-{commit}"
    return vllm.get("image", f"{repo}:nightly")


def b200_k8s_plugin(image, num_gpus, profile=None, gpu=None):
    hf_home = profile["hf_home"]  # set per profile in lib/gpu_profiles.yaml
    # Keep in sync with ci-infra's b200_plugin_template and b200-isolated admission.
    return {
        "kubernetes": {
            "podSpec": {
                "runtimeClassName": "nvidia",
                "hostNetwork": False,
                "automountServiceAccountToken": False,
                "serviceAccountName": "b200-job",
                "securityContext": {"seccompProfile": {"type": "RuntimeDefault"}},
                "nodeSelector": {"vllm.ai/ci-pool": "b200-isolated"},
                "dnsPolicy": "ClusterFirst",
                "imagePullSecrets": [
                    {"name": "k8s-ecr-login-renew-docker-secret"},
                ],
                "containers": [
                    {
                        "image": image,
                        "resources": {"limits": {"nvidia.com/gpu": num_gpus}},
                        "securityContext": {
                            "allowPrivilegeEscalation": False,
                            "capabilities": {
                                "drop": ["ALL"],
                                "add": ["IPC_LOCK", "SYS_RESOURCE"],
                            },
                        },
                        "volumeMounts": [
                            {"name": "devshm", "mountPath": "/dev/shm"},
                            {"name": "raid", "mountPath": "/raid"},
                        ],
                        "env": [
                            {"name": "VLLM_USAGE_SOURCE", "value": "ci-test"},
                            {"name": "NCCL_CUMEM_HOST_ENABLE", "value": "0"},
                            # Isolated B200 pods run with hostNetwork=False, so pin
                            # NCCL/UCX to the node-local full-PKey IB HCA (mlx5_0).
                            {"name": "NCCL_IB_HCA", "value": "=mlx5_0"},
                            {"name": "UCX_NET_DEVICES", "value": "mlx5_0:1,eth0,lo"},
                            {"name": "HF_HOME", "value": hf_home},
                            {
                                "name": "HF_TOKEN",
                                "valueFrom": {
                                    "secretKeyRef": {
                                        "name": "hf-readonly-token",
                                        "key": "token",
                                        "optional": True,
                                    },
                                },
                            },
                        ],
                    },
                ],
                "volumes": [
                    {"name": "devshm", "emptyDir": {"medium": "Memory"}},
                    {"name": "raid", "emptyDir": {}},
                ],
            },
        },
    }


def hf_cache_volume(gpu, profile):
    """Resolve the Kubernetes volume backing the HF cache for a k8s plugin.

    The source is per-cluster, so it can be overridden by a ``{GPU}_HF_CACHE_VOLUME``
    env var (JSON, minus the ``name`` key) — the same override idiom as
    ``{GPU}_QUEUE`` — or set in the profile's ``hf_cache_volume``. It defaults to
    an ``emptyDir``: the cache is scoped to the pod, so it is reclaimed when the
    benchmark pod exits and can never accumulate on the node's disk. Clusters that
    want a warm, cross-run cache point this at their own PVC (or a real hostPath
    mount) via the override — the pod's ``HF_HOME`` mount path is unchanged either
    way, so only cross-run persistence differs.
    """
    override = (os.environ.get(f"{gpu.upper()}_HF_CACHE_VOLUME") or "").strip()
    if override:
        source = yaml.safe_load(override)
    else:
        source = profile.get("hf_cache_volume") or {"emptyDir": {}}
    return {"name": "hf-cache", **source}


def amd_k8s_plugin(image, num_gpus, profile=None, gpu=None):
    profile = profile or {}
    hf_home = profile.get("hf_home") or "/root/.cache/huggingface"
    return {
        "kubernetes": {
            "podSpecPatch": {
                "imagePullSecrets": [
                    {"name": "docker-config"},
                ],
                "containers": [
                    {
                        "name": "container-0",
                        "image": image,
                        "resources": {"limits": {"amd.com/gpu": num_gpus}},
                        "securityContext": {
                            "seccompProfile": {"type": "Unconfined"},
                            "capabilities": {"add": ["IPC_LOCK", "SYS_PTRACE"]},
                        },
                        "volumeMounts": [
                            {"name": "devshm", "mountPath": "/dev/shm"},
                            {"name": "hf-cache", "mountPath": hf_home},
                        ],
                        "env": [
                            {"name": "VLLM_USAGE_SOURCE", "value": "ci-test"},
                            {"name": "HF_HOME", "value": hf_home},
                            {
                                "name": "HF_TOKEN",
                                "valueFrom": {
                                    "secretKeyRef": {
                                        "name": "hf-token",
                                        "key": "TOKEN",
                                    },
                                },
                            },
                        ],
                    },
                ],
                "volumes": [
                    {"name": "devshm", "emptyDir": {"medium": "Memory"}},
                    hf_cache_volume(gpu, profile),
                ],
            },
        },
    }


K8S_PLUGINS = {
    "nvidia": b200_k8s_plugin,
    "amd": amd_k8s_plugin,
}


def load_profiles():
    with open(PROFILES_PATH) as f:
        return yaml.safe_load(f)


def load_workloads():
    workloads = []
    for path in sorted(glob.glob("workloads/*.yaml")):
        with open(path) as f:
            data = yaml.safe_load(f)
        workloads.append({"path": path, "data": data})
    return workloads


def queue_for_gpu(gpu, profile):
    override = (os.environ.get(f"{gpu.upper()}_QUEUE") or "").strip()
    return override or profile["queue"]


def make_step(path, data, profiles):
    name = data.get("name", os.path.basename(path).removesuffix(".yaml"))
    gpu = data.get("gpu")
    if not gpu:
        sys.exit(f"{path}: missing required 'gpu' field")
    profile = profiles.get(gpu)
    if not profile:
        sys.exit(f"{path}: unknown gpu {gpu!r} (expected one of {', '.join(profiles)})")
    queue = queue_for_gpu(gpu, profile)
    timeout = data.get("timeout_in_minutes", DEFAULT_TIMEOUT)
    emoji = GPU_EMOJI.get(gpu, ":buildkite:")
    bench_only = is_truthy(os.environ.get("BENCH_ONLY")) or is_truthy(
        data.get("bench_only")
    )
    has_bfcl = bool(data.get("bfcl"))
    if bench_only:
        setup_commands = BENCH_ONLY_SETUP_COMMANDS
    elif has_bfcl:
        # bfcl-eval pins numpy==1.26.4, and pyarrow 26 needs numpy>=2, so
        # lm_eval cannot be imported. datasets needs pyarrow>=24.
        setup_commands = [setup_command("'lm-eval[api]' pyyaml bfcl-eval soundfile 'pyarrow>=24,<26'")]
    else:
        setup_commands = FULL_SETUP_COMMANDS
    step = {
        "label": f"{emoji} {name}",
        "agents": {"queue": queue},
        "timeout_in_minutes": timeout,
        "commands": setup_commands + [RUN_TEMPLATE.format(path=path)],
        "artifact_paths": ["results/**/*"],
        "retry": data.get("retry", {"automatic": {"limit": 2}}),
    }
    image = resolved_image(data, profile)
    if not image:
        # Skipped, not dropped: a platform the build didn't pin an image for is
        # then visible in the build view instead of quietly missing from it.
        platform = platform_of(profile)
        step["skip"] = f"no {platform} image: set VLLM_IMAGE_{platform}"
    elif profile.get("server_runtime") == "native":
        kind = profile.get("k8s_plugin")
        if not kind:
            sys.exit(
                f"{path}: profile {gpu!r} sets server_runtime: native but no"
                f" k8s_plugin; set one explicitly (have {', '.join(K8S_PLUGINS)})"
            )
        builder = K8S_PLUGINS.get(kind)
        if builder is None:
            sys.exit(f"{path}: unknown k8s_plugin {kind!r} (have {', '.join(K8S_PLUGINS)})")
        step["plugins"] = [
            builder(
                route_ecr_image(image, profile), data.get("num_gpus", 1), profile, gpu
            )
        ]
    step_env = {
        k: os.environ[k]
        for k in ("VLLM_IMAGE", "VLLM_IMAGE_CUDA", "VLLM_IMAGE_ROCM",
                  "VLLM_COMMIT", "BENCH_ONLY", "NSYS_PROFILE",
                  "NSYS_MAX_ITERATIONS", "NSYS_DELAY_ITERATIONS")
        if os.environ.get(k)
    }
    if bench_only and "BENCH_ONLY" not in step_env:
        step_env["BENCH_ONLY"] = "1"
    if step_env:
        step["env"] = step_env
    return step


DEEPSWE_JOB = "deepswe"
# All of DeepSWE takes one node longer than a step may run (5 hours).
DEEPSWE_SHARDS = 3


def add_deepswe_docker(step, path, data, profiles):
    """Point a DeepSWE step at the profile's shared Docker daemon, the volume it
    shares with the job pod for Pier's bind mounts, and the pod's image pull
    credentials for the task images' Docker Hub mirror."""
    if step.get("skip"):
        return
    gpu = data["gpu"]
    profile = profiles[gpu]
    docker_host, shared_dir = profile.get("docker_host"), profile.get("docker_shared_dir")
    if not (docker_host and shared_dir):
        sys.exit(f"{path}: kvv job deepswe needs docker_host and docker_shared_dir on the {gpu} profile")
    plugins = step.get("plugins") or []
    patch = plugins[0]["kubernetes"].get("podSpecPatch") if plugins else None
    job = next((c for c in (patch or {}).get("containers") or [] if c.get("name") == "container-0"), None)
    if job is None:
        sys.exit(f"{path}: kvv job deepswe needs the container-0 job container (a Kubernetes plugin step)")
    job.setdefault("env", []).extend([
        {"name": "DOCKER_HOST", "value": docker_host},
        {"name": "DEEPSWE_SHARED_DIR", "value": shared_dir},
        {"name": "DEEPSWE_DOCKER_AUTH", "value": "/docker-hub-auth/config.json"},
    ])
    job.setdefault("volumeMounts", []).append(
        {"name": "docker-hub-auth", "mountPath": "/docker-hub-auth", "readOnly": True})
    patch.setdefault("volumes", []).append({"name": "docker-hub-auth", "secret": {
        "secretName": patch["imagePullSecrets"][0]["name"],
        "items": [{"key": ".dockerconfigjson", "path": "config.json"}]}})


def make_steps(path, data, profiles):
    """A workload's steps: one, or one per kvv step, which run.sh runs with
    KVV_STEP set to its name, so that each fits a CI pod's deadline. A deepswe
    step runs as DEEPSWE_SHARDS steps, with DEEPSWE_SHARD set."""
    step = make_step(path, data, profiles)
    kvv = (data.get("kvv") or {}).get("steps") or {}
    if len(kvv) < 2 and not any(DEEPSWE_JOB in jobs for jobs in kvv.values()):
        return [step]
    stem = os.path.basename(path).removesuffix(".yaml")
    gen = next((name for name, jobs in kvv.items() if "beam_generate" in jobs), None)
    steps = []
    for name, jobs, shard in ((n, j, i) for n, j in kvv.items()
                              for i in (range(1, DEEPSWE_SHARDS + 1) if DEEPSWE_JOB in j else [0])):
        s = copy.deepcopy(step)
        s.update(label=f"{s['label']}: {name}", key=f"{stem}-{name}")
        s["env"] = {**s.get("env", {}), "KVV_STEP": name}
        if shard:
            s.update(label=f"{s['label']} {shard}/{DEEPSWE_SHARDS}", key=f"{stem}-{name}-{shard}")
            s["env"]["DEEPSWE_SHARD"] = f"{shard}of{DEEPSWE_SHARDS}"
            add_deepswe_docker(s, path, data, profiles)
        if jobs == ["beam_judge"]:
            # Runs even if beam_generate's step failed. That step fails when
            # any request failed all retries, but run_eval.sh still exits 0
            # and the answers are saved; the judge scores those requests 0.
            # If run_eval.sh itself failed, no answers are saved and this
            # step fails too.
            if gen is None:
                sys.exit(f"{path}: kvv job beam_judge has no beam_generate step")
            s["depends_on"] = [{"step": f"{stem}-{gen}", "allow_failure": True}]
            s["commands"].insert(-1, BEAM_ANSWERS_DOWNLOAD.format(key=f"{stem}-{gen}"))
        steps.append(s)
    return steps


def select_workloads(workloads):
    raw = (os.environ.get("WORKLOADS") or "").strip()
    if raw:
        # Accept comma- or newline-separated. Each entry is a workload path
        # (e.g. workloads/qwen3_5_h200.yaml) or a bare name (qwen3_5_h200).
        entries = [e.strip() for e in raw.replace(",", "\n").split("\n") if e.strip()]
        by_path = {w["path"]: w for w in workloads}
        by_stem = {os.path.basename(w["path"]).removesuffix(".yaml"): w for w in workloads}
        selected = []
        for e in entries:
            if e in by_path:
                selected.append(by_path[e])
            elif e in by_stem:
                selected.append(by_stem[e])
            elif (f"workloads/{e}.yaml") in by_path:
                selected.append(by_path[f"workloads/{e}.yaml"])
            else:
                sys.exit(f"WORKLOADS entry {e!r} did not match any file in workloads/")
        return selected
    return [w for w in workloads if w["data"].get("nightly") is True]


def images_by_platform(selected, profiles):
   # The image each platform resolved to, and how many workloads it covers.
    counts = {}
    for w in selected:
        profile = profiles[w["data"]["gpu"]]
        key = (platform_of(profile), resolved_image(w["data"], profile))
        counts[key] = counts.get(key, 0) + 1
    return counts


def report_images(selected, profiles):
    # Log the image per platform
    for (platform, image), n in sorted(images_by_platform(selected, profiles).items()):
        what = image or f"skipped, set VLLM_IMAGE_{platform}"
        print(f"{platform}: {what} ({n} workload{'s' if n != 1 else ''})",
              file=sys.stderr)


def main():
    profiles = load_profiles()
    workloads = load_workloads()
    if not workloads:
        sys.exit("no workload files found in workloads/")
    selected = select_workloads(workloads)
    if not selected:
        sys.exit(
            "no workloads to run: WORKLOADS env var not set and no workload"
            " has `nightly: true`"
        )
    steps = [s for w in selected for s in make_steps(w["path"], w["data"], profiles)]
    if os.environ.get("RELEASE_DIAGNOSTIC") == "1":
        allowed = {
            "workloads/minimax_m3_h200.yaml",
            "workloads/nemotron_3_super_5_h200.yaml",
            "workloads/minimax_m3_1_flash_mi355x.yaml",
        }
        if not is_truthy(os.environ.get("BENCH_ONLY")) or any(
            w["path"] not in allowed for w in selected
        ):
            sys.exit("Select a diagnostic workload with BENCH_ONLY=1")
        if len(steps) != len(selected):
            sys.exit("Expected one diagnostic step per workload")
        for step, w in zip(steps, selected):
            step["env"]["RELEASE_DIAGNOSTIC"] = "1"
            step["retry"] = None
            if w["data"]["gpu"] == "H200":
                step["env"]["RELEASE_COMPARE"] = "1"
                step["timeout_in_minutes"] = 240
    report_images(selected, profiles)
    print(yaml.dump({"steps": steps}, default_flow_style=False, sort_keys=False))


if __name__ == "__main__":
    main()
