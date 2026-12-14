#!/usr/bin/env python3
"""Stdlib-only regression tests for generate_pipeline.py.

Run with ``python3 .buildkite/test_generate_pipeline.py`` (needs only pyyaml,
which the pipeline already installs). No pytest / GPU / network required.

Guards the HF-cache volume behaviour: the AMD k8s plugin must NOT emit a
root-disk hostPath by default (that leaked model caches onto node root disks),
and the volume source must be overridable per-cluster. Also guards the
per-platform image pins, which have to reach the platform they name and only
that one.
"""

import contextlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "generate_pipeline", os.path.join(HERE, "generate_pipeline.py")
)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


IMAGE_VARS = ("VLLM_IMAGE", "VLLM_IMAGE_CUDA", "VLLM_IMAGE_ROCM", "VLLM_COMMIT")

CUDA = {"queue": "H200"}
ROCM = {"queue": "mi355_perf_eval", "image_repo": "vllm/vllm-openai-rocm"}


@contextlib.contextmanager
def build_env(**pins):
    """Run a test with exactly `pins` set, so the host env can't leak in."""
    saved = {k: os.environ.pop(k, None) for k in IMAGE_VARS}
    os.environ.update(pins)
    try:
        yield
    finally:
        for k in IMAGE_VARS:
            os.environ.pop(k, None)
        os.environ.update({k: v for k, v in saved.items() if v is not None})


def _amd_volumes(profile, gpu="MI300X"):
    plugin = g.amd_k8s_plugin("img", 8, profile, gpu)
    patch = plugin["kubernetes"]["podSpecPatch"]
    vols = {v["name"]: v for v in patch["volumes"]}
    return patch, vols


def test_default_hf_cache_is_emptydir_not_hostpath():
    """Default (no override, no profile field) must be an emptyDir, never a
    hostPath — a hostPath on an unmounted node path is what filled root disks."""
    _, vols = _amd_volumes({})
    hf = vols["hf-cache"]
    assert "emptyDir" in hf, f"expected emptyDir default, got {hf}"
    assert "hostPath" not in hf, f"default must not be a hostPath: {hf}"


def test_hf_home_mount_matches_env():
    """Whatever the volume source, the mount path and HF_HOME must agree so vLLM
    finds its cache at the advertised location."""
    patch, vols = _amd_volumes({"hf_home": "/root/.cache/huggingface"})
    c = patch["containers"][0]
    mount = next(m for m in c["volumeMounts"] if m["name"] == "hf-cache")
    hf_home = next(e for e in c["env"] if e["name"] == "HF_HOME")
    assert mount["mountPath"] == hf_home["value"] == "/root/.cache/huggingface"


def test_profile_field_overrides_source():
    """A profile-level hf_cache_volume sets the source but keeps the volume name."""
    pvc = {"persistentVolumeClaim": {"claimName": "hf-cache-pvc"}}
    _, vols = _amd_volumes({"hf_cache_volume": pvc})
    assert vols["hf-cache"] == {"name": "hf-cache", **pvc}


def test_env_override_wins_over_profile_and_default():
    """{GPU}_HF_CACHE_VOLUME (per-cluster) overrides the profile and default."""
    key = "MI355X_HF_CACHE_VOLUME"
    prev = os.environ.get(key)
    os.environ[key] = '{"persistentVolumeClaim":{"claimName":"buildkite-hf-cache"}}'
    try:
        _, vols = _amd_volumes(
            {"hf_cache_volume": {"emptyDir": {}}}, gpu="MI355X"
        )
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev
    assert vols["hf-cache"] == {
        "name": "hf-cache",
        "persistentVolumeClaim": {"claimName": "buildkite-hf-cache"},
    }


def test_env_override_is_scoped_per_gpu():
    """An override for one GPU key must not leak into another GPU's volume."""
    key = "MI300X_HF_CACHE_VOLUME"
    prev = os.environ.get(key)
    os.environ[key] = '{"persistentVolumeClaim":{"claimName":"only-mi300"}}'
    try:
        _, vols = _amd_volumes({}, gpu="MI355X")
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev
    assert "emptyDir" in vols["hf-cache"], vols["hf-cache"]


def test_shipped_amd_profiles_have_no_rootdisk_hostpath():
    """The committed MI300X/MI355X profiles must not reintroduce an hf_home under
    /mnt/shared (the concrete path that leaked onto root disks)."""
    profiles = g.load_profiles()
    for gpu in ("MI300X", "MI355X"):
        hf_home = (profiles.get(gpu) or {}).get("hf_home") or ""
        assert not hf_home.startswith("/mnt/shared"), (
            f"{gpu} hf_home={hf_home!r} would land on the node root disk"
        )


def test_b200_cache_is_on_raid_not_root_disk():
    """The shipped B200 profile keeps the HF cache on /raid and mounts nothing
    under /mnt/shared, which is a plain directory on the B200 nodes' root disk."""
    profile = g.load_profiles()["B200"]
    spec = g.b200_k8s_plugin("img", 8, profile, "B200")["kubernetes"]["podSpec"]
    c = spec["containers"][0]
    hf_home = next(e["value"] for e in c["env"] if e["name"] == "HF_HOME")
    assert hf_home == profile["hf_home"] == "/raid/hf_cache", hf_home
    paths = [m["mountPath"] for m in c["volumeMounts"]]
    paths += [v["hostPath"]["path"] for v in spec["volumes"] if "hostPath" in v]
    assert not any(p.startswith("/mnt/shared") for p in paths), paths
    moved = g.b200_k8s_plugin("img", 8, {"hf_home": "/raid/other"}, "B200")
    env = moved["kubernetes"]["podSpec"]["containers"][0]["env"]
    assert {"name": "HF_HOME", "value": "/raid/other"} in env, env


def test_b200_k8s_plugin_matches_isolated_admission_contract():
    """b200-k8s enforces b200-isolated admission: no hostNetwork/hostPath,
    dedicated b200-job SA without token mount, RuntimeDefault seccomp, dropped
    capabilities, mlx5_0 IB pinning, and optional hf-readonly-token."""
    profile = g.load_profiles()["B200"]
    pod = g.b200_k8s_plugin("img", 8, profile, "B200")["kubernetes"]["podSpec"]
    assert pod["runtimeClassName"] == "nvidia"
    assert pod["hostNetwork"] is False
    assert pod["dnsPolicy"] == "ClusterFirst"
    assert pod["automountServiceAccountToken"] is False
    assert pod["serviceAccountName"] == "b200-job"
    assert pod["nodeSelector"] == {"vllm.ai/ci-pool": "b200-isolated"}
    assert pod["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    assert all("emptyDir" in v and "hostPath" not in v for v in pod["volumes"]), pod["volumes"]
    c = pod["containers"][0]
    assert c["securityContext"]["allowPrivilegeEscalation"] is False
    assert c["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert c["securityContext"]["capabilities"]["add"] == ["IPC_LOCK", "SYS_RESOURCE"]
    env_by_name = {e["name"]: e for e in c["env"]}
    assert env_by_name["NCCL_IB_HCA"]["value"] == "=mlx5_0"
    assert env_by_name["UCX_NET_DEVICES"]["value"] == "mlx5_0:1,eth0,lo"
    assert env_by_name["HF_TOKEN"] == {
        "name": "HF_TOKEN",
        "valueFrom": {
            "secretKeyRef": {
                "name": "hf-readonly-token",
                "key": "token",
                "optional": True,
            },
        },
    }


def test_nvidia_plugin_profiles_set_hf_home():
    """b200_k8s_plugin reads hf_home from the profile with no default, so every
    shipped profile that uses it must set one."""
    for gpu, profile in g.load_profiles().items():
        if profile.get("k8s_plugin") == "nvidia":
            assert profile.get("hf_home"), f"{gpu} uses k8s_plugin nvidia but sets no hf_home"


def test_platform_pins_reach_their_own_platform():
    """The release-candidate case: two images that share nothing in their names,
    each reaching only the workloads of its platform."""
    with build_env(
        VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2",
        VLLM_IMAGE_ROCM="other.registry/amd-vllm:rc2-final",
        VLLM_COMMIT="abc1234def5678",
    ):
        assert g.resolved_image({}, CUDA) == "myrepo/vllm:v0.12.0rc2"
        assert g.resolved_image({}, ROCM) == "other.registry/amd-vllm:rc2-final"


def test_platform_pin_wins_over_other_selection():
    """A platform pin overrides VLLM_IMAGE, VLLM_COMMIT and the workload's own
    image — it is the one thing that knows what that platform should run."""
    with build_env(
        VLLM_IMAGE="vllm/vllm-openai:nightly-abc1234",
        VLLM_IMAGE_ROCM="myrepo/rocm:pin",
        VLLM_COMMIT="abc1234",
    ):
        data = {"vllm": {"image": "vllm/vllm-openai-rocm:some-pin"}}
        assert g.resolved_image(data, ROCM) == "myrepo/rocm:pin"


def test_platform_without_a_pin_is_skipped():
    """A build that pins one platform and not the other has nothing to run on
    the other: skip it rather than benchmark an image the build didn't name."""
    with build_env(VLLM_IMAGE_ROCM="myrepo/rocm:pin", VLLM_COMMIT="abc1234def5678"):
        assert g.resolved_image({}, CUDA) == ""
        step = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "H200"}, g.load_profiles()
        )
    assert step["skip"] == "no CUDA image: set VLLM_IMAGE_CUDA"
    assert len(step["skip"]) <= 70, "Buildkite caps skip reasons at 70 chars"
    assert "plugins" not in step, "a skipped step must not name an image to pull"


def test_generic_image_covers_the_platform_without_a_pin():
    """VLLM_IMAGE is the fallback that keeps the unpinned platform running — for
    AMD, via the ROCm nightly of the same commit, as it does without any pins."""
    with build_env(
        VLLM_IMAGE="vllm/vllm-openai:nightly-abc1234def5678",
        VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2",
        VLLM_COMMIT="abc1234def5678",
    ):
        assert g.resolved_image({}, ROCM) == (
            "vllm/vllm-openai-rocm:nightly-abc1234def5678"
        )


def test_no_pins_still_runs_every_platform():
    """The nightly build sets no per-platform pins, and nothing about it changes."""
    with build_env(
        VLLM_IMAGE="vllm/vllm-openai:nightly-abc1234def5678",
        VLLM_COMMIT="abc1234def5678",
    ):
        assert g.resolved_image({}, CUDA) == "vllm/vllm-openai:nightly-abc1234def5678"
        assert g.resolved_image({}, ROCM) == (
            "vllm/vllm-openai-rocm:nightly-abc1234def5678"
        )


def test_platform_pins_are_passed_to_the_step():
    """The job re-resolves the image, so it needs to see the pins the generator
    saw."""
    with build_env(VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2"):
        step = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "H200"}, g.load_profiles()
        )
    assert step["env"]["VLLM_IMAGE_CUDA"] == "myrepo/vllm:v0.12.0rc2"


def test_summary_names_the_image_of_every_platform():
    """The generate-steps log has to name both platforms, including the one that
    resolved to nothing — that is the case someone needs to notice."""
    profiles = {"H200": CUDA, "MI355X": ROCM}
    selected = [
        {"path": "workloads/a.yaml", "data": {"name": "a", "gpu": "H200"}},
        {"path": "workloads/b.yaml", "data": {"name": "b", "gpu": "MI355X"}},
        {"path": "workloads/c.yaml", "data": {"name": "c", "gpu": "MI355X"}},
    ]
    with build_env(VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2"):
        counts = g.images_by_platform(selected, profiles)
    assert counts == {("CUDA", "myrepo/vllm:v0.12.0rc2"): 1, ("ROCM", ""): 2}


def _pod_image(step):
    """The image the k8s plugin tells the pod to pull, either podSpec shape."""
    k8s = step["plugins"][0]["kubernetes"]
    spec = k8s.get("podSpec") or k8s["podSpecPatch"]
    return spec["containers"][0]["image"]


def test_amd_pod_pulls_public_ecr_directly():
    """AMD clusters hold no credentials for the pull-through cache, so their
    image must reach the pod as the public ECR ref, unrewritten."""
    ecr = "public.ecr.aws/q9t5s3a7/vllm-release-repo:abc1234def5678-rocm"
    with build_env(VLLM_IMAGE_ROCM=ecr):
        step = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "MI355X"}, g.load_profiles()
        )
    assert _pod_image(step) == ecr


def test_nvidia_pod_pulls_through_the_cache():
    """NVIDIA clusters renew credentials for the cache, and still use it."""
    ecr = "public.ecr.aws/q9t5s3a7/vllm-release-repo:abc1234def5678-x86_64"
    with build_env(VLLM_IMAGE_CUDA=ecr):
        step = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "B200"}, g.load_profiles()
        )
    assert _pod_image(step) == (
        g.ECR_PULL_THROUGH_CACHE + "q9t5s3a7/vllm-release-repo:abc1234def5678-x86_64"
    )


def test_non_ecr_images_are_never_rewritten():
    """A Docker Hub ref has no cache equivalent; both platforms take it as-is."""
    with build_env(
        VLLM_IMAGE_CUDA="vllm/vllm-openai:nightly-abc1234def5678",
        VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly-abc1234def5678",
    ):
        profiles = g.load_profiles()
        b200 = g.make_step("workloads/t.yaml", {"name": "t", "gpu": "B200"}, profiles)
        mi355x = g.make_step("workloads/t.yaml", {"name": "t", "gpu": "MI355X"}, profiles)
    assert _pod_image(b200) == "vllm/vllm-openai:nightly-abc1234def5678"
    assert _pod_image(mi355x) == "vllm/vllm-openai-rocm:nightly-abc1234def5678"


def test_pin_image_outranks_a_platform_pin():
    """`pin_image` means the model runs nowhere else, so it beats a platform pin
    and keeps its workload out of the skip path the pins would otherwise trigger.
    """
    data = {"name": "t", "gpu": "MI355X",
            "vllm": {"image": "myrepo/only-here:v1", "pin_image": True}}
    with build_env(VLLM_IMAGE_ROCM="other.registry/amd-vllm:rc2-final"):
        assert g.resolved_image(data, ROCM) == "myrepo/only-here:v1"
    with build_env(VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2"):
        step = g.make_step("workloads/t.yaml", data, g.load_profiles())
    assert "skip" not in step, "a pinned workload needs no image from the build"
    assert _pod_image(step) == "myrepo/only-here:v1"


def test_run_command_fetches_ingest_token_before_workload():
    command = g.RUN_TEMPLATE.format(path="workloads/example.yaml")
    get_secret = "buildkite-agent secret get INGEST_BEARER_TOKEN"
    assert get_secret in command
    assert command.index(get_secret) < command.index("./lib/run.sh")


def test_shipped_amd_profiles_pull_public_ecr_directly():
    image = "public.ecr.aws/example/release:rocm"
    profiles = g.load_profiles()
    for gpu in ("MI300X", "MI355X"):
        assert g.route_ecr_image(image, profiles[gpu]) == image


def test_ecr_pull_through_remains_default():
    image = "public.ecr.aws/example/release:cuda"
    assert g.route_ecr_image(image, {}) == (
        f"{g.ECR_PULL_THROUGH_CACHE}example/release:cuda"
    )


def test_cuda_release_image_does_not_select_rocm_commit():
    """A CUDA release image embeds a commit, but AMD has no build of it: fall
    back to the ROCm nightly rather than a same-commit image that never existed.
    """
    with build_env(VLLM_IMAGE="public.ecr.aws/example/release:abc123def456-x86_64"):
        assert g.resolved_image({}, ROCM) == "vllm/vllm-openai-rocm:nightly"


def test_step_has_automatic_retry_by_default():
    """Every step gets automatic retry with limit 2 unless the workload overrides it."""
    step = g.make_step(
        "workloads/test.yaml", {"name": "t", "gpu": "H200"}, g.load_profiles()
    )
    assert step["retry"] == {"automatic": {"limit": 2}}


def test_step_retry_is_configurable_per_workload():
    """A workload can override the retry policy, e.g. to disable it or change the limit."""
    step = g.make_step(
        "workloads/test.yaml",
        {"name": "t", "gpu": "H200", "retry": {"automatic": {"limit": 3}}},
        g.load_profiles(),
    )
    assert step["retry"] == {"automatic": {"limit": 3}}


def test_step_retry_can_be_disabled():
    """A workload can disable retry entirely by setting it to None or False."""
    step = g.make_step(
        "workloads/test.yaml",
        {"name": "t", "gpu": "H200", "retry": None},
        g.load_profiles(),
    )
    assert step["retry"] is None


def test_kvv_steps():
    """One kvv step is the workload's step; several are a step each, run with
    KVV_STEP set, and a beam_judge step downloads beam_generate's answers."""
    def make(steps):
        data = {"name": "k", "gpu": "MI355X", "kvv": {"steps": steps}}
        with build_env():
            return g.make_steps("workloads/k.yaml", data, g.load_profiles())

    (one,) = make({"all": ["ocrbench_thinking_effort:max", "beam_generate", "beam_judge"]})
    assert "key" not in one and "KVV_STEP" not in one.get("env", {})
    ocr, gen, judge = make({"ocr": ["ocrbench_thinking_effort:max"], "gen": ["beam_generate"],
                            "judge": ["beam_judge"]})
    assert [(s["key"], s["env"]["KVV_STEP"]) for s in (ocr, gen, judge)] == [
        ("k-ocr", "ocr"), ("k-gen", "gen"), ("k-judge", "judge")]
    assert "depends_on" not in gen and gen["commands"] == ocr["commands"]
    assert judge["depends_on"] == [{"step": "k-gen", "allow_failure": True}]
    assert judge["commands"] == [*gen["commands"][:-1],
                                 g.BEAM_ANSWERS_DOWNLOAD.format(key="k-gen"), gen["commands"][-1]]


def _k8s(step):
    return step["plugins"][0]["kubernetes"]


def _job_env(step):
    return {e["name"]: e for e in _k8s(step)["podSpecPatch"]["containers"][0]["env"]}


def _kvv_steps(steps, profiles=None, gpu="MI355X", **pins):
    data = {"name": "k", "gpu": gpu, "num_gpus": 8, "kvv": {"steps": steps}}
    with build_env(**pins):
        return g.make_steps("workloads/k.yaml", data, profiles or g.load_profiles())


def test_deepswe_step_points_at_the_shared_docker_daemon():
    ocr, deepswe = _kvv_steps({"ocr": ["ocrbench_thinking_effort:max"], "deepswe": ["deepswe"]})
    profile = g.load_profiles()["MI355X"]
    env = _job_env(deepswe)
    assert env["DOCKER_HOST"]["value"] == profile["docker_host"]
    assert env["DOCKER_HOST"]["value"].startswith("tcp://")
    assert env["DEEPSWE_SHARED_DIR"]["value"] == profile["docker_shared_dir"]
    assert not _job_env(ocr).keys() & {"DOCKER_HOST", "DEEPSWE_SHARED_DIR"}
    (one,) = _kvv_steps({"all": ["ocrbench_thinking_effort:max", "deepswe"]})
    assert "DOCKER_HOST" in _job_env(one)
    shards = _kvv_steps({f"d{i}": [f"deepswe_{i}of3"] for i in (1, 2, 3)})
    assert all("DOCKER_HOST" in _job_env(s) for s in shards)


def test_deepswe_step_adds_no_sidecar_privilege_or_user_namespace():
    """The daemon is a separate pod; the GPU pod stays as it is for every workload."""
    (plain,) = _kvv_steps({"ocr": ["ocrbench_thinking_effort:max"]})
    (step,) = _kvv_steps({"deepswe": ["deepswe"]})
    plain, k8s = _k8s(plain), _k8s(step)
    assert "sidecars" not in k8s
    spec = k8s["podSpecPatch"]
    assert "hostUsers" not in spec
    assert spec["containers"][0]["resources"]["limits"]["amd.com/gpu"] == 8
    assert spec["volumes"] == plain["podSpecPatch"]["volumes"]
    assert spec["containers"][0]["volumeMounts"] == plain["podSpecPatch"]["containers"][0]["volumeMounts"]
    for c in spec["containers"]:
        context = c.get("securityContext", {})
        assert not context.get("privileged")
        assert "procMount" not in context


def test_only_the_deepswe_step_gets_docker_settings():
    """kimi_k3_1_pro_kvv-mi355x's deepswe step gets them; no other step does."""
    profiles = g.load_profiles()
    found = False
    with build_env():
        for workload in g.load_workloads():
            kvv = (workload["data"].get("kvv") or {}).get("steps") or {}
            for step in g.make_steps(workload["path"], workload["data"], profiles):
                plugins = step.get("plugins") or [{}]
                containers = plugins[0].get("kubernetes", {}).get("podSpecPatch", {}).get("containers", [])
                names = {e["name"] for c in containers for e in c.get("env", [])}
                kvv_step = step.get("env", {}).get("KVV_STEP")
                jobs = kvv[kvv_step] if kvv_step else [j for js in kvv.values() for j in js]
                if any(job.startswith("deepswe") for job in jobs):
                    assert "DOCKER_HOST" in names
                    found = True
                else:
                    assert not names & {"DOCKER_HOST", "DEEPSWE_SHARED_DIR"}, step["label"]
    assert found


def test_deepswe_needs_a_docker_host_and_shared_dir_on_the_profile():
    for key in ("docker_host", "docker_shared_dir"):
        profiles = g.load_profiles()
        del profiles["MI355X"][key]
        try:
            _kvv_steps({"deepswe": ["deepswe"]}, profiles)
        except SystemExit as e:
            assert key in str(e)
            continue
        raise AssertionError(f"expected SystemExit without {key}")


def test_deepswe_is_rejected_on_a_profile_with_no_daemon():
    try:
        _kvv_steps({"deepswe": ["deepswe"]}, gpu="H200")
    except SystemExit as e:
        assert "docker_host" in str(e)
        return
    raise AssertionError("expected SystemExit")


def test_docker_settings_on_a_skipped_step_are_not_attached():
    (step,) = _kvv_steps({"deepswe": ["deepswe"]}, VLLM_IMAGE_CUDA="myrepo/vllm:pin")
    assert step["skip"].startswith("no ROCM")
    assert "plugins" not in step


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (AssertionError, SystemExit) as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
