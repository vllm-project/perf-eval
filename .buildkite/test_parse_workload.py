import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "parse_workload", ROOT / "lib" / "parse_workload.py"
)
assert SPEC and SPEC.loader
parse_workload = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(parse_workload)

IMAGE_VARS = ("VLLM_IMAGE", "VLLM_IMAGE_CUDA", "VLLM_IMAGE_ROCM", "VLLM_COMMIT")


@pytest.fixture(autouse=True)
def build_env(monkeypatch):
    """Resolve images from what the test sets, not what the build's env pins."""
    for var in (*IMAGE_VARS, "KVV_STEP"):
        monkeypatch.delenv(var, raising=False)


def write_workload(tmp_path: Path, startup_timeout_s: object, **extra) -> Path:
    (tmp_path / "lib").mkdir()
    (tmp_path / "workloads").mkdir()
    (tmp_path / "lib" / "gpu_profiles.yaml").write_text(yaml.safe_dump({"H200": {}}))
    workload = tmp_path / "workloads" / "workload.yaml"
    workload.write_text(
        yaml.safe_dump(
            {
                **extra,
                "name": "test",
                "gpu": "H200",
                "vllm": {
                    "model": "test/model",
                    "startup_timeout_s": startup_timeout_s,
                },
                "vllm_bench": {
                    "configs": [
                        {
                            "name": "smoke",
                            "input_len": 1,
                            "output_len": 1,
                            "num_prompts": 1,
                            "max_concurrency": 1,
                        }
                    ]
                },
            }
        )
    )
    return workload


def test_emits_server_startup_timeout(tmp_path, capsys):
    parse_workload.main(str(write_workload(tmp_path, 7200)))

    assert "WORKLOAD_SERVER_STARTUP_TIMEOUT=7200" in capsys.readouterr().out


def test_kvv_judge_is_served_as_kimi_k2_6_with_profile_defaults(tmp_path, capsys):
    """The judge replaces the server: the profile's defaults apply to it, the
    served model's own env does not."""
    kvv = {
        "ref": "7b938c38bbd89c2404a9ed5e7cb40da8079206b4",
        "steps": {"beam": ["beam_generate", "beam_judge"]},
        "judge": {"model": "org/judge", "serve_args": "-tp 8", "env": {"JUDGE": 1}},
    }
    workload = write_workload(tmp_path, 7200, kvv=kvv)
    data = yaml.safe_load(workload.read_text())
    data["vllm"]["env"] = {"SERVED": 1}
    workload.write_text(yaml.safe_dump(data))
    (tmp_path / "lib" / "gpu_profiles.yaml").write_text(yaml.safe_dump({"H200": {
        "env": {"PROFILE": 1},
        "hf_home": "/hf",
        "default_serve_args": {"--load-format": "fastsafetensors"},
    }}))

    parse_workload.main(str(workload))
    out = capsys.readouterr().out

    assert "WORKLOAD_KVV_JUDGE_MODEL=org/judge\n" in out
    assert "WORKLOAD_KVV_JUDGE_NAME=kimi-k2.6\n" in out
    assert ("WORKLOAD_KVV_JUDGE_SERVE_ARGS='--served-model-name kimi-k2.6 -tp 8 "
            "--load-format fastsafetensors'\n") in out
    assert "WORKLOAD_KVV_JUDGE_ENV='PROFILE=1\nJUDGE=1\nHF_HOME=/hf'\n" in out
    assert "WORKLOAD_ENV='PROFILE=1\nSERVED=1\nHF_HOME=/hf'\n" in out


def test_no_kvv_judge_without_beam_judge(tmp_path, capsys):
    kvv = {"ref": "7b938c38bbd89c2404a9ed5e7cb40da8079206b4", "steps": {"verify": ["verify_parameters"]}}
    parse_workload.main(str(write_workload(tmp_path, 7200, kvv=kvv)))
    out = capsys.readouterr().out

    for name in ("MODEL", "NAME", "SERVE_ARGS", "ENV"):
        assert f"WORKLOAD_KVV_JUDGE_{name}=''\n" in out


KVV_REF = "7b938c38bbd89c2404a9ed5e7cb40da8079206b4"


def write_kvv_steps(tmp_path, **extra):
    (tmp_path / "lib").mkdir()
    (tmp_path / "workloads").mkdir()
    (tmp_path / "lib" / "gpu_profiles.yaml").write_text(yaml.safe_dump({"H200": {}}))
    workload = tmp_path / "workloads" / "workload.yaml"
    workload.write_text(yaml.safe_dump({
        "name": "test", "gpu": "H200", "vllm": {"model": "test/model"},
        "kvv": {"ref": KVV_REF, "judge": {"model": "org/judge"},
                "steps": {"verify": ["verify_parameters", "verify_k3_features"],
                          "generate": ["beam_generate"], "judge": ["beam_judge"]}},
        **extra,
    }, sort_keys=False))
    return str(workload)


@pytest.mark.parametrize(
    ("step", "jobs"),
    [
        (None, "'verify_parameters verify_k3_features beam_generate beam_judge'"),
        ("verify", "'verify_parameters verify_k3_features'"),
        ("judge", "beam_judge"),
    ],
)
def test_kvv_step_runs_its_jobs(tmp_path, monkeypatch, capsys, step, jobs):
    """generate_pipeline.py runs each kvv step with KVV_STEP set to its name;
    without it, the jobs all run in order."""
    if step is not None:
        monkeypatch.setenv("KVV_STEP", step)
    parse_workload.main(write_kvv_steps(tmp_path))

    assert f"WORKLOAD_KVV_JOBS={jobs}\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("step", "extra", "match"),
    [
        ("missing", {}, "KVV_STEP=missing"),
        (None, {"vllm_bench": {"configs": [{"name": "smoke", "input_len": 1, "output_len": 1,
                                            "num_prompts": 1, "max_concurrency": 1}]}},
         "several kvv steps"),
    ],
)
def test_rejects_kvv_step_mismatch(tmp_path, monkeypatch, step, extra, match):
    if step is not None:
        monkeypatch.setenv("KVV_STEP", step)
    with pytest.raises(SystemExit, match=match):
        parse_workload.main(write_kvv_steps(tmp_path, **extra))


@pytest.mark.parametrize("value", [0, -1, True, "7200"])
def test_rejects_invalid_server_startup_timeout(tmp_path, value):
    with pytest.raises(SystemExit, match="must be a positive integer"):
        parse_workload.main(str(write_workload(tmp_path, value)))


def test_cuda_release_image_does_not_select_rocm_commit(monkeypatch):
    """A CUDA release image embeds a commit, but AMD has no build of it: fall
    back to the ROCm nightly rather than a same-commit image that never existed.
    """
    monkeypatch.setenv(
        "VLLM_IMAGE", "public.ecr.aws/example/release:abc123def456-x86_64"
    )

    image, commit = parse_workload.resolve_image(
        {}, {"image_repo": "vllm/vllm-openai-rocm"}
    )

    assert image == "vllm/vllm-openai-rocm:nightly"
    assert commit == ""


@pytest.mark.parametrize(
    ("profile", "env", "expected"),
    [
        ({"nsys": True}, None, True),
        ({}, None, False),
        ({"nsys": True}, "0", False),
        ({}, "1", True),
        ({"nsys": True, "image_repo": "vllm/vllm-openai-rocm"}, "1", False),
    ],
)
def test_nsys_follows_profile_with_build_override(monkeypatch, profile, env, expected):
    if env is None:
        monkeypatch.delenv("NSYS_PROFILE", raising=False)
    else:
        monkeypatch.setenv("NSYS_PROFILE", env)

    assert parse_workload.nsys_enabled(profile) is expected


FASTSAFETENSORS = {"--load-format": "fastsafetensors"}


@pytest.mark.parametrize(
    ("serve_args", "defaults", "expected"),
    [
        ("--tensor-parallel-size 8", FASTSAFETENSORS,
         "--tensor-parallel-size 8 --load-format fastsafetensors"),
        ("--load-format auto", FASTSAFETENSORS, "--load-format auto"),
        ("--load-format=dummy", FASTSAFETENSORS, "--load-format=dummy"),
        ("", {"--enforce-eager": True}, "--enforce-eager"),
        ("--max-num-seqs 8", None, "--max-num-seqs 8"),
    ],
)
def test_default_serve_args_apply_unless_the_workload_sets_them(
    serve_args, defaults, expected
):
    assert parse_workload.apply_default_serve_args(serve_args, defaults) == expected
