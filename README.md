# perf-eval

Run accuracy + perf workloads against vLLM, defined by small YAML recipes in `workloads/`.

Each recipe is one `(model, hardware, set of tasks)` combination. The Buildkite pipeline picks recipes up automatically — to ship a new run, you write a YAML file, push it, and trigger a build.

## Repo layout

```
workloads/        one YAML per (model, hardware) recipe
lib/              orchestrator (run.sh), helpers, GPU profiles
lm_eval_tasks/    local lm-eval task configs (passed as --include_path)
.buildkite/       pipeline bootstrap, step generator, and its tests
CLAUDE.md         agent conventions and detailed Buildkite workflow
```

## How to use this repo

### Add a new recipe

1. Copy an existing workload that targets the same GPU — e.g. `workloads/qwen3_5_h200.yaml` for H200 or `workloads/minimax_m3_b200.yaml` for B200.
2. Name the file `<model>_<hardware>.yaml`. Keep hardware variants in separate files.
3. Edit the fields to match your model and tasks. Set `nightly: true` if it should run in the nightly schedule; leave it off for opt-in recipes.
4. Open a PR. The pipeline auto-discovers `workloads/*.yaml` — no Buildkite YAML edits needed.

B200 workloads run in a single Kubernetes pod. `num_gpus` controls the pod's
GPU allocation; use at most 8 GPUs to keep the workload on one B200 node.

### Recipe schema

A recipe has top-level metadata plus up to four eval blocks:

- **`vllm:`** — *how the server runs.* Defines what model to serve and how (`model`, `serve_args`, optional image/env overrides). Required.
- **`lm_eval:`** — *what accuracy to measure.* Lists lm-evaluation-harness tasks to run against the live server (e.g. `gsm8k`, `aime25`). Each task's score is saved under `results/<name>/<task-name>/`. Optional.
- **`vllm_bench:`** — *what perf to measure.* Lists `vllm bench serve` configs (input/output lengths, concurrency, dataset). Raw JSON is saved and ingested into the perf dashboard. Optional.
- **`aiperf:`** — *what perf to measure with [aiperf](https://pypi.org/project/aiperf/).* Lists `aiperf profile` configs for scenarios `vllm bench serve` doesn't cover (e.g. prefix-cache sweeps, server-side token counting). aiperf is pip-installed at run time because the vLLM images don't ship it. Artifacts are saved under `results/<name>/aiperf-<config>/` and uploaded as Buildkite artifacts; there is no dashboard ingest yet. Optional.
- **`bfcl:`** — *function-calling eval.* Runs [BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) test categories against the live server. Some models need `--enable-auto-tool-choice` and `--tool-call-parser` in `serve_args`. Results are transformed to lm_eval format and ingested as `bfcl_<category>` tasks. Optional.
- **`kvv:`** — *Kimi vendor verification.* Runs [Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier) jobs (`run_eval.sh <job>`) against the live server. Each job's score is ingested as a `kvv_<job>` task. Optional.
- **`deepswe:`** — *coding-agent eval.* Runs [DeepSWE](https://github.com/datacurve-ai/deep-swe) tasks against the live server; see [Run DeepSWE](#run-deepswe). Ingested as a `deepswe` task. Optional.

Include one or more of `lm_eval:` / `vllm_bench:` / `aiperf:` / `bfcl:` / `kvv:` / `deepswe:` depending on what you want out of this recipe.

```yaml
name: qwen3_5-h200       # used in container name and results/<name>/
gpu: H200                # picks queue/image/HF cache from lib/gpu_profiles.yaml
num_gpus: 8
nightly: true            # include in the nightly schedule (default: false)
timeout_in_minutes: 180  # Buildkite step timeout (default: 120)

vllm:                    # how the server is brought up
  model: Qwen/Qwen3.5-397B-A17B-FP8
  image: vllm/vllm-openai:nightly      # optional; falls back to VLLM_IMAGE / VLLM_COMMIT / latest
  startup_timeout_s: 3600               # optional; /health wait (default: 3600)
  pin_image: true                       # optional; keep `image` even when VLLM_IMAGE / VLLM_COMMIT are set
  env:                                  # optional; merged over the GPU profile's env
    SOME_VAR: value
  serve_args: >-                        # appended to `vllm serve <model>`; word-split
    -dp 8 --enable-expert-parallel
    --trust-remote-code

lm_eval:                 # accuracy tasks (optional)
  model_args:            # workload-level defaults, merged into every task
    tokenized_requests: false
    timeout: 6000
  tasks:
    - name: gsm8k                     # must match an lm-eval task name
      num_fewshot: 5
      model_args:                     # per-task overrides (merged on top of workload defaults)
        num_concurrent: 1024
        max_length: 40960
    - name: aime25
      num_fewshot: 0
      chat: true                      # /v1/chat/completions + chat template (default: /v1/completions)
      gen_kwargs:                     # optional; merged over the task's generation_kwargs (lm_eval --gen_kwargs)
        top_p: 0.95
        reasoning_effort: high        # unknown keys go straight into the request body

bfcl:                    # function-calling eval (optional)
  test_categories:       # BFCL test categories to run
    - simple_python
    - multiple
    - parallel
  num_threads: 8         # optional, default 8
  temperature: 0.001     # optional, default 0.001
  maximum_step_limit: 40 # optional; multi-turn step cap (default 10). Overridden by BFCL_MAXIMUM_STEP_LIMIT env
  max_test_cases:        # optional; subsample categories (full suite if omitted)
    multi_turn: 100      # or set a single int to cap every category

kvv:                     # Kimi Vendor Verifier (optional)
  ref: 2919593206c7370dfa71463f274795527bd7ca48  # KVV commit (full SHA)
  steps:                 # CI steps, each a list of run_eval.sh jobs
    eval: [ocrbench_thinking_effort:max, MMMU_pro_thinking_effort:max]

deepswe:                 # DeepSWE (optional; `deepswe: {}` runs the 107 that work under proot)
  tasks: [abs-module-cache-flags, abs-stepped-slices]  # or n_tasks: 20 (+ seed) for a random subset
  concurrency: 8         # default 8
  timeout_minutes: 90    # per task; default the task's own (180)
  effort: max            # kimi-code's thinking effort: low, high or max (default)

vllm_bench:              # perf runs (optional) — fed to the perf dashboard
  configs:
    - name: 1k-in-1k-out
      backend: openai                 # /v1/completions — exact ISL/OSL, no chat template
      dataset: random                 # synthetic fixed-length throughput dataset
      input_len: 1024
      output_len: 1024
      num_prompts: 500
      max_concurrency: [1, 64, 256]     # single value, or a list to sweep concurrency
      repetitions: 3                    # median-aggregate three complete runs
      args:                             # optional vllm bench serve arguments
        num_warmups: 256                # one warmup wave before every measured run
        disable_tqdm: true              # becomes --disable-tqdm

aiperf:                 # perf runs via the aiperf CLI (optional)
  configs:
    - name: prefix63k-in4760-out350-conc16-24
      args:                             # everything except model/tokenizer/url/api-key/output-artifact-dir
        endpoint-type: chat             # becomes --endpoint-type chat
        streaming: true                 # becomes --streaming
        concurrency: "16,24"            # comma lists stay strings: --concurrency 16,24
        request-count: "80,120"
        extra-inputs:                   # a list repeats the flag
          - "ignore_eos:true"           # --extra-inputs ignore_eos:true
          - "max_tokens:350"
```

A few things worth knowing:

- **`gpu`** must match a key in `lib/gpu_profiles.yaml`. The profile sets the Buildkite queue, default image, HF cache path, and baseline env vars.
- **`vllm.image` is normally just a fallback.** The `VLLM_IMAGE` / `VLLM_COMMIT` build-time env vars override it, which is what you want for nightly perf tracking across a specific vLLM commit. Set **`pin_image: true`** only as a rare escape hatch for a model that genuinely cannot be served by the nightly under test (e.g. support landed in a dedicated image but not yet in nightly) — it makes the workload keep its own `image` regardless of the override. Do not pin models that current nightlies already serve.
- **`nightly`** controls only the nightly schedule. Recipes with `nightly: false` (or omitted) are still triggerable explicitly via the `WORKLOADS` env var.
- **`timeout_in_minutes`** overrides the Buildkite step timeout (default: `120`). This is separate from `lm_eval.model_args.timeout`, which controls individual API requests.
- **`vllm.startup_timeout_s`** limits the readiness wait (default: `3600`). The wait ends early if the native server process exits or the Docker container stops or disappears. Server lifecycle regression tests run in the CPU pipeline-generation step.
- **`lm_eval.tasks` is a list** because each entry runs as a separate `lm_eval` invocation — `--num_fewshot` is a single global flag, so different shot counts need separate runs. Each task's results land in `results/<name>/<task-name>/`.
- **`lm_eval_tasks/` holds tasks lm-eval doesn't ship as we need them:** `aime26` (lm-eval's aime25 task on the 2026 problems, until lm-eval ships one, plus a "put your final answer within \boxed{}" instruction since aime25's grader reads `\boxed{}`), `gpqa_diamond` (the GPQA authors' zero-shot baseline's seed-0 choice shuffle, prompt and answer parser), and `ruler_chat` (lm-eval's 8 RULER needle-in-a-haystack tasks at 32K, 128K and 256K, 40 samples each, built with the served model's tokenizer; run the way vLLM PRs run RULER, greedy with thinking on and a 32K-token output budget; reported per length as the mean over tasks; needs `--max-model-len` of at least ~295K; not comparable to stock lm-eval RULER scores, see [`lm_eval_tasks/ruler_chat/README.md`](lm_eval_tasks/ruler_chat/README.md) for each change and why). `lm_eval_tasks/ruler_chat/utils.py` works around lm-eval's NIAH generator hard-coding 500 samples until the pinned lm-eval reads the count from metadata ([EleutherAI/lm-evaluation-harness#4640](https://github.com/EleutherAI/lm-evaluation-harness/pull/4640)). Task names are validated against lm-eval's registry plus this directory. `aime26` is greedy like aime25; `gpqa_diamond` samples once per question at temperature 1.0; per-model card settings (top_p, reasoning effort, max tokens) go in each workload's `gen_kwargs`.
- **`vllm_bench` runs first** if both blocks are present — that way perf-pipeline bugs surface quickly instead of waiting on a full lm-eval pass.
- **`vllm_bench` uses the `random` dataset with `--ignore-eos`** so every request prefills exactly `input_len` and decodes exactly `output_len` tokens — that's what makes the per-GPU decode throughput meaningful. Pair it with `backend: openai` (the `/v1/completions` endpoint) for exact token control. Avoid `dataset: speed_bench` for throughput numbers: it requires `--skip-tokenizer-init`, which makes `vllm bench serve` cap every request at a single output token, so output throughput reads as ~0.
- **`vllm_bench.configs[].max_concurrency` may be a single value or a list.** Each run's name is always `<name>-conc-<value>`, so the config `name` is the shape description *without* the concurrency (e.g. `name: 8k-in-1k-out`). A scalar (`max_concurrency: 128`) produces one run (`8k-in-1k-out-conc-128`); a list (`max_concurrency: [1, 64, 128]`) sweeps concurrency and fans out into one run per value, so you don't have to copy a config per concurrency. `num_prompts` can stay a single value (applied to every run) or, when `max_concurrency` is a list, be a list of the same length to set a per-concurrency request count (e.g. to keep `num_prompts` proportional to concurrency).
- **`vllm_bench.configs[].args` forwards additional options to `vllm bench serve`.** Keys may use underscores, hyphens, or a leading `--`; they are normalized to `--kebab-case`. A `true` value emits a standalone flag, `false` and `null` omit it, scalar values emit a flag/value pair, and lists repeat the flag. Options managed by perf-eval itself, including the model, endpoint, dataset, request counts, lengths, concurrency, and result path, remain top-level config fields and cannot be overridden through `args`.
- **`vllm_bench.configs[].repetitions` repeats the complete benchmark on the same server and median-aggregates every numeric scalar before ingestion.** It defaults to `1` and must be a positive odd integer. For repeated configs, every raw run is retained as `bench-<run-name>-run-<n>.json`; the median aggregate remains `bench-<run-name>.json`, where `<run-name>` is the `-conc-<value>` suffixed name. Repetitions apply to every concurrency in a sweep, so a 3-value sweep with `repetitions: 3` is nine measured runs. `args.num_warmups` applies independently to every repetition; it is a single value shared by the whole sweep, so pick it for the highest concurrency you sweep to.
- **`aiperf` is a client-side load generator** run against the live server (`http://127.0.0.1:<port>`). The wrapper owns `--model`, `--tokenizer` (defaults to the served model), `--url`, `--api-key EMPTY`, and `--output-artifact-dir`; every other flag goes under `args` and follows the same normalization as `vllm_bench.configs[].args` (underscores/hyphens/`--` prefix accepted, `true` emits a bare flag, lists repeat the flag, comma-separated sweep values like `concurrency: "16,24"` should stay quoted strings). Because the vLLM images don't ship aiperf, it is `pip install`ed on first use (into the container for Docker runtime, into the job Python for native runtime).
- **`bfcl` may need tool-call serve args.** Some models require `--enable-auto-tool-choice` and `--tool-call-parser` for function-calling; the parser warns if `--tool-call-parser` is absent. Each category runs as a separate generate + evaluate pass; scores appear on the eval dashboard as `bfcl_<category>` tasks.
- **`bfcl.maximum_step_limit`** caps how many inference steps BFCL allows per multi-turn turn (default 10 in perf-eval; BFCL upstream defaults to 20). Set it in the workload YAML, or override per-run with the `BFCL_MAXIMUM_STEP_LIMIT` env var (env wins over YAML). Useful for agentic / long multi-turn categories.
- **`bfcl.max_test_cases`** subsamples a category instead of running the full set — e.g. `multi_turn` (~800 cases) down to 300. For aggregate groups with multiple subcategories, the cap is split evenly across subcategories (by BFCL id order within each). Set a single integer to cap every category, or a map per category (`multi_turn: 240`). Override per-run with `BFCL_MAX_TEST_CASES`. Scores are partial-eval only and are not comparable to full BFCL leaderboard numbers.
- **`kvv` runs KVV's own `run_eval.sh <job>`** from a checkout at `kvv.ref` (cached in `.kvv/`) and saves each job under `results/<name>/kvv-<job>/`. Every job runs; the step fails if any job failed or came back incomplete, and a build annotation tabulates them. BEAM's judge is KVV's `kimi-k2.6`: a workload with `beam_judge` sets `kvv.judge` (`model`, and optionally `serve_args` and `env`, which get the profile's defaults like the main server), and before `beam_judge` the run stops the served model and serves the judge in its place under that name. So `beam_judge` must be the last job, after `beam_generate`, and as in `run_eval.sh all` it runs only if `beam_generate`'s `run_eval.sh` exited 0; failed requests score 0, and the judge's row says how many there were. Each of `kvv.steps` is its own CI step, labelled with its name, so that each fits under a CI pod's 6-hour deadline (`lib/run.sh` without `KVV_STEP` set runs them all, in order). A workload with several steps runs only `kvv`. `beam_judge` may be alone in the last step: that step serves only the judge, runs after `beam_generate`'s step, and downloads its answers (see `workloads/kimi_k3_1_pro_kvv_mi355x.yaml`).

For everything else (the full set of supported fields, defaults, validation rules), the existing files in `workloads/` are the working reference and `lib/parse_workload.py` is the source of truth.

### HF cache volume (Kubernetes profiles)

For profiles that run in-pod on Kubernetes (`server_runtime: native` with a `k8s_plugin`), the HuggingFace cache is a named `hf-cache` volume mounted at the profile's `hf_home`. **By default it is an `emptyDir`** — scoped to the benchmark pod, so the cache is reclaimed when the pod exits and can never accumulate on the node's disk.

A cluster with fast shared storage can keep a warm, cross-run cache by overriding the *volume source* (the mount path is unchanged either way — only cross-run persistence differs):

- **Per-cluster (recommended):** set a `{GPU}_HF_CACHE_VOLUME` env var on the Buildkite agent to a JSON volume source (everything except the `name`). This is per-cluster because storage backends differ per cluster — the same idiom as `{GPU}_QUEUE`. Example:

  ```
  MI300X_HF_CACHE_VOLUME='{"persistentVolumeClaim":{"claimName":"buildkite-hf-cache"}}'
  ```

- **Per-profile:** set `hf_cache_volume:` in the profile in `lib/gpu_profiles.yaml` (env override wins over this).

The B200 profile is the exception: its pods mount the node's `/raid` data volume and keep the cache at `hf_home: /raid/hf_cache`, the same cache vLLM CI's B200 jobs use, so weights stay warm across runs. `/mnt/shared` is not a mount on the B200 nodes and is not mounted into the pod.

Do **not** set an `hf_home` under a node path like `/mnt/shared` unless that path is a real mount on every node in the queue — with the default `emptyDir` that only changes the in-pod path, but if you also point the volume at a `hostPath`, an unmounted path lands the cache on the node root disk with no reclamation.

Run the CPU-only regression tests with:

```bash
python3 .buildkite/test_generate_pipeline.py
python3 .buildkite/test_benchmark_repetitions.py
```

They require only the standard library and PyYAML; the Buildkite bootstrap runs them before uploading GPU steps.

### Trigger a Buildkite build

The pipeline is [**`vllm/perf-eval`**](https://buildkite.com/vllm/perf-eval). With no extra config, a build runs every workload that has `nightly: true`.

**From the UI:** open the pipeline → New Build → pick branch and commit (must be pushed to GitHub) → optionally fill Environment Variables to scope the run → Create Build.

**Required env vars** — both must be set on every build:

- `VLLM_COMMIT` — vLLM commit SHA being tested. Used to tag results and track which vLLM version produced them.
- `VLLM_IMAGE` — full Docker image URI (e.g. `vllm/vllm-openai:nightly-abc1234`). This is the image that gets pulled and run. AMD workloads use it only if the ref names a ROCm image; otherwise they fall back to `vllm/vllm-openai-rocm:nightly-<VLLM_COMMIT>`.

**Optional env vars:**

- `VLLM_IMAGE_CUDA` / `VLLM_IMAGE_ROCM` — that platform's image URI, for a build whose CUDA and ROCm images are unrelated artifacts (a release candidate tagged `myrepo/vllm:v0.12.0rc2` on CUDA and `myrepo/amd-vllm:rc2-final` on ROCm, say). Each one overrides every other image choice for the workloads on its platform — `VLLM_IMAGE`, `VLLM_COMMIT`, and the workload's own `vllm.image`. The one exception is a workload with `pin_image: true`, which by definition cannot run anything but its own image, so it keeps it and is never skipped.

  Pin one platform and the other's workloads are **skipped** (`no ROCM image: set VLLM_IMAGE_ROCM`), on the grounds that a build naming its images per platform names every platform it wants run: benchmarking whatever else was lying around and labelling it with this build's commit is worse than not running. Set `VLLM_IMAGE` alongside the pin to cover the rest, or pin both platforms. Skipped steps are hidden in the build view until you toggle *Skipped jobs*.

  To check what a build settled on, read the **generate steps** job log: it names the image each platform resolved to, and the workload count behind it, before any GPU is booked. Each workload's own log then opens with the image and commit that job resolved (B200 pods pull the ECR pull-through mirror of that ref; the AMD clusters have no cache credentials and pull public ECR directly).

  ```
  CUDA: myrepo/vllm:v0.12.0rc2 (12 workloads)
  ROCM: skipped, set VLLM_IMAGE_ROCM (8 workloads)
  ```
- `WORKLOADS` — comma- or newline-separated list of workload paths or stems. Runs exactly those instead of the default `nightly: true` set.
- `NSYS_PROFILE` — `0` to skip Nsight Systems tracing for this build, `1` to force it on for every NVIDIA workload. Unset follows the GPU profile's `nsys:` (see [Nsight Systems traces](#nsight-systems-traces)). `NSYS_MAX_ITERATIONS` (default `100`, `0` = until the run ends) and `NSYS_DELAY_ITERATIONS` (default `0`) set which engine iterations get recorded.
- `NIGHTLY` — set to `1` to tag every ingested row with `nightly: true`. The dashboard's `/nightly` view filters on this to pair adjacent nightly builds; only the scheduled nightly cron should set it.

GPU profiles can set `ecr_pull_through_cache: false` when their cluster pulls
public ECR images directly. Profiles use the private ECR pull-through cache by
default.

Result uploads authenticate with `Authorization: Bearer ...`. Buildkite jobs
retrieve `INGEST_BEARER_TOKEN` from the CI cluster's secret store immediately
before running the workload; do not put the token in build environment settings
or workload YAML. Local runs that upload results must export the same variable.

**Example — trigger a build from the Buildkite UI:**

1. Open the `vllm/perf-eval` pipeline → **New Build**.
2. Pick the branch and commit (must already be pushed to GitHub).
3. Set the environment variables:
   ```
   VLLM_COMMIT=abc1234def5678
   VLLM_IMAGE=vllm/vllm-openai:nightly-abc1234def5678
   WORKLOADS=qwen3_5_h200
   ```
4. Click **Create Build**.

This runs the `qwen3_5_h200` workload against the specified vLLM nightly image. Omit `WORKLOADS` to run all `nightly: true` workloads.

**From an agent:** see `CLAUDE.md` for the Buildkite MCP and authenticated
`bk` workflows. Don't make raw Buildkite API calls with `curl`.

### Nsight Systems traces

NVIDIA workloads (GPU profiles with `nsys: true` in `lib/gpu_profiles.yaml`, currently H200 and B200) upload an Nsight Systems trace of the server as a Buildkite artifact: `results/<name>/nsys/<name>-<bench config>.nsys-rep`. Open it in the Nsight Systems GUI or summarize it with `nsys stats <file>`.

How it's captured (`lib/nsys.sh`, `lib/nsys_serve.sh`):

- `vllm serve` runs under `nsys profile --capture-range=cudaProfilerApi`, with `--profiler-config.profiler cuda` and `VLLM_WORKER_MULTIPROC_METHOD=spawn`. nsys is installed into the server container/pod from the CUDA apt repo at startup (~450 MB, the vLLM images don't ship it). If that fails the server starts unprofiled and the workload carries on.
- Nothing is recorded during the measured `vllm_bench` runs. After them, one extra `vllm bench serve --profile` pass reuses the first `vllm_bench` config at one wave (`num_prompts` = `max_concurrency`, 1 repetition, not ingested) and records `NSYS_MAX_ITERATIONS` engine iterations. A workload with no `vllm_bench` configs isn't traced.
- A failed profiling pass logs a warning instead of failing the step.

### Run a recipe end-to-end

A real run needs a GPU host with Docker, vLLM, and lm-eval available:

```bash
./lib/run.sh workloads/qwen3_5_h200.yaml
```

Locally, you can smoke-test recipe changes without a GPU — see `CLAUDE.md` for the parser stub and shell-syntax checks.

### Run DeepSWE

`lib/run_deepswe.py` runs [DeepSWE](https://github.com/datacurve-ai/deep-swe)'s 113 coding tasks without its Pier/Harbor/Modal harness. Per task, kimi-code (pinned 0.29.1), the agent the [Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier) runs DeepSWE with, works on the task's prompt with KVV's settings, in a copy of the task image's filesystem; its commits are then graded by the task's own `tests/test.sh` in a fresh copy. No Docker daemon is needed, so it runs in Kubernetes pods too: images are pulled straight from their registry into `.deepswe/` (about 3 GB per task) and everything runs as root under [proot](https://proot-me.github.io/). Where the host allows unprivileged user namespaces (`unshare -Urn`), as on the MI355X pods, tasks have no network except a relay to the model server. Tasks get no CPU or memory limits. The 6 tasks whose reference solutions fail under proot on the MI355X pods are left out unless listed in `tasks`, so a full run is 107 tasks; all of those pass with their reference solutions there. The step fails only on infrastructure errors, not on tasks the model fails; `summary.json` also has each task's passing fail-to-pass and pass-to-pass tests, and the mean fail-to-pass rate, which moves with near misses that the pass rate doesn't count. Scores are for comparing runs of the same config, not with DeepSWE's leaderboard; a 20-task subset is about ±10 points noisy.

It also runs on its own against any server, e.g. one you started on a GPU node:

```bash
python3 lib/run_deepswe.py run --model <served name> --base-url http://localhost:8000 --out results/deepswe \
  --config '{"n_tasks": 10, "timeout_minutes": 90}'
```

Each task's directory under `--out` has kimi-code's transcript and logs (`agent/`), `model.patch` and the verifier's reports; `summary.json` has the results.

## Agents

`CLAUDE.md` has conventions for AI agents working in this repo: smoke-testing changes, launching Buildkite builds for a chosen branch/commit, and the AI-assistance disclosure rule for PRs and commits.
