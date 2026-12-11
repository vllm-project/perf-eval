#!/usr/bin/env bash
# Orchestrate a workload: bring up vLLM, then dispatch each task to the
# helper script for its type.
#
# Usage: ./lib/run.sh workloads/qwen3_5_h200.yaml
set -euo pipefail

WORKLOAD="${1:?usage: $0 <workload.yaml>}"
[[ -f "$WORKLOAD" ]] || { echo "not found: $WORKLOAD" >&2; exit 2; }

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$DIR/server.sh"
# shellcheck disable=SC1091
source "$DIR/run_lm_eval.sh"
# shellcheck disable=SC1091
source "$DIR/run_vllm_bench.sh"
# shellcheck disable=SC1091
source "$DIR/run_aiperf.sh"
# shellcheck disable=SC1091
source "$DIR/nsys.sh"
WORKLOAD_EXPORTS="$(python3 "$DIR/parse_workload.py" "$WORKLOAD")"
eval "$WORKLOAD_EXPORTS"
export WORKLOAD_IMAGE WORKLOAD_VLLM_COMMIT WORKLOAD_SERVER_RUNTIME
echo "image: $WORKLOAD_IMAGE  commit: ${WORKLOAD_VLLM_COMMIT:-unknown}"

PORT="${PERF_EVAL_SERVER_PORT:-$(pick_server_port)}"
CONTAINER="perf-eval-${WORKLOAD_NAME}-$$"
RESULTS_DIR="results/${WORKLOAD_NAME}"
BASE_URL="http://localhost:${PORT}"
BENCH_TRUST_REMOTE_CODE=false
if [[ "$WORKLOAD_SERVE_ARGS" =~ (^|[[:space:]])--trust-remote-code([[:space:]]|$) ]] ||
   [[ "$WORKLOAD_SERVE_ARGS" =~ (^|[[:space:]])--trust-remote-code=(true|True|1|yes|Yes)([[:space:]]|$) ]]; then
  BENCH_TRUST_REMOTE_CODE=true
fi
mkdir -p "$RESULTS_DIR"

# nsys profiling (NVIDIA profiles only, see parse_workload.py) needs a
# vllm_bench config to drive the profiled run.
NSYS_BENCH_ROW="$(head -n 1 <<< "$WORKLOAD_VLLM_BENCH_TSV")"
if [[ "$WORKLOAD_NSYS" == "true" && -n "$NSYS_BENCH_ROW" ]]; then
  nsys_configure "$WORKLOAD_SERVER_RUNTIME" "$RESULTS_DIR" \
                 "${WORKLOAD_NAME}-${NSYS_BENCH_ROW%%$'\t'*}"
fi

trap 'nsys_finalize "$CONTAINER"; stop_server "$CONTAINER"' EXIT

# KVV is fetched before any server starts, so a failed fetch costs no startup.
[[ -z "$WORKLOAD_KVV_JOBS" ]] || python3 "$DIR/run_kvv.py" fetch "$WORKLOAD_KVV_REF"
[[ -z "$WORKLOAD_DEEPSWE_CONFIG" ]] || python3 "$DIR/run_deepswe.py" prepare --config "$WORKLOAD_DEEPSWE_CONFIG"

# A kvv step of only beam_judge serves only its judge, and scores the answers
# an earlier step's beam_generate saved (generate_pipeline.py downloads them).
if [[ "$WORKLOAD_KVV_JOBS" != beam_judge ]]; then
  start_server "$CONTAINER" "$PORT" "$WORKLOAD_IMAGE" "$WORKLOAD_MODEL" \
               "$WORKLOAD_SERVE_ARGS" "$WORKLOAD_ENV" "$WORKLOAD_SERVER_RUNTIME"
  wait_healthy "$PORT" "$WORKLOAD_SERVER_STARTUP_TIMEOUT" "$WORKLOAD_MODEL"
fi

# vllm bench serve runs first so we can validate perf flow without waiting
# on a full lm_eval pass. Each config's raw json lands in
# $RESULTS_DIR/bench-<name>.json and is then transformed and POSTed to the
# perf dashboard ingest endpoint.
while IFS=$'\t' read -r bname backend dataset isl osl nprompts conc repetitions speed_subset speed_category extra_args; do
  [[ -z "$bname" ]] && continue
  run_vllm_bench "$CONTAINER" "$PORT" "$WORKLOAD_MODEL" \
                 "$bname" "$backend" "$dataset" "$isl" "$osl" "$nprompts" \
                 "$conc" "$speed_subset" "$speed_category" "$repetitions" \
                 "$extra_args" \
                 "$BENCH_TRUST_REMOTE_CODE" "$RESULTS_DIR"

  python3 "$DIR/ingest_perf.py" \
    --raw-result "${RESULTS_DIR}/bench-${bname}.json" \
    --device "$WORKLOAD_BENCH_DEVICE" \
    --tp "$WORKLOAD_BENCH_TP" \
    --precision "$WORKLOAD_BENCH_PRECISION" \
    --model "$WORKLOAD_MODEL" \
    --image "$WORKLOAD_IMAGE" \
    --isl "$isl" --osl "$osl" --conc "$conc" || true
done <<< "$WORKLOAD_VLLM_BENCH_TSV"

# Profiled pass after the measured runs, so they stay untraced.
if [[ -n "$NSYS_REPORT" ]]; then
  run_nsys_profile "$CONTAINER" "$PORT" "$WORKLOAD_MODEL" "$NSYS_BENCH_ROW" \
                   "$BENCH_TRUST_REMOTE_CODE" "$RESULTS_DIR"
fi

# aiperf profile runs (perf, like vllm_bench). Artifacts are uploaded via the
# Buildkite artifact_paths glob; there is no dashboard ingest for aiperf yet.
while IFS=$'\t' read -r aname aargs; do
  [[ -z "$aname" ]] && continue
  run_aiperf "$CONTAINER" "$PORT" "$WORKLOAD_MODEL" \
             "$aname" "$aargs" "$RESULTS_DIR"
done <<< "$WORKLOAD_AIPERF_TSV"

if [[ "${BENCH_ONLY:-}" =~ ^([Tt][Rr][Uu][Ee]|1|[Yy][Ee][Ss])$ ]]; then
  echo "--- :stopwatch: BENCH_ONLY set; skipping lm_eval, bfcl, and kvv tasks"
  exit 0
fi

while IFS=$'\t' read -r task fewshot api model_args gen_kwargs; do
  [[ -z "$task" ]] && continue
  [[ "$model_args" == - ]] && model_args=
  [[ "$gen_kwargs" == - ]] && gen_kwargs=
  run_lm_eval "$WORKLOAD_MODEL" "$BASE_URL" "$task" "$fewshot" "$api" \
              "$model_args" "$RESULTS_DIR" "$gen_kwargs"

  python3 "$DIR/ingest.py" \
    --results-dir "${RESULTS_DIR}/${task}" \
    --workload "$WORKLOAD_NAME" \
    --task "$task" \
    ${INGEST_NO_SAMPLES:+--no-samples} || true
done <<< "$WORKLOAD_LM_EVAL_TASKS_TSV"

# bfcl function-calling eval
while IFS=$'\t' read -r category num_threads temperature maximum_step_limit max_test_cases; do
  [[ -z "$category" ]] && continue
  echo "--- :phone: bfcl ${category}"
  python3 "$DIR/run_bfcl.py" "$WORKLOAD_MODEL" "$BASE_URL" \
    "$category" "$num_threads" "$temperature" "$RESULTS_DIR" \
    "$maximum_step_limit" "$max_test_cases"

  manifest="${RESULTS_DIR}/.bfcl_ingest/${category}.txt"
  if [[ -f "$manifest" ]]; then
    while IFS= read -r ingest_category; do
      [[ -z "$ingest_category" ]] && continue
      python3 "$DIR/ingest.py" \
        --results-dir "${RESULTS_DIR}/bfcl-${ingest_category}" \
        --workload "$WORKLOAD_NAME" \
        --task "bfcl_${ingest_category}" \
        ${INGEST_NO_SAMPLES:+--no-samples} || true
    done < "$manifest"
  else
    python3 "$DIR/ingest.py" \
      --results-dir "${RESULTS_DIR}/bfcl-${category}" \
      --workload "$WORKLOAD_NAME" \
      --task "bfcl_${category}" \
      ${INGEST_NO_SAMPLES:+--no-samples} || true
  fi
done <<< "$WORKLOAD_BFCL_TSV"

# Before kvv, whose BEAM judge replaces the server.
deepswe_failed=false
if [[ -n "$WORKLOAD_DEEPSWE_CONFIG" ]]; then
  echo "--- :hammer_and_wrench: deepswe"
  python3 "$DIR/run_deepswe.py" run --model "$WORKLOAD_MODEL" --base-url "$BASE_URL" \
    --out "${RESULTS_DIR}/deepswe" --config "$WORKLOAD_DEEPSWE_CONFIG" </dev/null || deepswe_failed=true
  python3 "$DIR/ingest.py" --results-dir "${RESULTS_DIR}/deepswe" --workload "$WORKLOAD_NAME" \
    --task deepswe --no-samples || true
fi

# BEAM's judge is KVV's kimi-k2.6, not the model under test. Both don't fit on
# the GPUs at once, so the judge replaces the server on the same port;
# parse_workload.py keeps beam_judge the last job.
start_kvv_judge() {
  echo "--- :scales: serving the BEAM judge ${WORKLOAD_KVV_JUDGE_MODEL}"
  stop_server "$CONTAINER"
  # A native server's env was exported into this shell; the judge gets the
  # profile's env and its own, not the served model's.
  if [[ "$WORKLOAD_SERVER_RUNTIME" == native ]]; then
    while IFS= read -r kv; do
      [[ -n "$kv" ]] && unset "${kv%%=*}"
    done <<< "$WORKLOAD_ENV"
  fi
  CONTAINER="${CONTAINER}-judge"
  start_server "$CONTAINER" "$PORT" "$WORKLOAD_IMAGE" "$WORKLOAD_KVV_JUDGE_MODEL" \
               "$WORKLOAD_KVV_JUDGE_SERVE_ARGS" "$WORKLOAD_KVV_JUDGE_ENV" "$WORKLOAD_SERVER_RUNTIME"
  wait_healthy "$PORT" "$WORKLOAD_SERVER_STARTUP_TIMEOUT" "$WORKLOAD_KVV_JUDGE_NAME"
}

# Kimi Vendor Verifier: every job runs and is ingested; the step fails at the
# end if any job did.
kvv_failed=()
for job in $WORKLOAD_KVV_JOBS; do
  echo "--- :white_check_mark: kvv ${job}"
  dir="${RESULTS_DIR}/kvv-${job//:/-}" task="kvv_${job//[-:]/_}"
  # run_kvv.py saves beam_generate's answers only if run_eval.sh exited 0.
  if [[ "$job" == beam_judge && ! -f "${RESULTS_DIR}/kvv-beam_generate/answers.jsonl" ]]; then
    echo "kvv beam_judge: beam_generate failed or did not run; not judging" >&2
    kvv_failed+=("$job")
    continue
  fi
  if [[ "$job" == beam_judge ]] && ! start_kvv_judge; then
    kvv_failed+=("$job")
    continue
  fi
  python3 "$DIR/run_kvv.py" "$WORKLOAD_MODEL" "$BASE_URL" "$job" \
    "$WORKLOAD_KVV_REF" "$dir" "$task" </dev/null || kvv_failed+=("$job")
  python3 "$DIR/ingest.py" --results-dir "$dir" --workload "$WORKLOAD_NAME" \
    --task "$task" ${INGEST_NO_SAMPLES:+--no-samples} || true
done
if [[ -f "${RESULTS_DIR}/kvv-summary.md" ]] && command -v buildkite-agent >/dev/null; then
  { echo "**${WORKLOAD_NAME}**: Kimi Vendor Verifier @ ${WORKLOAD_KVV_REF:0:12}"; echo
    cat "${RESULTS_DIR}/kvv-summary.md"; } |
    buildkite-agent annotate --style "$([[ ${#kvv_failed[@]} -eq 0 ]] && echo success || echo error)" \
      --context "kvv-${WORKLOAD_NAME}${KVV_STEP:+-${KVV_STEP}}" || true
fi
[[ ${#kvv_failed[@]} -eq 0 ]] || { echo "kvv jobs failed: ${kvv_failed[*]}" >&2; exit 1; }
[[ $deepswe_failed == false ]] || { echo "deepswe failed" >&2; exit 1; }
