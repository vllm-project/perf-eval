#!/usr/bin/env bash
# Branch-only diagnostic. Each child owns its server and tears it down on exit.
set -euo pipefail
workload=$1
baseline=c16520179720fa8b49a6c0af2333fee21c33bafc
candidate=89a179d9749db0b58f34f7e2fc4e230d5a7051de
before=f6731bff0797b14b3ecc5e0df15d817046faf054
after=e7aed8301aa60b6027389325ff270b89b07b4592
status=0
point() {
    local label=$1 sha=$2
    local image="public.ecr.aws/q9t5s3a7/vllm-release-repo:${sha}-x86_64"
    if [[ $sha == "$before" || $sha == "$after" ]]; then
        image="public.ecr.aws/q9t5s3a7/vllm-ci-postmerge-repo:$sha"
    fi
    echo "--- $label ($sha)"
    if VLLM_IMAGE_CUDA="$image" VLLM_COMMIT="$sha" POINT="$label" ./lib/run.sh "$workload"; then
        echo "$label passed"
    else
        echo "$label failed" >&2
        status=1
    fi
}

case "$workload" in
    workloads/minimax_m3_h200.yaml)
        point rc1 "$candidate"
        point text-only "$candidate"
        point parent-67353 "$before"
        point pr-67353 "$after"
        ;;
    workloads/nemotron_3_super_5_h200.yaml)
        point old-1 "$baseline"
        point rc1-1 "$candidate"
        point rc1-2 "$candidate"
        point old-2 "$baseline"
        ;;
    *) echo "Unexpected workload $workload" >&2; exit 2 ;;
esac
exit "$status"
