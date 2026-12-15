#!/usr/bin/env bash
#
# Run all built learning labs on a real GPU and collect their output.
# Intended for Google Colab (T4) or any machine with an NVIDIA GPU.
#
# Usage:
#   bash build.sh && bash run_all.sh            # results in build/results.log
#   bash run_all.sh --no-matmul-2048            # skip the optional larger run
#
set -uo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${root_dir}"

build_dir="${BUILD_DIR:-build}"
log_file="${build_dir}/results.log"
run_matmul_2048=1
for arg in "$@"; do
  case "${arg}" in
    --no-matmul-2048) run_matmul_2048=0 ;;
    *) echo "unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

run_case() {
  local name="$1"
  shift
  echo "##### CASE: ${name}"
  local start_ns end_ns rc=0
  start_ns="$(date +%s%N)"
  timeout 300 "$@" || rc=$?
  end_ns="$(date +%s%N)"
  echo "EXIT_CODE: ${rc}"
  echo "DURATION_MS: $(( (end_ns - start_ns) / 1000000 ))"
  echo
}

{
  echo "===== ENV ====="
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap \
    --format=csv,noheader
  nvcc --version | tail -n 1
  gcc --version | head -n 1
  echo "nproc: $(nproc)"
  echo

  for bin in matmul reduce transpose streams gemm_wmma; do
    [[ -x "${build_dir}/${bin}" ]] || {
      echo "missing binary: ${build_dir}/${bin} (run bash build.sh first)" >&2
      exit 1
    }
  done

  run_case matmul-1024 ./"${build_dir}"/matmul 1024
  if [[ "${run_matmul_2048}" == "1" ]]; then
    run_case matmul-2048 ./"${build_dir}"/matmul 2048
  fi
  run_case reduce-16m ./"${build_dir}"/reduce 16777216
  run_case transpose-4096 ./"${build_dir}"/transpose 4096
  run_case streams ./"${build_dir}"/streams
  run_case gemm-wmma-1024 ./"${build_dir}"/gemm_wmma 1024
} 2>&1 | tee "${log_file}"

echo "results written to ${log_file}"
