#!/usr/bin/env bash
#
# Build all CUDA learning labs (compile only; does not run anything on a GPU).
#
# Tested on:
#   - Google Colab (T4, CUDA 13.0 + GCC 13.3)
#   - GitHub Actions (nvidia/cuda:12.6.3-devel-ubuntu24.04)
#
# Usage:
#   bash build.sh
#   CUDA_ARCH=sm_86 bash build.sh
#
# Environment variables:
#   CUDA_ARCH   target SM architecture (default: sm_75, Tesla T4)
#   NVCC        nvcc executable (default: nvcc)
#   BUILD_DIR   output directory (default: build)
#   CLEAN=1     remove BUILD_DIR before building
#
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${root_dir}"

build_dir="${BUILD_DIR:-build}"
arch="${CUDA_ARCH:-sm_75}"
nvcc="${NVCC:-nvcc}"

log() { printf '[build.sh] %s\n' "$*"; }
die() {
  printf '[build.sh] ERROR: %s\n' "$*" >&2
  exit 1
}

if [[ "${nvcc}" == */* ]]; then
  [[ -x "${nvcc}" ]] || die "nvcc not executable: ${nvcc}"
else
  command -v "${nvcc}" >/dev/null 2>&1 || die "nvcc not found in PATH"
fi

if [[ "${CLEAN:-0}" == "1" ]]; then
  log "removing ${build_dir}"
  rm -rf "${build_dir}"
fi
mkdir -p "${build_dir}"

log "root: ${root_dir}"
log "nvcc: $("${nvcc}" --version | tail -n 1)"
log "arch: ${arch}"
log "build dir: ${build_dir}"

nvcc_flags=(-O3 -std=c++17 -arch="${arch}")

build_one() {
  local name="$1"
  shift
  log "building ${name}${*:+ ($*)}"
  "${nvcc}" "${nvcc_flags[@]}" "$@" -o "${build_dir}/${name}"
}

build_one matmul src/matmul.cu -lcublas
build_one reduce src/reduce.cu
build_one transpose src/transpose.cu
build_one streams src/streams.cu
build_one gemm_wmma src/gemm_wmma.cu

log "build finished: ${build_dir}"
ls -1 "${build_dir}"
