#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:-both}
[[ "$mode" == both || "$mode" == cpu ]] || { echo 'usage: BUILD_TRANSIENT.sh [both|cpu]';exit 2; }
mkdir -p build
stage=$(mktemp -d "$PWD/build/.transient.XXXXXX")
trap 'rm -rf "$stage"' EXIT
"${CXX:-g++}" -O3 -std=c++17 -shared -fPIC -fopenmp unified/transient_assembly.cpp -o "$stage/libunified_transient_cpu.so"
if [[ "$mode" == both ]]; then
  "${NVCC:-nvcc}" -O3 -std=c++17 -x cu -arch="${CUDA_ARCH:-sm_86}" -shared -Xcompiler=-fPIC unified/transient_assembly.cpp -o "$stage/libunified_transient_gpu.so"
fi
# New transient binaries only; existing coupled and PMIS libraries not rebuilt.
cp "$stage/"*.so build/
