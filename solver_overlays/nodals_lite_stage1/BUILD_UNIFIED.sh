#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:-cpu}
[[ "$mode" = cpu || "$mode" = gpu || "$mode" = both ]] || { echo 'usage: BUILD_UNIFIED.sh cpu|gpu|both';exit 2; }
# The original CPU build is isolated and leaves legacy benchmark variants intact.
bash BUILD_GENERALIZED_CPU.sh
mkdir -p build
cp build/generalized_cpu/libdistance.so build/generalized_cpu/libhostcsr.so build/
# Some inherited host helpers expect these names even on a GPU run.
cp build/generalized_cpu/libsimple_cpu.so build/libsimple_cpu.so
cp build/generalized_cpu/librans_full32_wall_split_cpu.so build/librans_full32_wall_split_cpu.so
${CXX:-g++} -O3 -std=c++17 -shared -fPIC -fopenmp unified/native_linear.cpp -o build/libunified_cpu.so
if [[ "$mode" != cpu ]]; then
  nvcc=${NVCC:-nvcc}
  opts=(-O3 -std=c++17 -x cu -arch="${CUDA_ARCH:-sm_86}" -shared -Xcompiler=-fPIC)
  "$nvcc" "${opts[@]}" src/simple_native.cpp -o build/libsimple.so
  "$nvcc" "${opts[@]}" -DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT -DNODALS_GPU_ADAPTIVE src/rans_native.cpp -o build/librans_full32_wall_split.so
  "$nvcc" "${opts[@]}" unified/native_linear.cpp -o build/libunified_gpu.so
fi
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 tests_unified/test_coupled.py
if [[ "$mode" != cpu ]]; then
  TEST_BACKEND=gpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 tests_unified/test_coupled.py
fi
