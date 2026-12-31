#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
SRC="$PWD/solver_tree/source/turbulence/sst_gpu_v2/source/puretet_profile5_eq5_hxt5b"
make -C "$SRC" -f Makefile.graddiv_blocklu -j"${JOBS:-2}" ARCH="${ARCH:-sm_86}" nodals_hxt5b_fp64_graddiv_blocklu
if [[ ! -x read_velocity || velocity.cpp -nt read_velocity || "$SRC/modules/coupling/stage31_restart.hpp" -nt read_velocity ]]; then
    "${CXX:-g++}" -std=c++17 -O2 -I"$SRC" velocity.cpp -o read_velocity
fi
