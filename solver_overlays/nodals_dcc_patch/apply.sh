#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
patchdir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?Provide existing turbulence/nodals_lite directory}" && pwd)
mode=${2:-both}
[[ "$mode" == both || "$mode" == cpu ]] || { echo 'usage: apply.sh directory [both|cpu]'; exit 2; }
cd "$root"
# Verify the exact predecessor (or an already installed identical DCC launcher).
expected=$(awk '$2=="run_unified.py"{print $1}' "$patchdir/previous.sha256")
actual=$(sha256sum run_unified.py | awk '{print $1}')
new=$(sha256sum "$patchdir/run_unified.py" | awk '{print $1}')
[[ "$actual" == "$expected" || "$actual" == "$new" ]] || { echo 'Unexpected launcher; no files changed.' >&2; exit 2; }
awk '$2!="run_unified.py"' "$patchdir/previous.sha256" | sha256sum -c -
for f in build/libunified_cpu.so build/libnodals_pmis_host.so build/generalized_cpu/libsimple_cpu.so cases_unified/rans_pipe.case; do test -s "$f"; done
if [[ "$mode" == both ]]; then test -s build/libunified_gpu.so; fi
stage=$(mktemp -d "$root/.dcc_build.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"/{unified,tests,build}
cp "$patchdir/unified/"*.* "$stage/unified/"
cp "$patchdir/tests/test_dcc.py" "$stage/tests/"
"${CXX:-g++}" -std=c++17 -O3 -shared -fPIC -fopenmp "$stage/unified/dcc_native.cpp" -o "$stage/build/libdcc_cpu.so"
TEST_BACKEND=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "${PYTHON:-python3}" -u "$stage/tests/test_dcc.py"
if [[ "$mode" == both ]]; then
  "${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -x cu -shared -Xcompiler=-fPIC "$stage/unified/dcc_native.cpp" -o "$stage/build/libdcc_gpu.so"
  TEST_BACKEND=gpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "${PYTHON:-python3}" -u "$stage/tests/test_dcc.py"
fi
backup="$root/backup_dcc_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$backup"/{unified,build} tests_unified
cp -p run_unified.py "$backup/"
for f in unified/dcc_*; do [[ ! -f "$f" ]] || cp -p "$f" "$backup/unified/"; done
for f in build/libdcc_*.so; do [[ ! -f "$f" ]] || cp -p "$f" "$backup/build/"; done
for f in retest_dcc.py UNIFIED_DCC.md; do [[ ! -f "$f" ]] || cp -p "$f" "$backup/"; done
cp "$stage/unified/"*.* unified/
cp "$patchdir/"{run_unified.py,retest_dcc.py} .
cp "$stage/build/"libdcc_*.so build/
cp "$patchdir/tests/"*.py tests_unified/
cp "$patchdir/README.md" UNIFIED_DCC.md
printf 'DCC centroid patch installed (%s). Existing BF3 and laminar libraries unchanged. Backup: %s\n' "$mode" "$backup"
