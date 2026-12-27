#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
patchdir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?Provide existing turbulence/nodals_lite directory}" && pwd)
mode=${2:-both}
[[ "$mode" == both || "$mode" == cpu ]] || { echo 'usage: apply.sh directory [both|cpu]';exit 2; }
cd "$root"
[[ -f cases_unified/laminar_pcd_pcg.case && -d build/generalized_cpu ]]
sha256sum -c "$patchdir/previous.sha256" || { echo 'Source differs from the preceding patch; no files changed.' >&2;exit 2; }
# Match audited inherited source before touching it. The stage1 overlay did not
# modify this header. Compare to the actual pinned base from local Git.
repo=$(git rev-parse --show-toplevel)
git -C "$repo" show 40ca5a93f2597898e6038654517e6be8386dc75d:turbulence/nodals_lite/src/simple_native.hpp | cmp -s - src/simple_native.hpp || { echo 'Inherited simple_native.hpp differs; no files changed.' >&2;exit 2; }
stage=$(mktemp -d "$root/.nodals_amg_build.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"/{unified,tests,build,src}
cp unified/{__init__.py,pcd.py,ports_normal.py} "$stage/unified/"
cp "$patchdir/unified/"*.* "$stage/unified/"
cp "$patchdir/tests/"*.py "$stage/tests/"
cp "$patchdir/BUILD_NODALS_PMIS.sh" "$stage/"
cp -a src/. "$stage/src/"
cp tests/cpu_omp_m2_probe.cpp "$stage/tests/"
cp RUN_GENERALIZED_CPU_FLOW.py "$stage/"
"${PYTHON:-python3}" "$patchdir/patch_header.py" "$stage/src/simple_native.hpp"
"${PYTHON:-python3}" "$patchdir/patch_rans.py" "$stage/RUN_GENERALIZED_CPU_FLOW.py"
# Build pinned host PMIS adapter (uses the existing repo and may fetch one commit).
NODALS_REPO="$repo" bash "$stage/BUILD_NODALS_PMIS.sh"
cxx=${CXX:-g++}
"$cxx" -O3 -std=c++17 -shared -fPIC -fopenmp "$stage/unified/native_linear.cpp" -o "$stage/build/libunified_cpu.so"
"$cxx" -O3 -std=c++17 -shared -fPIC -fopenmp -DNODALS_CPU_OMP_FLOW -DNODALS_CPU_OMP_LINEAR -DNODALS_CPU_OMP_SCALAR "$stage/src/simple_native.cpp" "$stage/tests/cpu_omp_m2_probe.cpp" -o "$stage/build/libsimple_cpu.so"
if [[ "$mode" == both ]]; then
  opts=(-O3 -std=c++17 -x cu -arch="${CUDA_ARCH:-sm_86}" -shared -Xcompiler=-fPIC)
  "${NVCC:-nvcc}" "${opts[@]}" "$stage/unified/native_linear.cpp" -o "$stage/build/libunified_gpu.so"
  "${NVCC:-nvcc}" "${opts[@]}" "$stage/src/simple_native.cpp" -o "$stage/build/libsimple.so"
fi
backends=(cpu);[[ "$mode" == cpu ]] || backends+=(gpu)
for backend in "${backends[@]}"; do
  for script in test_coupled.py test_aux_pcg.py test_nodals_amg.py test_segregated_amg.py; do
    TEST_BACKEND="$backend" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "${PYTHON:-python3}" "$stage/tests/$script"
  done
done
# Only after all requested builds and independent tests pass, publish files.
backup="$root/backup_nodals_amg_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$backup"/{unified,src,build/generalized_cpu} "$root/tests_unified" "$root/vendor"
for f in run_unified.py BUILD_UNIFIED.sh RUN_GENERALIZED_CPU_FLOW.py; do cp -p "$f" "$backup/"; done
for f in coupled.py native_linear.cpp; do cp -p "unified/$f" "$backup/unified/"; done
cp -p src/simple_native.hpp "$backup/src/"
cp -p build/generalized_cpu/libsimple_cpu.so "$backup/build/generalized_cpu/"
for f in libsimple_cpu.so libsimple.so libunified_cpu.so libunified_gpu.so libnodals_pmis_host.so; do [[ ! -e "build/$f" ]] || cp -p "build/$f" "$backup/build/"; done
cp "$stage/unified/"{coupled.py,native_linear.cpp,amg_nodals.py,nodals_pmis.cpp} unified/
cp "$stage/src/simple_native.hpp" src/
cp "$stage/RUN_GENERALIZED_CPU_FLOW.py" .
cp "$patchdir/"{run_unified.py,BUILD_NODALS_PMIS.sh,retest_amg.py} .
cp "$stage/build/"*.so build/
cp "$stage/build/libsimple_cpu.so" build/generalized_cpu/
cp -a "$stage/vendor/nodals_pmis_pinned" vendor/
cp "$patchdir/tests/"*.py tests_unified/
# Make subsequent full rebuilds include the host PMIS library.
"${PYTHON:-python3}" - <<'PY'
from pathlib import Path
p=Path('BUILD_UNIFIED.sh');s=p.read_text();anchor='mkdir -p build\n';assert s.count(anchor)==1;s=s.replace(anchor,anchor+'bash BUILD_NODALS_PMIS.sh\n',1);# Re-run both original and new regression fixtures on any later full build.
idx=s.index('OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 tests_unified/test_coupled.py')
s=s[:idx]+"""for script in test_coupled.py test_aux_pcg.py test_nodals_amg.py test_segregated_amg.py; do
  TEST_BACKEND=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 "tests_unified/$script"
done
if [[ "$mode" != cpu ]]; then
  for script in test_coupled.py test_aux_pcg.py test_nodals_amg.py test_segregated_amg.py; do
    TEST_BACKEND=gpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 "tests_unified/$script"
  done
  rm -f build/UNIFIED_AMG_CPU_ONLY
fi
""";p.write_text(s)
PY
if [[ "$mode" == cpu ]]; then touch build/UNIFIED_AMG_CPU_ONLY; else rm -f build/UNIFIED_AMG_CPU_ONLY; fi
printf 'NodalS PMIS patch installed; backup: %s\n' "$backup"
if [[ "$mode" == cpu ]]; then printf 'CPU-only install: rebuild GPU libraries using BUILD_UNIFIED.sh both before using GPU MCGS.\n'; fi
