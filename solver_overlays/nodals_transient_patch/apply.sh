#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
patchdir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?Provide existing turbulence/nodals_lite directory}" && pwd)
mode=${2:-both}
[[ "$mode" == both || "$mode" == cpu ]] || { echo 'usage: apply.sh directory [both|cpu]';exit 2; }
cd "$root"
# Check exact predecessor Python interfaces before making any change.
sha256sum -c "$patchdir/previous.sha256" || { echo 'Stage differs from installed NodalS AMG patch; no files changed.' >&2;exit 2; }
for f in build/libunified_cpu.so build/libnodals_pmis_host.so cases_unified/laminar_pipe.case; do test -s "$f"; done
if [[ "$mode" == both ]]; then test -s build/libunified_gpu.so; fi
stage=$(mktemp -d "$root/.transient_build.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"/{unified,tests,build}
cp unified/*.py "$stage/unified/"
cp "$patchdir/unified/"*.py "$patchdir/unified/transient_assembly.cpp" "$stage/unified/"
cp "$patchdir/tests/test_transient.py" "$stage/tests/"
cp "$patchdir/BUILD_TRANSIENT.sh" "$stage/"
for f in libunified_cpu.so libunified_gpu.so libnodals_pmis_host.so; do if [[ -e "build/$f" ]]; then ln -s "$root/build/$f" "$stage/build/$f"; fi; done
bash "$stage/BUILD_TRANSIENT.sh" "$mode"
backends=(cpu);[[ "$mode" == cpu ]] || backends+=(gpu)
for backend in "${backends[@]}"; do
  TEST_BACKEND="$backend" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "${PYTHON:-python3}" -u "$stage/tests/test_transient.py"
done
backup="$root/backup_transient_$(date +%Y%m%d_%H%M%S)_$$";mkdir -p "$backup/unified" "$backup/build" tests_unified
cp -p run_unified.py "$backup/";cp -p unified/coupled.py "$backup/unified/"
for f in build/libunified_transient_*.so; do [[ ! -e "$f" ]] || cp -p "$f" "$backup/build/"; done
cp "$stage/unified/"{coupled.py,transient.py,transient_assembly.py,transient_assembly.cpp} unified/
cp "$patchdir/"{run_unified.py,BUILD_TRANSIENT.sh,prepare_transient.py,retest_transient.py} .
cp "$stage/build/"libunified_transient_*.so build/
cp "$patchdir/tests/test_transient.py" tests_unified/
cp "$patchdir/README.md" UNIFIED_TRANSIENT.md
printf 'Transient laminar patch installed. Existing steady libraries unchanged. Backup: %s\n' "$backup"
