#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
patchdir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?Provide existing turbulence/nodals_lite directory}" && pwd)
mode=${2:-both}
[[ "$mode" == both || "$mode" == cpu ]] || { echo 'usage: apply.sh directory [both|cpu]'; exit 2; }
cd "$root"
# Refuse to overwrite unexpected local edits. All unaffected files remain intact.
while read -r expected rel; do
    test -s "$rel"
    old=$(sha256sum "$rel" | awk '{print $1}')
    new=$(sha256sum "$patchdir/$rel" | awk '{print $1}')
    [[ "$old" == "$expected" || "$old" == "$new" ]] || { echo "Unexpected local file: $rel; no files changed." >&2; exit 2; }
done < "$patchdir/previous.sha256"
for f in run_unified.py unified/ports_normal.py unified/pcd.py unified/dcc_geometry.py build/libdcc_cpu.so cases_unified/laminar_pipe.case cases_unified/rans_pipe.case; do test -s "$f"; done
if [[ "$mode" == both ]]; then test -s build/libdcc_gpu.so; fi
stage=$(mktemp -d "$root/.multiport_check.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"/{unified,tests,build}
cp unified/*.py "$stage/unified/"
cp "$patchdir"/unified/*.py "$stage/unified/"
cp "$patchdir/tests/test_multiport.py" "$stage/tests/"
ln -s "$root/build/libdcc_cpu.so" "$stage/build/libdcc_cpu.so"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TEST_BACKEND=cpu "${PYTHON:-python3}" -u "$stage/tests/test_multiport.py"
if [[ "$mode" == both ]]; then
    ln -s "$root/build/libdcc_gpu.so" "$stage/build/libdcc_gpu.so"
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TEST_BACKEND=gpu "${PYTHON:-python3}" -u "$stage/tests/test_multiport.py"
fi
backup="$root/backup_multiport_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$backup/unified" "$backup/tests_unified" tests_unified
for f in unified/dcc_assembly.py unified/dcc_run.py unified/multiport.py retest_dcc.py retest_multiport.py prepare_named_case.py tests_unified/test_multiport.py tests_unified/test_multiport_reference.py UNIFIED_MULTIPORT.md; do
    [[ ! -f "$f" ]] || cp -p "$f" "$backup/$f"
done
cp "$patchdir"/unified/*.py unified/
cp "$patchdir"/{retest_dcc.py,retest_multiport.py,prepare_named_case.py} .
cp "$patchdir"/tests/*.py tests_unified/
cp "$patchdir/README.md" UNIFIED_MULTIPORT.md
printf 'Multiport patch installed. Existing native libraries unchanged. Backup: %s\n' "$backup"
