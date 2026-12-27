#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
patchdir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?Provide existing turbulence/nodals_lite directory}" && pwd)
mode=${2:-both}
[[ "$mode" == both || "$mode" == cpu ]] || { echo 'usage: apply.sh directory [both|cpu]';exit 2; }
cd "$root"
while read -r expected rel; do
  test -s "$rel"; old=$(sha256sum "$rel" | awk '{print $1}');new=$(sha256sum "$patchdir/$rel"|awk '{print $1}')
  [[ "$old" == "$expected" || "$old" == "$new" ]] || { echo "Unexpected local edits: $rel; no files changed." >&2;exit 2; }
done < "$patchdir/previous.sha256"
for f in unified/transient_assembly.py build/libunified_transient_cpu.so tests_unified/test_transient.py cases_unified/laminar_pipe.case; do test -s "$f";done
if [[ "$mode" == both ]]; then test -s build/libunified_transient_gpu.so; fi
stage=$(mktemp -d "$root/.fast_mono_build.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"/{unified,tests,build}
cp unified/*.py "$stage/unified/"
cp -r "$patchdir/unified/fast_tgv" "$stage/unified/"
cp "$patchdir/unified/transient.py" "$stage/unified/"
cp "$patchdir/tests/test_fast_named.py" tests_unified/test_transient.py "$stage/tests/"
for f in build/libunified_transient_*.so; do ln -s "$root/$f" "$stage/build/$(basename "$f")";done
backends=(cpu);[[ "$mode" == cpu ]] || backends+=(gpu)
for backend in "${backends[@]}";do
  TEST_BACKEND="$backend" OMP_NUM_THREADS=4 OMP_DYNAMIC=false OPENBLAS_NUM_THREADS=1 "${PYTHON:-python3}" -u "$stage/tests/test_fast_named.py"
  args=();[[ "$backend" == cpu ]] || args+=(--gpu)
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "${PYTHON:-python3}" -u "$stage/unified/fast_tgv/verify.py" "${args[@]}"
done
backup="$root/backup_fast_mono_$(date +%Y%m%d_%H%M%S)_$$";mkdir -p "$backup/unified" tests_unified
cp -p run_unified.py "$backup/";cp -p unified/transient.py "$backup/unified/"
if [[ -d unified/fast_tgv ]];then mv unified/fast_tgv "$backup/unified/";fi
mv "$stage/unified/fast_tgv" unified/
cp "$patchdir/unified/transient.py" unified/;cp "$patchdir/run_unified.py" "$patchdir/retest_fast_transient.py" .
cp "$patchdir/tests/test_fast_named.py" tests_unified/
cp "$patchdir/README.md" UNIFIED_FAST_TRANSIENT.md
printf 'Fast monolithic transient backend installed; original assembled and RANS libraries unchanged. Backup: %s\n' "$backup"
