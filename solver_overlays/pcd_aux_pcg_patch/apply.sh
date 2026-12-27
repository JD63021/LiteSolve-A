#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
patchdir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?Provide existing turbulence/nodals_lite directory}" && pwd)
cd "$root"
[[ -f run_unified.py && -d build && -f cases_unified/laminar_pipe.case ]]
# Refuse to overwrite any locally changed source, unless already patched.
if ! sha256sum -c "$patchdir/stage1.sha256"; then
  if cmp -s unified/coupled.py "$patchdir/unified/coupled.py" && cmp -s unified/native_linear.cpp "$patchdir/unified/native_linear.cpp"; then
    echo 'The exact patch source is already installed; rebuilding and testing.'
  else
    echo 'Stage 1 source has changed; refusing to overwrite. Preserve the local source and inspect the differences.' >&2
    exit 2
  fi
fi
stage=$(mktemp -d "$root/.pcd_aux_build.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/unified" "$stage/tests" "$stage/build"
cp unified/{__init__.py,pcd.py,ports_normal.py} "$stage/unified/"
cp "$patchdir"/unified/* "$stage/unified/"
cp "$patchdir"/tests/* "$stage/tests/"
${CXX:-g++} -O3 -std=c++17 -shared -fPIC -fopenmp "$stage/unified/native_linear.cpp" -o "$stage/build/libunified_cpu.so"
"${NVCC:-nvcc}" -O3 -std=c++17 -x cu -arch="${CUDA_ARCH:-sm_86}" -shared -Xcompiler=-fPIC "$stage/unified/native_linear.cpp" -o "$stage/build/libunified_gpu.so"
for backend in cpu gpu; do
  for script in test_coupled.py test_aux_pcg.py; do
    TEST_BACKEND="$backend" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "${PYTHON:-python3}" "$stage/tests/$script"
  done
done
backup="$root/backup_pcd_aux_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$backup/unified" "$backup/build" "$root/tests_unified"
for f in coupled.py native_linear.cpp; do cp -p "unified/$f" "$backup/unified/"; done
for f in libunified_cpu.so libunified_gpu.so; do cp -p "build/$f" "$backup/build/"; done
cp "$stage/unified/"{coupled.py,native_linear.cpp} unified/
cp "$stage/build/"{libunified_cpu.so,libunified_gpu.so} build/
cp "$patchdir/tests/test_aux_pcg.py" tests_unified/
"${PYTHON:-python3}" - <<'PY'
import json
from pathlib import Path
base=Path('cases_unified/laminar_pipe.case')
c=json.loads(base.read_text())
c.update(flow_solver='fgmres',schur='pcd',factorization='full',pcd_cleanup=False,pcd_aux_solver='pcg',pcd_aux_rtol=1e-7,pcd_aux_maxiter=500,fgmres_restart=60,fgmres_maxiter=240,fgmres_rtol=1e-3,allow_linear_miss=False)
p=Path(c['output']);c['output']=str(p.with_name('laminar_pipe_pcd_pcg'))
f=Path('cases_unified/laminar_pcd_pcg.case')
if f.exists():print('Existing case preserved:',f)
else:f.write_text(json.dumps(c,indent=2)+'\n');print('New case:',f)
PY
printf 'Patch installed; previous files backed up in %s\n' "$backup"
