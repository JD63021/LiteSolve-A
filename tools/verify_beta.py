#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Source-chain checks and host-side regression suite for the beta snapshot."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SEQUENCE = ('nodals_lite_stage1', 'pcd_aux_pcg_patch', 'nodals_amg_patch',
            'nodals_transient_patch', 'nodals_dcc_patch', 'nodals_multiport_patch',
            'nodals_fast_transient_patch')


def check_chain():
    files = {}
    count = 0
    for name in SEQUENCE:
        stage = ROOT/'solver_overlays'/name
        for checks in stage.glob('*.sha256'):
            for line in checks.read_text().splitlines():
                expected, rel = line.split(None, 1)
                rel = rel.strip()
                f = files.get(rel)
                if f is None or hashlib.sha256(f.read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f'Predecessor mismatch: {name}/{rel}')
                count += 1
        for f in (*stage.glob('*.py'), *stage.glob('*.sh')):
            files[f.name] = f
        for f in (stage/'unified').rglob('*'):
            if f.is_file():
                files[str(f.relative_to(stage))] = f
    print('Source predecessor checks passed:', count, flush=True)


def main():
    check_chain()
    for f in ROOT.rglob('*.py'):
        if not any(x.startswith('.') for x in f.relative_to(ROOT).parts):
            compile(f.read_text(), str(f), 'exec')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1')
    paths = [ROOT/'app', ROOT/'installers', ROOT/'installers/resident/resident']
    env['PYTHONPATH'] = os.pathsep.join(map(str, paths))
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT/'tests/gui'), '-v'], cwd=ROOT, env=env, check=True)
    with tempfile.TemporaryDirectory(prefix='litesolve_beta_tests_') as d:
        for f in sorted((ROOT/'tests/resident').glob('*.cpp')):
            exe = Path(d)/f.stem
            subprocess.run([os.environ.get('CXX','g++'), '-std=c++17', '-O2', '-I'+str(ROOT/'installers/resident/resident'), str(f), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)
    print('BETA HOST VALIDATION PASS', flush=True)


if __name__ == '__main__':
    main()
