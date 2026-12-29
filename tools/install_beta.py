#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fresh beta installation using the preserved, tested milestone installers."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / 'solver_overlays'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix', default=str(Path.home() / 'LiteSolve-A-beta-runtime'))
    p.add_argument('--solver-python', default=sys.executable)
    p.add_argument('--gui-python', default=sys.executable)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    prefix = Path(a.prefix).expanduser().resolve()
    # Preserve venv symlinks instead of resolving them to the system Python.
    solver_py = Path(os.path.abspath(os.path.expanduser(a.solver_python)))
    gui_py = Path(os.path.abspath(os.path.expanduser(a.gui_python)))
    if a.threads < 1 or a.gpu < 0:
        p.error('Threads must be positive and GPU index nonnegative.')
    if prefix.exists():
        p.error(f'Installation directory already exists: {prefix}. Choose a new prefix.')
    for py in (solver_py, gui_py):
        if not py.is_file():
            p.error(f'Python not found: {py}')
    env = dict(os.environ, PATH=str(solver_py.parent)+os.pathsep+os.environ.get('PATH',''),
               PYTHON=str(solver_py), CUDA_VISIBLE_DEVICES=str(a.gpu),
               OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env.setdefault('CUDA_ARCH', 'sm_86')
    env.setdefault('NVCC', 'nvcc')

    def run(*args, cwd=None):
        args = [str(x) for x in args]
        print('EXEC', ' '.join(args), flush=True)
        subprocess.run(args, cwd=cwd, env=env, check=True)

    prefix.mkdir(parents=True)
    checkout = prefix / 'NodalS_UNIFIED_STAGE1'
    solver = checkout / 'turbulence/nodals_lite'
    engine = prefix / 'NodalS_LITE_PERF10_RESIDENT'
    app = prefix / 'app'
    adaptive = prefix / 'NodalS_MultiPort'
    run('bash', PATCH/'nodals_lite_stage1/bootstrap.sh', checkout)
    run('bash', 'BUILD_UNIFIED.sh', 'both', cwd=solver)
    run(solver_py, 'prepare_cases.py', '--threads', a.threads, cwd=solver)
    run('bash', PATCH/'pcd_aux_pcg_patch/apply.sh', solver)
    for name in ('nodals_amg_patch', 'nodals_transient_patch', 'nodals_dcc_patch',
                 'nodals_multiport_patch', 'nodals_fast_transient_patch'):
        run('bash', PATCH/name/'apply.sh', solver, 'both')
    run(solver_py, 'prepare_transient.py', cwd=solver)
    for name in ('retest_pipe_rotation.py', 'retest_fast_final.py'):
        shutil.copy2(ROOT/'tools'/name, solver/name)
    shutil.copytree(ROOT/'app', app, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT/'legacy_adaptive', adaptive, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT/'installers/resident/resident/run_resident.py',app/'perf13/resident_policy.py')
    # The original M4.1 gate stages the M1–M3 tests and its own resident tests.
    t = app/'unified_gui_tests'
    t.mkdir()
    for name in ('test_contract.py', 'test_surface.py', 'test_layers.py'):
        shutil.copy2(ROOT/'tests/gui'/name, t/name)
    run(gui_py, ROOT/'installers/resident/install.py', '--target', app,
        '--solver-root', solver, '--solver-python', solver_py, '--engine', engine,
        '--gpu', a.gpu, '--threads', a.threads)
    # Apply the exact M5 benchmark normalization change after the native gates.
    sys.path.insert(0, str(ROOT/'installers'))
    from patch_benchmark_residual import patch
    runner = engine/'turbulence/nodals_lite/wall_sst/run_a4_adaptive.py'
    new = patch(runner.read_text())
    compile(new, str(runner), 'exec')
    tmp = runner.with_name(runner.name+'.beta.tmp')
    tmp.write_text(new)
    tmp.replace(runner)
    # M4.1 installs only its two GUI files, which match the final snapshot. Restore
    # the complete final M5.2 GUI exactly and retain the validated engine paths.
    for f in (ROOT/'app/nodals_gui').glob('*.py'):
        shutil.copy2(f, app/'nodals_gui'/f.name)
    (prefix/'INSTALL_COMPLETE').write_text('LiteSolve-A v0.1.0-beta\n')
    print('\nINSTALLED', prefix)
    print('Unified solver folder:', solver)
    print('Adaptive MultiPort folder:', adaptive)
    print('Solver Python:', solver_py)
    print(f'Launch:\ncd "{app}"\nQT_QPA_PLATFORM=xcb "{gui_py}" -m nodals_gui')
    print('Choose the printed solver folders in the GUI. Set a separate Gmsh 5 mesher Python for boundary layers.')


if __name__ == '__main__':
    main()
