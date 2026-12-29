#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Continue a LiteSolve-A PERF13 Vogel-Eaton run in a new sibling directory.

Run with the solver Python. The default selects the 28 December 5,000-step run.
--run points to a different completed segment. --check needs no GPU.
The driver changes are private to the worker process. No installation edits.
"""
import argparse
from datetime import datetime
import hashlib
import json
import linecache
import textwrap
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / 'Downloads'
DEFAULT = (DOWNLOADS / 'LiteSolve-A_Unified_results' / 'project_20261228_121452_897158'
           / 'runs' / 'solution_perf13_simple_20261228_133252_494756')
NATIVE_SHA = '0459e73253ebeace987b7cf40a369df42f113cc2a1dc371b13a1d6e353395b76'
DRIVER_SHA = 'b52677e202248572e8aaee41b82e8b9264b03713b878e120e4d9f4defcbe2349'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def app_dir(explicit):
    choices = [Path(explicit)] if explicit else [
        *([Path(os.environ['LITESOLVE_ROOT'])] if os.environ.get('LITESOLVE_ROOT') else []),
        HERE, HERE / 'LiteSolve-A_PERF13', DOWNLOADS / 'LiteSolve-A_PERF13', Path.cwd()]
    for root in choices:
        for app in (root.expanduser() / 'app', root.expanduser()):
            if (app / 'perf13/wall_sst/run_a4_adaptive.py').is_file():
                return app.resolve()
    raise ValueError('Use --app "$HOME/Downloads/LiteSolve-A_PERF13/app" to locate the extracted release.')


def read(path):
    return json.loads(path.read_text())


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def plan(src, add, expected=None):
    import numpy as np
    require(add >= 3, 'Allow at least 3 more iterations for the resident handoff.')
    cfg = read(src / 'case.json')
    for key, value in dict(backend='gpu', resident_engine='perf13', flow_solver='simple',
                           wall_normal='bf3', wall_sampling='centroid', tau_condition='strong',
                           turbulence_model='ktau_sst', perf5_mode=2).items():
        require(cfg.get(key) == value, f'Expected {key}={value} in the saved case.')
    require(cfg['benchmark_spec']['id'] in ('vogel_eaton_step','vogel_eaton_step_3h'), 'Select the PERF13 step benchmark.')
    require(not cfg.get('restart_checkpoint'), 'Unexpected pre-existing restart setting.')
    mesh = Path(cfg['mesh']).expanduser()
    cfg['mesh'] = str((src / mesh).resolve())
    cp = src / 'checkpoint.npz'
    sig = stamp(cp)
    with np.load(cp, allow_pickle=False) as z, np.load(cfg['mesh'], allow_pickle=False) as m:
        it = int(z['it'])
        require(it > 0 and (expected is None or expected == it),
                f'Expected iteration {expected}, found {it}. Wait for the correct saved field.')
        for key in ('turbulence_model','wall_sampling','tau_condition','wall_normal'):
            require(str(z[key]) == cfg[key], 'Checkpoint mismatch for '+key)
        for key, val in json.loads(str(z['physical_settings'])).items():
            require(cfg.get(key) == val, 'Checkpoint mismatch for '+key)
        base = z['residual_base']
        require(base.shape == (2,) and np.isfinite(base).all() and (base > 0).all(),
                'Missing or invalid original residual reference.')
        X = m['X']
        n, ne = len(X), len(m['E'])
        require(np.array_equal(z['X'], X), 'Checkpoint and mesh coordinates differ.')
        # The native driver orients negatively ordered tets before saving them.
        E = np.array(m['E'], dtype=np.int32, copy=True)
        prev_E = z['E']
        if not np.array_equal(E, prev_E):
            xn = X.astype(np.float64) / cfg['perf13_length_m']
            for start in range(0, ne, 65536):
                e = E[start:start+65536]
                neg = np.linalg.det((xn[e[:,1:]]-xn[e[:,:1]]).transpose(0,2,1)) < 0
                e[neg,1:3] = e[neg,1:3][:,::-1]
            require(np.array_equal(E, prev_E), 'Checkpoint and mesh connectivity differ.')
        inlet = np.unique(m['inlet_faces'])
        for key in ('u','p','k','tau','nut'):
            a = z[key]
            shape = (n,3) if key == 'u' else (n,)
            require(a.shape == shape and np.isfinite(a).all(), 'Invalid saved field '+key)
            if key in ('u','k','tau'):
                ref = m['inlet_velocity'][inlet] if key == 'u' else cfg['inlet_'+key]
                require(np.allclose(a[inlet], ref, rtol=3e-6, atol=1e-10),
                        'Inlet differs from checkpoint for '+key)
    rows = read(src / 'history.json')
    require(len(rows) == it and all(r['it'] == j for j,r in enumerate(rows,1)),
            'History and checkpoint iterations do not agree. Wait for the save to finish.')
    if (src / 'result.json').is_file():
        result = read(src / 'result.json')
        require(result['steps'] == it, 'Final result and checkpoint do not agree.')
        require(not result.get('converged'), 'This run is already marked converged.')
    else:
        require(it == cfg['outer_maxiter'], 'Previous segment has not finished. Wait for result.json.')
    require(sig == stamp(cp), 'Checkpoint changed during validation. Retry after completion.')
    cfg.update(previous_run=str(src), resume_at=it, outer_maxiter=it+add)
    print(f'VERIFIED  {it:,} iterations, {ne:,} tets, {n:,} nodes | residual reference {base.tolist()}',
          flush=True)
    print(f'CONTINUE  {it+1:,} to {it+add:,} | outer tolerance {cfg["outer_rtol"]} | '
          f'global tolerance {cfg.get("global_rtol")} | fixed {cfg.get("fixed_iterations",False)}',
          flush=True)
    return cfg, sig


def restore(cfg, units, X, E, inlet, bc, x, k, tau):
    """Map the SI fields back to the solver's dimensionless FP32 arrays."""
    import numpy as np
    out = Path(cfg['output'])
    n = len(X)
    vel = x[:3*n].reshape(3,n)
    ki, ti = k[inlet].copy(), tau[inlet].copy()
    with np.load(out / 'checkpoint.npz', allow_pickle=False) as z:
        require(int(z['it']) == cfg['resume_at'], 'Unexpected restart iteration.')
        require(np.array_equal(z['X'],X) and np.array_equal(z['E'],E), 'Mesh changed before restart.')
        vel[:] = z['u'].T / np.float32(units.speed)
        x[3*n:] = z['p'] / np.float32(units.speed**2)
        k[:] = z['k'] / np.float32(units.speed**2)
        tau[:] = z['tau'] / np.float32(units.time)
        nut = np.ascontiguousarray(z['nut'] / np.float32(units.viscosity), np.float32)
        base = tuple(map(float, z['residual_base']))
    # Eliminate possible single-precision roundoff at prescribed DOFs.
    vel[:,inlet] = bc.reshape(3,n)[:,inlet]
    k[inlet], tau[inlet] = ki, ti
    require(all(np.isfinite(v).all() for v in (x,k,tau,nut)), 'Nonfinite rescaled checkpoint.')
    rows = read(out / 'history.json')
    require(len(rows) == cfg['resume_at'] == rows[-1]['it'], 'Wrong starting history.')
    print('RESTORED u v w p k tau nut at', cfg['resume_at'], '| original residual base', base, flush=True)
    return rows, base, nut


def resume_audit(path):
    """Keep real-field cache checks and use a separate manufactured test fixture.

    Restarted k/tau may vary by orders of magnitude. The production bound
    from those fields is not a scale for an unrelated test shear. Reuse
    the same startup fields, scale, perturbation and tolerances that were
    used for the manufactured test on this mesh in the original run.
    """
    native = path.read_text()
    require(hashlib.sha256(native.encode()).hexdigest() == NATIVE_SHA,
            'Unexpected native PERF13 driver. Use the original LiteSolve-A_PERF13 release.')
    start = native.index(' def audit_perf3(')
    end = native.index(' def configure_perf4(',start)
    block = textwrap.dedent(native[start:end])
    edits = [
        ('def audit_perf3(self,u,nut,k,tau):',
         'def _resume_audit(self,u,nut,k,tau,fixture):', 1),
        ('probe=arr(shear_probe(self.x,u,k,tau))',
         'test_u,test_k,test_tau=fixture\n'
         '  test_scale=k_load_scale(self.x,self.cells[:,:4],test_k,test_tau)\n'
         '  print("PERF3_SHEAR_FIXTURE original startup fields | probe floor",'
         'FLOOR_FRACTION*test_scale,"| checkpoint floor",FLOOR_FRACTION*kscale,flush=True)\n'
         '  probe=arr(shear_probe(self.x,test_u,test_k,test_tau))', 1),
        ('self._scalar(probe,k,tau,0)', 'self._scalar(probe,test_k,test_tau,0)', 2),
        ('if float(np.linalg.norm(f))<=FLOOR_FRACTION*kscale:',
         'if not (FLOOR_FRACTION*test_scale < float(np.linalg.norm(f)) < np.inf):', 1),
    ]
    for old, new, count in edits:
        require(block.count(old)==count, 'Unexpected PERF3 audit layout at '+old)
        block = block.replace(old,new)
    return block


def driver_code(path):
    """Guard the exact release before adapting its fresh-start-only driver."""
    source = path.read_text()
    require(hashlib.sha256(source.encode()).hexdigest() == DRIVER_SHA,
            'Different PERF13 driver. Select the original LiteSolve-A_PERF13 release with --app.')
    def change(old, new, count=1):
        nonlocal source
        require(source.count(old) == count, 'Unexpected solver layout at '+old)
        source = source.replace(old, new)

    change('    source_iteration=0\n    nut=native.scalar(x[:3*n],k,tau,2)', '''    source_iteration=offset=cfg["resume_at"]
    # Preserve exact startup inputs only for the independent shear test.
    fixture=(x[:3*n].copy(),k.copy(),tau.copy()) if cfg.get("perf3_audit",True) and native.perf3_mode else None
    prior,saved_base,saved_nut=_restore(cfg,units,X_si,E,inlet,bc,x,k,tau)
    verify_inlet()
    # Initialize native projection data, then retain the relaxed checkpoint field.
    nut=native.scalar(x[:3*n],k,tau,2)
    nut[:]=saved_nut
    del saved_nut''')
    change('"fresh start"', '"continued from",offset')
    change("    if cfg.get('perf3_audit',True) and native.perf3_mode:native.audit_perf3(x[:3*n],nut,k,tau)",
           "    if fixture is not None:_resume_audit(native,x[:3*n],nut,k,tau,fixture)\n    del fixture")
    change('history=[];base=None;', 'history=[];base=saved_base;')
    change('fp_json(history)', 'fp_json(prior+history)', 2)
    change('source_iteration+step', 'step', 3)
    change("    if cfg.get('vtu_every',0)>0 and not cfg.get('restart_checkpoint'):save_vtu(0)\n", '')
    change('    for step in range(1,steps+1):',
           '    for step in range(offset+1,steps+1):\n        local_step=step-offset')
    # Rebuild CUDA/AMG state with two audited host steps and the audited handoff.
    # Output and diagnostic intervals stay on the absolute iteration clock.
    for expr, count in [('step==1',3), ('step==3',2), ('step>=3',2), ('step<4',1)]:
        change(expr, 'local_'+expr, count)
    change('if not (step>1 and due(step-1,', 'if local_step>1 and not (step>1 and due(step-1,')
    change('step>=20 and max(change,kc,tc)', 'step>=20 and local_step>=3 and max(change,kc,tc)', 2)
    change('CENTROID_NATIVE step=3', 'CENTROID_NATIVE segment_step=3')
    change('bootstrap_simple_steps=min(step,2)', '''previous_run=cfg["previous_run"],additional_steps=local_step,
             totals_scope="continuation",bootstrap_simple_steps=min(local_step,2)''')
    source += '\n\n' + resume_audit(path.with_name('native_a4_adaptive.py'))
    name = '<PERF13 continuation v2>'
    linecache.cache[name] = (len(source), None, source.splitlines(keepends=True), name)
    return compile(source, name, 'exec')


def seed(cfg, sig):
    src = Path(cfg['previous_run'])
    out = src.parent / ('solution_perf13_simple_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    cfg['output'] = str(out)
    out.mkdir()
    try:
        for name in ('history.json','checkpoint.npz'):
            shutil.copyfile(src / name, out / name)
        require(sig == stamp(src / 'checkpoint.npz'), 'Checkpoint changed while copying.')
        require(len(read(out / 'history.json')) == cfg['resume_at'], 'Source history changed while copying.')
        case = out / 'launch.case'
        case.write_text(json.dumps(cfg, indent=2, allow_nan=False)+'\n')
        shutil.copyfile(case, out / 'case.json')
    except Exception:
        for name in ('launch.case','case.json','history.json','checkpoint.npz'):
            (out / name).unlink(missing_ok=True)
        out.rmdir()
        raise
    return case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, help='Saved PERF13 run directory')
    p.add_argument('--app', type=Path, help='LiteSolve-A_PERF13 root or its app directory')
    p.add_argument('--add', type=int, default=5000, help='Maximum additional iterations')
    p.add_argument('--gpu', type=int, help='Override the original physical GPU index')
    p.add_argument('--check', action='store_true', help='Read-only validation, no CUDA required')
    p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    app = app_dir(a.app)
    sys.path.insert(0,str(app))
    from perf13 import runner
    code = driver_code(runner.WALL / 'run_a4_adaptive.py')
    if a.worker:
        sys.path.insert(0,str(runner.WALL))
        import run_a4_adaptive as engine
        engine._restore = restore
        exec(code, engine.__dict__)
        return runner.run_worker(a.worker)
    os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_DYNAMIC='false',
                      NODALS_RESIDENT_FGMRES='0')
    src = (a.run or DEFAULT).expanduser().resolve()
    print('SOURCE', src, flush=True)
    cfg, sig = plan(src, a.add, 5000 if a.run is None else None)
    gpu = a.gpu if a.gpu is not None else cfg.get('gpu_index',1)
    if a.check:
        print('PASS  Read-only check complete. Selected GPU',gpu)
        return 0
    os.environ['OMP_NUM_THREADS'] = str(cfg.get('host_threads',16))
    os.environ['PYTHONPATH'] = os.pathsep.join([str(app),os.environ.get('PYTHONPATH','')]).rstrip(os.pathsep)
    cfg.update(gpu_index=gpu, gpu_uuid=runner.device(gpu))
    case = seed(cfg, sig)
    out = case.parent
    print('OUTPUT',out,flush=True)
    print('Rebuilding numerical caches. The original run is untouched.',flush=True)
    from perf13.memory import sample_gpu
    cmd = [sys.executable,'-u',str(Path(__file__).resolve()),'--app',str(app),'--worker',str(case)]
    with (out / 'run.log').open('w') as log:
        print('CONTINUATION FROM',src,'AT',cfg['resume_at'],file=log,flush=True)
        with subprocess.Popen(cmd, cwd=app, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as proc, sample_gpu(cfg['gpu_uuid'],proc.pid,out,log):
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line)
                log.flush()
            rc = proc.wait()
    if rc in (0,3) and (out / 'result.json').is_file():
        r = read(out / 'result.json')
        print('CONVERGED' if r['converged'] else 'SAVED WITHOUT CONFIRMED CONVERGENCE',
              'at', r['steps'], '|',out / 'result.json',flush=True)
        return rc
    print('FAILED',rc,'see',out / 'run.log',flush=True)
    return rc or 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as e:
        sys.exit('PERF13 continuation stopped. '+str(e))
