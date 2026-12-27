#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Final named-boundary fast monolithic laminar regression.
Install beside run_unified.py AFTER the multiport and fast transient patches.
No modifications to solver source, native libraries or existing cases.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parent
TOL_PCT = 0.1  # Preserve original comparison threshold, in percent.


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load_mesh(path):
    with np.load(path) as f:
        return {k: f[k].copy() for k in f.files}


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid comparison arrays')
    return float(100 * np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))


def prepare_suite(folder, a):
    # Reuse the same verified case generators, not a newly meshed geometry.
    if a.suite in ('all', 'pipe'):
        from retest_pipe_rotation import mesh_pair
        p = folder / 'pipe_geometry'
        p.mkdir()
        base, Q = mesh_pair(ROOT, p, 'laminar')
        for label, tag, dt, end, tol in (
            ('pipe_small', 'straight', .05, .5, a.small_picard_rtol),
            ('pipe_rotated', 'rotated', 5., 50., 1e-3),
        ):
            mpath = p / 'meshes' / (tag + '.npz')
            m = load_mesh(mpath)
            cfg = dict(base, mesh=str(mpath))
            inames = [k for k, v in cfg['boundaries'].items() if v['type'] == 'velocity_inlet']
            if len(inames) != 1:
                raise ValueError('Expected the original single-inlet laminar pipe')
            x = m['X'][m['inlet_faces']]
            area = float(np.linalg.norm(np.cross(x[:,1]-x[:,0], x[:,2]-x[:,0]), axis=1).sum()/2)
            yield label, cfg, m, {inames[0]:area}, dt, end, tol
    if a.suite in ('all', 'multiport'):
        from retest_multiport import prepare
        for geometry in ('flat', 'curved-grouped'):
            p = folder / ('geometry_' + geometry)
            p.mkdir()
            opts = SimpleNamespace(suite='laminar', geometry=geometry, refine=1,
                                   rotate=False, outer=800, smoother='l1jacobi')
            bases, meshes, areas = prepare(p, opts)
            yield 'manifold_' + geometry, bases['laminar'], meshes['laminar'], areas, .2, 2., 1e-3


def audit_history(cfg, history, areas, state, mesh):
    nsteps = cfg['n_steps']
    if len(history) != nsteps:
        raise ValueError('Missing accepted steps')
    if not np.array_equal(state['E'], mesh['E']) or not np.array_equal(state['X'], mesh['X']):
        raise ValueError('Checkpoint mesh changed')
    if not np.isfinite(state['u']).all() or not np.isfinite(state['p']).all():
        raise ValueError('Nonfinite state')
    bcs = cfg['boundaries']
    ins = sorted(k for k, b in bcs.items() if b['type']=='velocity_inlet')
    outs = sorted(k for k, b in bcs.items() if b['type']=='pressure_outlet')
    if not ins or not outs:
        raise ValueError('Expected inlet and outlet patches')
    dp, flux, ierr, qout = [], [], [], []
    max_ratio = 0.
    for i, row in enumerate(history, 1):
        if row['it'] != i or row['bdf_order'] != (1 if i == 1 else 2):
            raise ValueError('Invalid BDF history')
        if not np.isclose(row['time'], i*cfg['dt'], rtol=1e-12, atol=1e-12):
            raise ValueError('Wrong accepted time')
        nums = [row[k] for k in ('step_r0','step_r','step_target','worst_linear_relative','dp')]
        if not np.isfinite(nums).all():
            raise ValueError('Nonfinite residual or pressure')
        target = max(cfg['picard_atol'], cfg['picard_rtol']*row['step_r0'])
        if not np.isclose(target, row['step_target'], rtol=1e-6, atol=1e-16):
            raise ValueError('Incorrect Picard target')
        if row['step_r'] > target*(1+1e-6) or not row['linear_converged'] or row['worst_linear_relative'] > cfg['fgmres_rtol']*(1+1e-6):
            raise ValueError('Accepted step missed solver tolerance')
        max_ratio = max(max_ratio, row['step_r']/target)
        ports = row['ports']
        if set(ports) != set(ins+outs):
            raise ValueError('Missing/extra port report')
        q = {k:float(ports[k]['flow_m3_s']) for k in ins+outs}
        if not np.isfinite(list(q.values())).all() or any(q[k] >= 0 for k in ins):
            raise ValueError('Invalid inlet or outlet flow')
        qin = -sum(q[k] for k in ins)
        flux.append(100*(sum(q[k] for k in outs)/qin-1))
        for k in ins:
            target = float(bcs[k].get('flow_m3_s', bcs[k]['speed_m_s']*areas[k]))
            ierr.append(abs(-q[k]/target-1)*100)
        dp.append(row['dp'])
        qout.append([q[k] for k in outs])
    wall = np.unique(mesh['wall_faces'])
    wall_max = float(np.max(abs(state['u'][wall])))
    result = dict(steps=nsteps, dp_Pa=float(dp[-1]), final_flux_pct=float(flux[-1]),
                  max_step_flux_pct=float(max(abs(np.asarray(flux)))),
                  max_inlet_error_pct=float(max(ierr)), wall_velocity_max=wall_max,
                  max_picard_target_ratio=float(max_ratio),
                  outlet_flows=dict(zip(outs, qout[-1])))
    issues = []
    if result['max_step_flux_pct'] >= TOL_PCT: issues.append('time-level flux imbalance')
    if result['max_inlet_error_pct'] > 1e-6: issues.append('inlet flux')
    if wall_max > 1e-12: issues.append('no-slip wall')
    if any(v<=0 for v in qout[-1]): issues.append('final outlet flow sign')
    return result, (np.asarray(dp), np.asarray(qout)), issues


def run_case(folder, label, mode, backend, base, mesh, areas, dt, end, tol, a, ref):
    name = f'{label}_{backend}_{mode}'
    cfg = dict(base, flow_model='laminar', bf3=False, wall_normal='bf3', wall_sampling='none',
               time_scheme='bdf2', dt=dt, n_steps=round(end/dt), backend=backend,
               flow_solver='fgmres', schur='simple', factorization='full', pcd_cleanup=False,
               transient_initial='rest', transient_relaxation=1., picard_rtol=tol, picard_atol=1e-10,
               picard_maxiter=25, fgmres_rtol=1e-3, fgmres_restart=32, fgmres_maxiter=240,
               coupled_momentum_sweeps=4, coupled_amg_cycles=1, coupled_amg_rebuild=10,
               unified_amg='nodals', unified_amg_smoother='l1jacobi', allow_linear_miss=False,
               audit_steady_assembly=True, vtu_every=1, live_monitor=False, fixed_iterations=False,
               transient_backend='assembled' if mode=='assembled' else 'fast_mono',
               fast_smoother='point', fast_restart=24, fast_refresh=0, fast_interp_width=2,
               fast_terminal_nodes=32, fast_cuda_graph=not a.no_graph, fast_audit=True,
               output=str(folder/'runs'/name))
    for key in ('restart_checkpoint', 'potential_initial_file'):
        cfg.pop(key,None)
    cfg['mesh'] = str((ROOT/Path(cfg['mesh']).expanduser()).resolve())
    path = folder/'cases'/(name+'.case')
    write(path,cfg)
    log = folder/'logs'/(name+'.log')
    row = dict(case=label, backend=backend, solver=mode, status='FAIL', dt=dt,
               picard_rtol=tol, fgmres_rtol=cfg['fgmres_rtol'], steps=None, picard=None,
               fg=None, dp_Pa=None, final_flux_pct=None, max_step_flux_pct=None,
               max_inlet_error_pct=None, wall_velocity_max=None, max_picard_target_ratio=None,
               outlet_flows=None, u_diff_pct=None, p_diff_pct=None, dp_history_diff_pct=None,
               outlet_history_diff_pct=None, coarse_builds=None, buffer_MiB=None,
               solve_seconds=None, wall_seconds=None, run=None, log=str(log), error=None)
    start = time.perf_counter(); out = None
    print('RUN', name, 'dt',dt,'Picard',tol, flush=True)
    with log.open('w') as f:
        proc = subprocess.Popen([sys.executable,'-u',str(ROOT/'run_unified.py'),str(path),
                                 '--backend',backend,'--threads',str(a.threads),'--gpu',str(a.gpu)],
                                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            f.write(line)
            f.flush()
            if line.startswith('OUTPUT '): out=Path(line[7:].strip())
            if line.startswith(('OUTPUT ','FAST_STEP','TRANSIENT_STEP','FAST_MONOLITHIC_SETUP',
                                'STEP_REJECTED','FAILED','RESULT','Traceback','RuntimeError','ValueError')):
                print(line,end='',flush=True)
        rc=proc.wait()
    row['wall_seconds']=time.perf_counter()-start
    row['run']=str(out) if out else None
    try:
        if rc != 0 or out is None: raise RuntimeError(f'Solver exit {rc}; inspect log')
        d=read(out/'result.json');h=read(out/'history.json');state=load_mesh(out/'checkpoint.npz')
        if not d['converged']: raise RuntimeError('Solver did not converge')
        metrics,hist,issues=audit_history(cfg,h,areas,state,mesh)
        row.update(metrics,picard=d['total_picard'],fg=d['total_fgmres'],coarse_builds=d.get('coarse_builds'),
                   buffer_MiB=d.get('fast_buffer_MiB'),solve_seconds=d['seconds'])
        if ref is None and mode=='assembled' and not issues:
            ref=(state,hist)
        if ref is None: issues.append('No passing assembled reference')
        else:
            s0,h0=ref
            row.update(u_diff_pct=rel(state['u'],s0['u']),p_diff_pct=rel(state['p'],s0['p']),
                       dp_history_diff_pct=rel(hist[0],h0[0]),
                       outlet_history_diff_pct=max(rel(hist[1][:,i],h0[1][:,i]) for i in range(hist[1].shape[1])))
            for key in ('u_diff_pct','p_diff_pct','dp_history_diff_pct','outlet_history_diff_pct'):
                if row[key]>=TOL_PCT: issues.append(key)
        row['status']='CHECK' if issues else 'PASS';row['error']='; '.join(issues) if issues else None
    except Exception as e:
        row['error']=str(e)
    print('FINAL_RESULT',json.dumps(row,allow_nan=False),flush=True)
    return row,ref


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['all','pipe','multiport'],default='all')
    p.add_argument('--backend',choices=['both','cpu','gpu'],default='both')
    p.add_argument('--threads',type=int,default=16);p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--small-picard-rtol',type=float,default=1e-4)
    p.add_argument('--no-graph',action='store_true',help='Diagnostic: disable CUDA graph capture')
    a=p.parse_args()
    if not 0<a.small_picard_rtol<1 or a.threads<1:p.error('Invalid solver controls')
    folder=ROOT/'results_unified'/('fast_final_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    for sub in ('cases','logs','runs'):(folder/sub).mkdir(parents=True,exist_ok=True)
    rows=[]
    for label,cfg,m,areas,dt,end,tol in prepare_suite(folder,a):
        ref=None
        for backend in (('cpu','gpu') if a.backend=='both' else (a.backend,)):
            for mode in ('assembled','point'):
                row,ref=run_case(folder,label,mode,backend,cfg,m,areas,dt,end,tol,a,ref)
                rows.append(row)
                with (folder/'summary.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                write(folder/'summary.json',rows)
    print('\nSUMMARY',folder/'summary.csv',flush=True)
    for r in rows:
        print(r['case'],r['backend'],r['solver'],r['status'],'steps',r['steps'],'Pic',r['picard'],'FG',r['fg'],
              'dp',r['dp_Pa'],'max_flux%',r['max_step_flux_pct'],'u_diff%',r['u_diff_pct'],'p_diff%',r['p_diff_pct'],
              'history_dp%',r['dp_history_diff_pct'],'outlet_history%',r['outlet_history_diff_pct'],
              'wall_U',r['wall_velocity_max'],'coarse_builds',r['coarse_builds'],'MiB',r['buffer_MiB'],
              's',r['solve_seconds'],'wall_s',r['wall_seconds'],'error',r['error'],flush=True)
    print('TOTAL',len(rows),'runs;',sum(r['status']=='PASS' for r in rows),'passed',flush=True)
    return 0 if rows and all(r['status']=='PASS' for r in rows) else 3

if __name__=='__main__':sys.exit(main())
