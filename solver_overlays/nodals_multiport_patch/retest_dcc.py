#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""DCC centroid RANS straight/rotated regressions; retain the original mesh."""
import argparse
import csv
import datetime as dtmod
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def load_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def rotation():
    # Same proper rotation used in the original prepare_cases.py.
    Q, _ = np.linalg.qr(np.array([[1., 2., 3.], [4., 2., -1.], [2., -3., 4.]]))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    assert np.allclose(Q.T @ Q, np.eye(3)) and np.linalg.det(Q) > 0
    return Q


def mesh_pair(root, folder, physics):
    src = root / 'cases_unified' / (physics + '_pipe.case')
    base = load_json(src)
    if not base or base.get('flow_model') != physics:
        raise RuntimeError(f'Missing/wrong case {src}; use the existing prepare_cases.py first')
    source = (root / Path(base['mesh']).expanduser()).resolve()
    with np.load(source) as f:
        m = {k: f[k] for k in f.files}
    if not {'X', 'E', 'axis', 'section_nodes', 'section_area', 'section_tri', 'section_s', 'diameter'} <= set(m):
        raise ValueError('The original pipe mesh with section metadata is required')
    if any('speed_m_s' not in b for b in base['boundaries'].values() if b['type'] == 'velocity_inlet'):
        raise ValueError('Use the existing automatic normal plug inlet case, not a Cartesian-vector inlet')
    Q = rotation()
    rot = m.copy()
    for key in ('X', 'inlet_velocity', 'initial_velocity'):
        if key in rot:
            rot[key] = rot[key] @ Q.T
    rot['axis'] = Q @ m['axis']
    # Connectivity, patch membership, section coordinates and areas unchanged.
    # Confirm signed element volumes are preserved by the rigid rotation.
    def det(x):
        return np.linalg.det((x[m['E'][:, 1:]] - x[m['E'][:, :1]]).transpose(0, 2, 1))
    d0, d1 = det(m['X']), det(rot['X'])
    if not np.all(d0 > 0) or not np.allclose(d0, d1, rtol=1e-9, atol=0):
        raise RuntimeError('Rotation changed element orientation or volume')
    meshes = folder / 'meshes'; meshes.mkdir()
    for tag, data in (('straight', m), ('rotated', rot)):
        np.savez(meshes / (tag + '.npz'), **data)
    write_json(folder / 'rotation.json', dict(Q=Q.tolist(), original_axis=m['axis'].tolist(), rotated_axis=rot['axis'].tolist(), nodes=len(m['X']), tets=len(m['E']), source=str(source)))
    print('PIPE_PAIR', physics, len(m['E']), 'tets', len(m['X']), 'nodes', 'axis', rot['axis'].tolist(), flush=True)
    return base, Q


def variant_list(a):
    # (label, solver, Schur, factor, cleanup, aux solver)
    seg = ('seg_simple', 'simple', 'simple', 'full', False, 'vcycle')
    lower = ('coupled_simple_lower', 'fgmres', 'simple', 'lower', False, 'vcycle')
    full = ('coupled_simple_full', 'fgmres', 'simple', 'full', False, 'vcycle')
    pcd_l = ('pure_pcd_lower', 'fgmres', 'pcd', 'lower', False, 'pcg')
    pcd_f = ('pure_pcd_full', 'fgmres', 'pcd', 'full', False, 'pcg')
    hybrid = ('hybrid_pcd_simple', 'fgmres', 'pcd', 'full', True, 'vcycle')
    if a.suite == 'rans':
        steady = [seg, full, hybrid] + ([lower, pcd_l, pcd_f] if a.full_rans else [])
        if a.segregated_only:steady=[seg]
        return [('steady', v) for v in steady]
    steady = [seg, lower, full, pcd_l, pcd_f, hybrid]
    transient = [full, hybrid] + ([pcd_f] if a.include_transient_pcd else [])
    return ([('steady', v) for v in steady] if a.laminar_mode != 'transient' else []) + ([(a.scheme, v) for v in transient] if a.laminar_mode != 'steady' else [])


def case_for(base, folder, geom, scheme, variant, backend, sm, a):
    label, solver, schur, factor, cleanup, aux = variant
    name = f'{a.suite}_{geom}_{scheme}_{backend}_{sm}_{label}'
    c = dict(base)
    c.update(mesh=str(folder / 'meshes' / (geom + '.npz')), output=str(folder / 'runs' / name),
             backend=backend, time_scheme=scheme, flow_solver=solver, schur=schur,
             factorization=factor, pcd_cleanup=cleanup, pcd_aux_solver=aux,
             pcd_aux_rtol=1e-7, pcd_aux_maxiter=500, coupled_amg_cycles=1,
             coupled_momentum_sweeps=4, coupled_amg_rebuild=10,
             fgmres_restart=60 if aux == 'pcg' else 24, fgmres_maxiter=240,
             fgmres_rtol=1e-3, allow_linear_miss=False, fixed_iterations=False,
             unified_amg='nodals', unified_amg_smoother=sm, live_monitor=False,
             cpu_threads=a.threads, host_threads=a.threads, wall_threads=a.threads)
    if a.suite == 'rans':
        c.update(wall_sampling='centroid', wall_normal='dcc', dcc_penalty=a.dcc_penalty, pipe50_diagnostics=True)
        if a.rans_outer is not None:
            c['outer_maxiter'] = a.rans_outer
    if scheme != 'steady':
        c.update(dt=a.dt, n_steps=round(a.end_time / a.dt), transient_initial='rest',
                 transient_relaxation=1., picard_rtol=1e-3, picard_atol=1e-10,
                 picard_maxiter=25, fgmres_restart=60 if aux == 'pcg' else 32,
                 audit_steady_assembly=True, vtu_every=1)
    path = folder / 'cases' / (name + '.case')
    write_json(path, c)
    return name, path, c


def run_one(root, folder, name, path, cfg, a):
    cmd = [sys.executable, '-u', str(root / 'run_unified.py'), str(path), '--backend', cfg['backend'], '--threads', str(a.threads), '--gpu', str(a.gpu), '--amg', 'nodals', '--amg-smoother', cfg['unified_amg_smoother']]
    out = None; fg = 0; started = time.perf_counter()
    log = folder / 'logs' / (name + '.log')
    print('RUN', name, flush=True)
    with log.open('w') as f:
        proc = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            f.write(line)
            if line.startswith('OUTPUT '):
                out = Path(line[7:].strip())
            if line.startswith('COUPLED '):
                match = re.search(r'\bFG=(\d+)', line)
                if match: fg += int(match[1])
            if line.startswith(('OUTPUT ', 'LAMINAR ', 'TRANSIENT_STEP', 'MOODY ', 'DCC outer=', 'DCC_GEOMETRY ', 'FAILED', 'RESULT', 'STEP_REJECTED', 'Traceback', 'RuntimeError', 'ValueError')):
                print(line, end='', flush=True)
        rc = proc.wait()
    row = dict(case=name, geometry='rotated' if '_rotated_' in name else 'straight', scheme=cfg['time_scheme'],
               backend=cfg['backend'], smoother=cfg['unified_amg_smoother'], solver=cfg['flow_solver'], schur=cfg['schur'], factor=cfg['factorization'], cleanup=cfg['pcd_cleanup'], status='FAIL', exit_code=rc, steps=None, picard=None, fg=fg, dp_Pa=None, grad_Pa_m=None, ref_error_pct=None, center_bulk=None, profile_l2_pct=None, flux_pct=None, section_flux_max_pct=None, yplus=None, f_wall=None, f_wall_error_pct=None, mom=None, cont=None, solve_s=None, wall_normal_max=None, wall_normal_rms=None, centroid_sample_error=None, wall_s=time.perf_counter()-started, run=str(out or ''), log=str(log), error=None)
    state = None; history = []
    if not out or not (out / 'result.json').is_file() or not (out / 'checkpoint.npz').is_file():
        row['error'] = 'Missing final result/checkpoint; inspect log'
        return row, state, history
    try:
        d = load_json(out / 'result.json'); history = load_json(out / 'history.json', [])
        last = history[-1] if history else {}
        with np.load(out / 'checkpoint.npz') as f:
            state = {k: f[k].copy() for k in ('X', 'E', 'u', 'p', 'k', 'tau', 'nut', 'u_physical_cells') if k in f}
            final_t = float(f['time']) if 'time' in f else None
        with np.load(cfg['mesh']) as f:
            mesh = {k: f[k] for k in ('X', 'E', 'axis', 'section_nodes', 'section_area', 'section_tri', 'section_s', 'diameter')}
        if not np.array_equal(state['E'], mesh['E']) or not np.allclose(state['X'], mesh['X'], rtol=0, atol=1e-13):
            raise ValueError('Checkpoint does not match generated mesh')
        if not all(np.isfinite(v).all() for v in state.values()):
            raise ValueError('Nonfinite checkpoint')
        X, U, p = state['X'], state['u'], state['p']
        if 'u_physical_cells' not in state or state['u_physical_cells'].shape!=(len(state['E']),4,3):raise ValueError('Missing physical DCC velocity trace')
        if d.get('wall_normal')!='dcc' or d.get('wall_sampling')!='centroid':raise ValueError('Not a DCC centroid run')
        row.update(wall_normal_max=d['max_abs_vertex_un'],wall_normal_rms=d['physical_un_rms'],centroid_sample_error=d['centroid_sample_max_abs'])
        if cfg['flow_model'] == 'rans' and not {'k', 'tau', 'nut'} <= state.keys():
            raise ValueError('Missing turbulence fields')
        ids, tri, area, s, axis = (mesh[k] for k in ('section_nodes', 'section_tri', 'section_area', 'section_s', 'axis'))
        rho, nu, D = float(cfg['density']), float(cfg['nu']), float(mesh['diameter'])
        pm = np.sum(p[ids][:, tri].mean(2) * area, axis=1) / area.sum()
        um = np.sum((U @ axis)[ids][:, tri].mean(2) * area, axis=1) / area.sum()
        ub = float(um[0]); Re = ub*D/nu
        if ub <= 0: raise ValueError('Nonpositive inlet bulk velocity')
        sel = (s >= .4*s[-1]) & (s <= .8*s[-1]); grad = float(-np.polyfit(s[sel], pm[sel], 1)[0]*rho)
        ix = len(ids)//2; plane = X[ids[ix]]; rad = np.linalg.norm(plane-plane.mean(0), axis=1); actual = (U@axis)[ids[ix]]
        center_node=ids[ix][np.argmin(rad)]
        center_velocity=(state['u_physical_cells'][state['E']==center_node]@axis).mean()
        if cfg['flow_model'] == 'laminar':
            ref = 32*rho*nu*ub/D**2; err = 100*(grad/ref-1)
            target = 2*ub*(1-(2*rad/D)**2)
            profile = 100*np.linalg.norm(actual-target)/np.linalg.norm(target)
        else:
            moody = .02
            for _ in range(50): moody = 1/(-2*np.log10(2.51/(Re*np.sqrt(moody))))**2
            err = 100*(2*D*grad/(rho*ub**2)/moody-1); profile = None
        row.update(steps=d.get('steps'), picard=d.get('total_picard'), fg=d.get('total_fgmres', fg), dp_Pa=float(rho*(pm[0]-pm[-1])), grad_Pa_m=grad, ref_error_pct=float(err), center_bulk=float(center_velocity/ub), profile_l2_pct=None if profile is None else float(profile), flux_pct=float(100*(um[-1]/ub-1)), section_flux_max_pct=float(100*np.max(abs(um/ub-1))), yplus=d.get('yp', last.get('yp')), f_wall=d.get('f_wall', last.get('f_wall')), f_wall_error_pct=d.get('wall_friction_error_pct', last.get('wall_friction_error_pct')), mom=d.get('final_mom_rtol', last.get('nonlinear_mom')), cont=d.get('final_cont_rtol', last.get('nonlinear_cont')), solve_s=d.get('seconds'))
        ok = rc == 0 and bool(d.get('converged')) and bool(history)
        if cfg['time_scheme'] != 'steady':
            ok &= len(history) == cfg['n_steps'] and final_t is not None and np.isclose(final_t, a.end_time)
            ok &= all(r.get('step_r', math.inf) <= r.get('step_target', -math.inf) and r.get('linear_converged', False) for r in history)
        elif cfg['flow_solver'] == 'fgmres':
            ok &= all(r.get('linear_converged', False) for r in history)
        ok &= all(np.isfinite(row[k]) and abs(row[k])<=1e-9*max(1.,float(np.max(abs(U)))) for k in ('wall_normal_max','wall_normal_rms','centroid_sample_error'))
        row['status'] = 'PASS' if ok else 'FAIL'
        if not ok: row['error'] = 'Run did not satisfy convergence/accepted-step checks'
    except Exception as exc:
        row['error'] = str(exc); row['status'] = 'FAIL'; state = None
    return row, state, history


def rel_pct(a, b):
    return float(100*np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def compare(a, Q, key, straight, rotated):
    r0, s0, h0 = straight; r1, s1, h1 = rotated
    p = dict(test=key, straight=r0['status'], rotated=r1['status'], status='FAIL', u_pct=None, p_pct=None, k_pct=None, tau_pct=None, nut_pct=None, dp_pct=None, gradient_pct=None, transient_dp_history_pct=None, error=None)
    if r0['status'] != 'PASS' or r1['status'] != 'PASS' or s0 is None or s1 is None:
        p['error'] = 'One or both CFD runs failed'; return p
    if not np.array_equal(s0['E'], s1['E']) or not np.allclose(s1['X'] @ Q, s0['X'], rtol=1e-11, atol=1e-12):
        p['error'] = 'Checkpoint rotation/topology mismatch'; return p
    p.update(u_pct=rel_pct(s1['u_physical_cells']@Q, s0['u_physical_cells']), p_pct=rel_pct(s1['p'], s0['p']), dp_pct=rel_pct(r1['dp_Pa'], r0['dp_Pa']), gradient_pct=rel_pct(r1['grad_Pa_m'], r0['grad_Pa_m']))
    for k in ('k', 'tau', 'nut'):
        if k in s0 and k in s1: p[k+'_pct'] = rel_pct(s1[k], s0[k])
    tol = a.rans_rotation_tol if a.suite == 'rans' else a.laminar_rotation_tol
    # Relative errors in percent. Coarse-grid physical error is kept distinct.
    checks = [p[k] <= tol for k in ('u_pct', 'p_pct', 'dp_pct', 'gradient_pct')]
    if a.suite == 'rans':
        checks += [p[k+'_pct'] is not None and p[k+'_pct'] <= a.rans_rotation_tol for k in ('k', 'tau', 'nut')]
    else:
        checks += [abs(r['ref_error_pct']) <= 5 and r['profile_l2_pct'] <= 5 for r in (r0, r1)]
        if r0['scheme'] != 'steady':
            if len(h0) == len(h1) and np.allclose([r['time'] for r in h0], [r['time'] for r in h1]):
                p['transient_dp_history_pct'] = rel_pct(np.array([r['dp'] for r in h1]), np.array([r['dp'] for r in h0]))
                checks.append(p['transient_dp_history_pct'] <= tol)
            else: checks.append(False)
    checks += [abs(r['flux_pct']) <= .1 for r in (r0, r1)]
    p['status'] = 'PASS' if all(checks) else 'CHECK'
    if p['status'] == 'CHECK': p['error'] = 'Both converged; accuracy/rotation threshold exceeded'
    return p


def csv_write(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--suite', choices=['rans'], default='rans')
    parser.add_argument('--backend', choices=['cpu', 'gpu', 'both'], default='both')
    parser.add_argument('--threads', type=int, default=16); parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--smoother', choices=['l1jacobi', 'mcgs', 'both'], default='l1jacobi')
    parser.add_argument('--laminar-mode', choices=['steady', 'transient', 'both'], default='both')
    parser.add_argument('--dt', type=float, default=5.); parser.add_argument('--end-time', type=float, default=50.)
    parser.add_argument('--scheme', choices=['bdf1', 'bdf2'], default='bdf2')
    parser.add_argument('--include-transient-pcd', action='store_true')
    parser.add_argument('--wall-sampling', choices=['centroid'], default='centroid')
    parser.add_argument('--dcc-penalty',type=float,default=4.)
    parser.add_argument('--segregated-only',action='store_true',help='Retest only the four previous segregated failures')
    parser.add_argument('--full-rans', action='store_true', help='Add SIMPLE lower and both pure PCD variants')
    parser.add_argument('--rans-outer', type=int)
    parser.add_argument('--laminar-rotation-tol', type=float, default=.1, help='Percent')
    parser.add_argument('--rans-rotation-tol', type=float, default=1., help='Percent')
    parser.add_argument('--prepare-only', action='store_true')
    a = parser.parse_args(); root = a.root.resolve()
    if a.dt <= 0 or a.end_time <= 0 or not math.isclose(a.end_time/a.dt, round(a.end_time/a.dt), rel_tol=0, abs_tol=1e-9): parser.error('end-time must be a positive integer multiple of dt')
    if not (root/'run_unified.py').is_file(): parser.error('Run from turbulence/nodals_lite or use --root')
    backends = ['cpu', 'gpu'] if a.backend == 'both' else [a.backend]
    smoothers = ['l1jacobi', 'mcgs'] if a.smoother == 'both' else [a.smoother]
    variants = variant_list(a)
    stamp = dtmod.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder = root/'results_unified'/f'rotation_dcc_{stamp}'
    folder.mkdir(parents=True); (folder/'cases').mkdir(); (folder/'logs').mkdir()
    base, Q = mesh_pair(root, folder, a.suite)
    jobs = []
    for scheme, variant in variants:
        for backend in backends:
            for sm in smoothers:
                pair = [case_for(base, folder, geom, scheme, variant, backend, sm, a) for geom in ('straight','rotated')]
                jobs.append((f'{scheme}_{backend}_{sm}_{variant[0]}', pair))
    print('SUITE', folder, 'runs', 2*len(jobs), flush=True)
    if a.prepare_only: return 0
    rows, pairs = [], []
    for key, job in jobs:
        pair = []
        for name, path, cfg in job:
            result = run_one(root, folder, name, path, cfg, a)
            pair.append(result); rows.append(result[0]); csv_write(folder/'summary.csv', rows)
        comparison = compare(a, Q, key, *pair); pairs.append(comparison); csv_write(folder/'rotation_summary.csv', pairs)
        print('PAIR', json.dumps(comparison), flush=True)
    print('\nSUMMARY', folder/'summary.csv', flush=True)
    for r in rows:
        print(r['case'], r['status'], 'steps', r['steps'], 'FG', r['fg'], 'dp', r['dp_Pa'], 'ref_err%', r['ref_error_pct'], 'flux%', r['flux_pct'], 'y+', r['yplus'], 'max_un',r['wall_normal_max'],'rms_un',r['wall_normal_rms'],'s', r['solve_s'], flush=True)
    print('\nROTATION SUMMARY', folder/'rotation_summary.csv', flush=True)
    for p in pairs:
        print(p['test'], p['status'], 'u_phys%', p['u_pct'], 'p%', p['p_pct'], 'dp%', p['dp_pct'], 'grad%', p['gradient_pct'], 'k%', p['k_pct'], 'tau%', p['tau_pct'], 'nut%', p['nut_pct'], 'history_dp%', p['transient_dp_history_pct'], flush=True)
    print('TOTAL', len(rows), 'CFD runs;', sum(r['status']=='PASS' for r in rows), 'converged;', sum(p['status']=='PASS' for p in pairs), '/', len(pairs), 'rotation pairs passed', flush=True)
    return 0 if all(p['status']=='PASS' for p in pairs) else 3


if __name__ == '__main__':
    sys.exit(main())
