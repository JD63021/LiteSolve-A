#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Create editable transient cases on the existing validated pipe mesh."""
import argparse,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def prepare(dt=5.,end=50.,scheme='bdf2',force=False):
    if not math.isfinite(dt) or not math.isfinite(end) or dt<=0 or end<=0 or not math.isclose(end/dt,round(end/dt),rel_tol=0,abs_tol=1e-9):raise ValueError('end-time must be a positive integer multiple of dt')
    if scheme not in ('bdf1','bdf2'):raise ValueError('scheme must be bdf1 or bdf2')
    base=ROOT/'cases_unified/laminar_pipe.case';cfg=json.loads(base.read_text())
    if cfg['flow_model']!='laminar' or not (ROOT/Path(cfg['mesh']).expanduser()).exists():raise ValueError('Existing validated laminar pipe case/mesh required')
    prefix=f'laminar_transient_{scheme}_dt{dt:g}_t{end:g}'
    cases={}
    for mode in ('simple','hybrid','pure_pcd'):
        label=f'{prefix}_{mode}';path=ROOT/'cases_unified'/f'{label}.case';cases[mode]=path
        if path.exists() and not force:print('RETAIN',path,flush=True);continue
        c=dict(cfg);c.update(time_scheme=scheme,dt=dt,n_steps=int(round(end/dt)),flow_solver='fgmres',schur='simple' if mode=='simple' else 'pcd',factorization='full',pcd_cleanup=mode=='hybrid',pcd_aux_solver='pcg' if mode=='pure_pcd' else 'vcycle',pcd_aux_rtol=1e-7,pcd_aux_maxiter=500,transient_initial='rest',transient_relaxation=1.,picard_rtol=1e-3,picard_atol=1e-10,picard_maxiter=25,fgmres_rtol=1e-3,fgmres_restart=32,fgmres_maxiter=240,coupled_momentum_sweeps=4,coupled_amg_cycles=1,coupled_amg_rebuild=10,unified_amg='nodals',unified_amg_smoother='l1jacobi',allow_linear_miss=False,audit_steady_assembly=True,vtu_every=1,live_monitor=False,output=str(ROOT/'results_unified'/label))
        path.write_text(json.dumps(c,indent=2)+'\n');print('CASE',path,flush=True)
    return cases

def main():
    p=argparse.ArgumentParser();p.add_argument('--dt',type=float,default=5.);p.add_argument('--end-time',type=float,default=50.);p.add_argument('--scheme',choices=['bdf1','bdf2'],default='bdf2');p.add_argument('--force',action='store_true');a=p.parse_args();prepare(a.dt,a.end_time,a.scheme,a.force)
if __name__=='__main__':main()
