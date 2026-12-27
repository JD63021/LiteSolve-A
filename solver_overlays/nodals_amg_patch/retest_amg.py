#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Repeat the previous pipe tests without changing original editable cases."""
from pathlib import Path
import argparse,ast,json,re,subprocess,sys,time,csv,datetime
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cpu','gpu','both'],default='gpu');p.add_argument('--gpu',type=int,default=1);p.add_argument('--threads',type=int,default=16);p.add_argument('--amg',choices=['nodals','pyamg'],default='nodals');p.add_argument('--smoother',choices=['l1jacobi','mcgs','jacobi','both'],default='both');p.add_argument('--suite',choices=['pipe','multiport','rans','all'],default='pipe');p.add_argument('--short',action='store_true',help='Only segregated, coupled SIMPLE-full and PCD-full');a=p.parse_args()
    backends=['cpu','gpu'] if a.backend=='both' else [a.backend];smoothers=['l1jacobi','mcgs'] if a.smoother=='both' else [a.smoother]
    cases=[]
    if a.suite in ('pipe','all'):cases.append(('laminar_pipe','laminar_pcd_pcg'))
    if a.suite in ('multiport','all'):cases.append(('laminar_multiport','laminar_multiport'))
    if a.suite in ('rans','all'):cases.extend([('rans_pipe','rans_pipe'),('rans_multiport','rans_multiport')])
    variants=[('simple','simple','full',False),('fgmres','simple','full',False),('fgmres','pcd','full',False)]
    if not a.short:variants=[variants[0],('fgmres','simple','lower',False),variants[1],('fgmres','pcd','lower',False),variants[2],('fgmres','pcd','full',True)]
    out=ROOT/'results_unified'/('amg_comparison_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True);rows=[]
    # For non-pipe PCD use copies with the same aux-PCG controls as the proven pipe.
    work=out/'cases';work.mkdir()
    for base,pcdcase in cases:
        c=json.loads((ROOT/'cases_unified'/f'{pcdcase}.case').read_text());c.update(pcd_aux_solver='pcg',pcd_aux_rtol=1e-7,pcd_aux_maxiter=500,fgmres_restart=60,fgmres_maxiter=240,pcd_cleanup=False,allow_linear_miss=False)
        pcdpath=work/f'{base}_pcd.case';pcdpath.write_text(json.dumps(c,indent=2)+'\n')
        for backend in backends:
            for sm in smoothers:
                for solver,schur,factor,cleanup in variants:
                    path=pcdpath if schur=='pcd' else ROOT/'cases_unified'/f'{base}.case'
                    cmd=[sys.executable,'-u',str(ROOT/'run_unified.py'),str(path),'--backend',backend,'--threads',str(a.threads),'--solver',solver,'--schur',schur,'--factor',factor,'--amg',a.amg,'--amg-smoother',sm]
                    if backend=='gpu':cmd+=['--gpu',str(a.gpu)]
                    if cleanup:cmd+=['--pcd-cleanup']
                    name='_'.join([base,backend,sm,solver,schur,factor,'cleanup' if cleanup else 'plain']);log=out/(name+'.log');print('\n===',name,'===',flush=True);t=time.perf_counter();run=None;fg=mass=lap=0
                    with log.open('w') as f:
                        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                        for line in proc.stdout:
                            print(line,end='',flush=True);f.write(line)
                            if line.startswith('OUTPUT '):run=Path(line.strip()[7:])
                            if line.startswith('COUPLED '):
                                m=re.search(r'\bFG=(\d+)',line)
                                if m:fg+=int(m[1])
                            if line.startswith('PCD_AUX_PCG '):
                                d=ast.literal_eval(line[len('PCD_AUX_PCG '):]);mass+=d['mass_total_it'];lap+=d['laplacian_total_it']
                        rc=proc.wait()
                    d=json.loads((run/'result.json').read_text()) if run and (run/'result.json').exists() else {}
                    h=json.loads((run/'history.json').read_text()) if run and (run/'history.json').exists() else []
                    last=h[-1] if h else {};row=dict(case=base,backend=backend,amg=a.amg,smoother=sm,solver=solver,schur=schur,factor=factor,cleanup=cleanup,converged=d.get('converged',False),exit_code=rc,outer=d.get('steps'),fgmres=fg,mass_pcg=mass,laplacian_pcg=lap,momentum=last.get('nonlinear_mom'),continuity=last.get('nonlinear_cont'),dp_Pa=last.get('dp_Pa'),flux_error_pct=last.get('outlet_flux_error_pct'),wall_seconds=round(time.perf_counter()-t,4),run=str(run or ''),log=str(log));rows.append(row)
                    with (out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
                    print('AMG_TEST',json.dumps(row),flush=True)
    print('\nSUMMARY',out/'summary.csv',flush=True)
    for r in rows:print(r['case'],r['backend'],r['smoother'],r['solver'],r['schur'],r['factor'],'cleanup',r['cleanup'],'PASS' if r['converged'] and r['exit_code']==0 else 'FAIL','outer',r['outer'],'FG',r['fgmres'],'Mpcg',r['mass_pcg'],'Kpcg',r['laplacian_pcg'],'s',r['wall_seconds'])
    return 0 if all(r['converged'] and r['exit_code']==0 for r in rows) else 3
if __name__=='__main__':sys.exit(main())
