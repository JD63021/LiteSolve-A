#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare resident TGV-based monolithic AMG against assembled transient SIMPLE."""
import argparse,csv,datetime,json,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def rel(a,b):return float(100*np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,default=ROOT/'cases_unified/laminar_pipe.case');p.add_argument('--backend',choices=['both','cpu','gpu'],default='both');p.add_argument('--threads',type=int,default=16);p.add_argument('--gpu',type=int,default=1);p.add_argument('--dt',type=float,default=5.);p.add_argument('--end-time',type=float,default=50.);p.add_argument('--scheme',choices=['bdf1','bdf2'],default='bdf2');p.add_argument('--smoother',choices=['all','point','block','asm'],default='all');p.add_argument('--restart',type=int,default=24);p.add_argument('--refresh',type=int,default=0);p.add_argument('--no-graph',action='store_true');p.add_argument('--no-audit',action='store_true');a=p.parse_args()
    if not np.isfinite([a.dt,a.end_time]).all() or min(a.dt,a.end_time)<=0 or not np.isclose(a.end_time/a.dt,round(a.end_time/a.dt),rtol=0,atol=1e-9):p.error('end-time must be a positive integer multiple of dt')
    base=json.loads(a.case.read_text());
    if base.get('flow_model')!='laminar':p.error('use an existing laminar case')
    for key in ('restart_checkpoint','potential_initial_file'):base.pop(key,None)
    folder=ROOT/'results_unified'/('fast_transient_comparison_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir(parents=True);(folder/'cases').mkdir();(folder/'logs').mkdir();rows=[];ref=None;refhist=None
    sm=['point','block','asm'] if a.smoother=='all' else [a.smoother]
    backends=['cpu','gpu'] if a.backend=='both' else [a.backend]
    for backend in backends:
        for mode in ['assembled']+sm:
            name=f'{backend}_{mode}';c=dict(base,time_scheme=a.scheme,dt=a.dt,n_steps=round(a.end_time/a.dt),flow_solver='fgmres',schur='simple',factorization='full',pcd_cleanup=False,transient_initial='rest',transient_relaxation=1.,picard_rtol=1e-3,picard_atol=1e-10,picard_maxiter=25,fgmres_rtol=1e-3,fgmres_restart=32,fgmres_maxiter=240,coupled_momentum_sweeps=4,coupled_amg_cycles=1,coupled_amg_rebuild=10,unified_amg='nodals',unified_amg_smoother='l1jacobi',allow_linear_miss=False,audit_steady_assembly=True,vtu_every=1,live_monitor=False,transient_backend='assembled' if mode=='assembled' else 'fast_mono',fast_smoother='block' if mode=='assembled' else mode,fast_restart=a.restart,fast_refresh=a.refresh,fast_interp_width=2,fast_terminal_nodes=32,fast_cuda_graph=not a.no_graph,fast_audit=not a.no_audit,output=str(folder/'runs'/name));c['mesh']=str((ROOT/Path(c['mesh']).expanduser()).resolve())
            path=folder/'cases'/f'{name}.case';path.write_text(json.dumps(c,indent=2)+'\n');out=None;t=time.perf_counter();log=folder/'logs'/f'{name}.log';print('RUN',name,flush=True)
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'run_unified.py'),str(path),'--backend',backend,'--threads',str(a.threads),'--gpu',str(a.gpu)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in proc.stdout:
                    f.write(line);f.flush()
                    if line.startswith('OUTPUT '):out=Path(line[7:].strip())
                    if line.startswith(('OUTPUT ','FAST_MONOLITHIC_SETUP','Coupled hierarchy','RAP level','FAST_STEP','TRANSIENT_STEP','FAILED','RESULT','Traceback','RuntimeError','ValueError')):print(line,end='',flush=True)
                code=proc.wait()
            row=dict(backend=backend,solver=mode,status='FAIL',steps=None,picard=None,fg=None,dp=None,center_bulk=None,flux_pct=None,u_diff_pct=None,p_diff_pct=None,dp_history_diff_pct=None,coarse_builds=None,buffer_MiB=None,solve_seconds=None,wall_seconds=time.perf_counter()-t,run=str(out or ''),log=str(log),error=None)
            try:
                if not out or not (out/'result.json').is_file():raise RuntimeError('No final result; inspect log')
                d=json.loads((out/'result.json').read_text());h=json.loads((out/'history.json').read_text());ok=code==0 and d['converged'] and len(h)==c['n_steps'] and all(z['step_r']<=z['step_target']*(1+1e-6) and z['linear_converged'] for z in h)
                with np.load(out/'checkpoint.npz') as cp:state=tuple(cp[k].copy() for k in ('X','E','u','p'))
                dp_hist=np.array([z['dp'] for z in h]);row.update(steps=len(h),picard=d['total_picard'],fg=d['total_fgmres'],dp=d['dp'],center_bulk=d.get('center_bulk'),flux_pct=d['outlet_flux_error_pct'],coarse_builds=d.get('coarse_builds'),buffer_MiB=d.get('fast_buffer_MiB'),solve_seconds=d['seconds'])
                if ok and ref is None and mode=='assembled':ref=state;refhist=dp_hist
                if ref is not None and ok:
                    if not np.array_equal(ref[0],state[0]) or not np.array_equal(ref[1],state[1]):raise ValueError('comparison mesh changed')
                    row.update(u_diff_pct=rel(state[2],ref[2]),p_diff_pct=rel(state[3],ref[3]),dp_history_diff_pct=rel(dp_hist,refhist))
                    ok=abs(row['flux_pct'])<.1 and max(row[k] for k in ('u_diff_pct','p_diff_pct','dp_history_diff_pct'))<.1
                else:ok=False
                row['status']='PASS' if ok else 'CHECK'
            except Exception as e:row['error']=str(e)
            rows.append(row)
            with (folder/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
    print('\nSUMMARY',folder/'summary.csv',flush=True)
    for r in rows:print(r['backend'],r['solver'],r['status'],'steps',r['steps'],'Pic',r['picard'],'FG',r['fg'],'dp',r['dp'],'flux%',r['flux_pct'],'u_diff%',r['u_diff_pct'],'p_diff%',r['p_diff_pct'],'history_dp%',r['dp_history_diff_pct'],'coarse_builds',r['coarse_builds'],'MiB',r['buffer_MiB'],'s',r['solve_seconds'],flush=True)
    print('TOTAL',len(rows),'runs;',sum(r['status']=='PASS' for r in rows),'passed',flush=True)
    return 0 if all(r['status']=='PASS' for r in rows) else 3
if __name__=='__main__':sys.exit(main())
