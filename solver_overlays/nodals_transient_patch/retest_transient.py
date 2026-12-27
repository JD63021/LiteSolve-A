#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare transient solvers on the same mesh and accepted physical times."""
import argparse,csv,datetime,json,subprocess,sys,time
from pathlib import Path
import numpy as np
from prepare_transient import prepare,ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['both','cpu','gpu'],default='both');p.add_argument('--threads',type=int,default=16);p.add_argument('--gpu',type=int,default=1);p.add_argument('--dt',type=float,default=5.);p.add_argument('--end-time',type=float,default=50.);p.add_argument('--scheme',choices=['bdf1','bdf2'],default='bdf2');p.add_argument('--smoother',choices=['l1jacobi','mcgs','both'],default='l1jacobi');p.add_argument('--amg',choices=['nodals','pyamg'],default='nodals');p.add_argument('--include-pure-pcd',action='store_true');p.add_argument('--force-cases',action='store_true');a=p.parse_args()
    cases=prepare(a.dt,a.end_time,a.scheme,a.force_cases);modes=['simple','hybrid']+(['pure_pcd'] if a.include_pure_pcd else []);backends=['cpu','gpu'] if a.backend=='both' else [a.backend];smoothers=['l1jacobi','mcgs'] if a.smoother=='both' else [a.smoother]
    folder=ROOT/'results_unified'/('transient_comparison_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir(parents=True);rows=[];ref=None
    for backend in backends:
        for smoother in smoothers:
            for mode in modes:
                case=cases[mode];tag=f'{backend}_{smoother}_{mode}';cmd=[sys.executable,'-u',str(ROOT/'run_unified.py'),str(case),'--backend',backend,'--threads',str(a.threads),'--gpu',str(a.gpu),'--amg',a.amg,'--amg-smoother',smoother];out=None;t=time.perf_counter()
                print('\nRUN',tag,flush=True)
                with (folder/f'{tag}.log').open('w') as f:
                    proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                    for line in proc.stdout:
                        f.write(line);f.flush()
                        if line.startswith('OUTPUT '):out=Path(line.strip()[7:])
                        if line.startswith(('OUTPUT ','TRANSIENT_CONFIG','TRANSIENT_STEADY_PARITY','TRANSIENT_STEP','FAILED','RESULT','STEP_REJECTED','Traceback','RuntimeError')):print(line,end='',flush=True)
                    rc=proc.wait()
                r=dict(backend=backend,smoother=smoother,solver=mode,status='FAIL',steps=0,time=0.,picard=0,fg=0,max_picard=0,max_step_rel=0.,dp_Pa=None,gradient_Pa_m=None,center_bulk=None,flux_pct=None,solve_s=None,wall_s=time.perf_counter()-t,velocity_diff_pct=None,pressure_diff_pct=None,run=str(out or ''))
                if out and (out/'result.json').exists():
                    d=json.loads((out/'result.json').read_text());h=json.loads((out/'history.json').read_text());ok=rc==0 and d.get('converged',False) and len(h)==json.loads(case.read_text())['n_steps'] and all(x['step_r']<=x['step_target'] and x['linear_converged'] for x in h)
                    r.update(status='PASS' if ok else 'FAIL',steps=len(h),time=d['time'],picard=d['total_picard'],fg=d['total_fgmres'],max_picard=max(x['picard_iterations'] for x in h),max_step_rel=max(x['step_rel'] for x in h),dp_Pa=d['dp'],gradient_Pa_m=d.get('developed_pressure_gradient'),center_bulk=d.get('center_bulk'),flux_pct=d['outlet_flux_error_pct'],solve_s=d['seconds'])
                    if ok:
                        with np.load(out/'checkpoint.npz') as cp:state=(cp['X'],cp['E'],cp['u'],cp['p'],float(cp['time']))
                        if ref is None:ref=state
                        if np.array_equal(state[0],ref[0]) and np.array_equal(state[1],ref[1]) and np.isclose(state[4],ref[4]):
                            r['velocity_diff_pct']=float(100*np.linalg.norm(state[2]-ref[2])/max(np.linalg.norm(ref[2]),1e-30));r['pressure_diff_pct']=float(100*np.linalg.norm(state[3]-ref[3])/max(np.linalg.norm(ref[3]),1e-30))
                elif out and (out/'failure.json').exists():
                    d=json.loads((out/'failure.json').read_text());r.update(steps=d['accepted_steps'],time=d['last_accepted_time'])
                rows.append(r)
                with (folder/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('\nSUMMARY',folder/'summary.csv',flush=True)
    for r in rows:print(r['backend'],r['smoother'],r['solver'],r['status'],'steps',r['steps'],'t',r['time'],'Pic',r['picard'],'FG',r['fg'],'dp',r['dp_Pa'],'center/Ub',r['center_bulk'],'flux%',r['flux_pct'],'u_diff%',r['velocity_diff_pct'],'p_diff%',r['pressure_diff_pct'],'s',r['solve_s'],flush=True)
    if any(r['status']!='PASS' for r in rows):sys.exit(3)
if __name__=='__main__':main()
