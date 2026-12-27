#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Same-mesh, fixed-iteration timing and separately optional convergence runs."""
import argparse,json,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--case',type=Path,default=ROOT/'cases_unified/rans_pipe.case');p.add_argument('--gpu',type=int,default=1);p.add_argument('--threads',type=int,default=16);p.add_argument('--outer',type=int,default=50);p.add_argument('--converge',action='store_true');a=p.parse_args()
 c=json.loads(a.case.read_text());c.update(mesh=str((ROOT/Path(c['mesh'])).resolve()),backend='gpu',flow_model='rans',time_scheme='steady',wall_normal='bf3',wall_sampling='centroid',schur='simple',factorization='full',pcd_cleanup=False,initialization='mesh',outer_maxiter=a.outer,report_every=10,vtu_every=0 if not a.converge else 50,checkpoint_every=50,fixed_iterations=not a.converge);c.pop('restart_checkpoint',None)
 out=ROOT/'results_unified'/('resident_compare_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True);rows=[];ne=len(np.load(c['mesh'])['E'])
 for engine,mode in [('assembled','simple'),('perf10','simple'),('assembled','fgmres'),('perf10','fgmres')]:
  d=dict(c,flow_solver=mode,output=str(out/(engine+'_'+mode)));d.pop('resident_engine',None);d.pop('resident_linear',None)
  if engine=='perf10':d['resident_engine']='perf10'
  f=out/(engine+'_'+mode+'.case');f.write_text(json.dumps(d,indent=2));log=f.with_suffix('.log');start=time.perf_counter();path=None
  proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'run_unified.py'),str(f),'--gpu',str(a.gpu),'--threads',str(a.threads)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  with log.open('w') as stream:
   for l in proc.stdout:
    stream.write(l);stream.flush()
    if l.startswith('OUTPUT '):path=Path(l[7:].strip())
    if l.startswith(('COUPLED ','DCC outer=','RESIDENT_FGMRES','RESULT','FAILED')):print(l.rstrip(),flush=True)
  rc=proc.wait();elapsed=time.perf_counter()-start
  if rc not in (0,3) or path is None or not (path/'result.json').is_file():rows.append(dict(engine=engine,mode=mode,status='FAIL',log=str(log)));continue
  r=json.loads((path/'result.json').read_text());h=json.loads((path/'history.json').read_text());prod=[v['production_seconds'] for v in h[5:] if 'production_seconds' in v];ms=1000*statistics.median(prod) if prod else None
  status=('PASS' if r.get('converged') else 'NOT_CONVERGED') if a.converge else ('COMPLETE_FIXED' if r.get('steps')==a.outer else 'CHECK')
  rows.append(dict(engine=engine,mode=mode,status=status,tets=ne,steps=r['steps'],FG=r.get('total_fgmres'),production_ms=ms,MIUPS=ne/(1000*ms) if ms else None,wall_s=elapsed,dp_Pa=r.get('dp_Pa',float(r.get('dp',0))*float(d.get('density',1.))),mom=r.get('final_mom_rtol'),cont=r.get('final_cont_rtol'),flux_pct=r.get('outlet_flux_error_pct'),yplus=r.get('yp'),result=str(path)))
 (out/'summary.json').write_text(json.dumps(rows,indent=2));print('\nSUMMARY',out/'summary.json');
 for r in rows:print(json.dumps(r),flush=True)
if __name__=='__main__':main()
