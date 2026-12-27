#!/usr/bin/env python3
"""Experimental CUDA adapter; host-side checks can run without CUDA."""
import os, sys, json, time, subprocess, signal
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('OMP_NUM_THREADS','4')
import gpu_solver as solver
from run import parser,config,write
from run_wall_sst import resolve
from dcc_geometry import setup,audit
from boundary_conditions import diagnostics
import numpy as np

def main():
    a=parser().parse_args()
    c,m=config(a.case,a.refine,a.curved,a.group,a.mesh)
    defaults=json.loads((Path(__file__).parent/'default_gpu.case').read_text())
    for key in ('nu','density','wall_normal','dcc_penalty','tau_condition','tau_gamma','boundary_conditions','inlet_k','inlet_tau','momentum_sweeps','momentum_damping','pressure_rtol','pressure_maxiter','pressure_relaxation','flow_relaxation','relaxation','amg_rebuild_every','vtu_every'):
        if key in c:defaults[key]=c[key]
    report=a.report if a.report is not None else c['report_every'];steps=a.steps if a.steps is not None else c['steps']
    if report<1 or steps<4:raise ValueError('GPU requires positive reporting interval and >=4 steps')
    out=(a.out or Path(__file__).resolve().parent.parent/'results'/('gpu_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
    defaults.update(outer_maxiter=steps,report_every=report,force_every=report,diagnostics_every=report,wall_audit_every=report,checkpoint_every=100,output=str(out),mesh=str(a.mesh or 'generated manifold'),resume_at=0,live_monitor=False,archive_checkpoints=False)
    cfg=resolve(defaults)
    g=setup(m);print('GPU ADAPTER HOST CHECK',len(g.X),'nodes',len(g.E),'tets',audit(g),flush=True)
    for r in diagnostics(m,g,m['inlet_velocity'],np.zeros(len(g.X)))['ports']:
        print('PORT',r,flush=True)
        if r['type']=='plug_normal':assert np.isclose(r['flux'],r['target_flux'],rtol=1e-12,atol=1e-14)
    if a.check:return 0
    os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    if 'CUDA_ARCH' not in os.environ:
        cap=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=compute_cap','--format=csv,noheader'],text=True).strip();os.environ['CUDA_ARCH']='sm_'+cap.replace('.','')
    out.mkdir(parents=True,exist_ok=False);casefile=out/'launch.case';write(casefile,cfg)
    from build_support import prepare
    prepare(cfg,casefile)
    from a4_scalar_fgs import install
    install(solver.Native,cfg)
    def stop(*args):solver.STOP=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    return solver.run(cfg,m)
if __name__=='__main__':sys.exit(main())
