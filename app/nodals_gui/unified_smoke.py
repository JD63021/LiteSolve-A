# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the GUI's exact non-Qt bridge against the installed backend."""
import argparse,datetime,sys,subprocess
from pathlib import Path
from .unified_core import read,write
from .unified_mesh import benchmark
from .unified_bridge import prepare

def main():
    p=argparse.ArgumentParser();p.add_argument('--solver-root',default=str(Path.home()/'NodalS_UNIFIED_STAGE1/turbulence/nodals_lite'));p.add_argument('--backend',choices=['cpu','gpu'],default='gpu');p.add_argument('--gpu',type=int,default=1);p.add_argument('--threads',type=int,default=16);p.add_argument('--prepare-only',action='store_true');p.add_argument('--out',default=str(Path.home()/'Downloads/LiteSolve-A_Unified_results'));a=p.parse_args();root=Path(a.solver_root).resolve();out=Path(a.out).expanduser().resolve()/('bridge_smoke_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    for mode,scheme in [('simple_full','steady'),('fast','bdf2')]:
        project=out/mode;project.mkdir();benchmark(dict(solver_root=str(root),benchmark='laminar'),project);meta=read(project/'geometry.json');assign={};conditions={}
        for f in meta['faces']:
            n=f['id'];group='wall' if f['suggested']=='wall' else n;assign[n]=group;b=f['bc'];conditions[group]=dict(type=f['suggested'],speed=b.get('speed_m_s',.2),pressure=b.get('pressure_Pa',0.),k=b.get('k',.001),omega=b.get('omega',1.))
        write(project/'prepare.json',dict(settings=dict(physics='laminar',scheme=scheme,mode=mode,backend=a.backend,threads=a.threads,gpu=a.gpu,dt=5,end=50,nu=.01,density=1.,picard_tol=1e-3),assignments=assign,conditions=conditions));prepare(root,project)
        if not a.prepare_only:
            rc=subprocess.run([sys.executable,'-u',str(root/'run_unified.py'),str(project/'model.case'),'--backend',a.backend,'--threads',str(a.threads),'--gpu',str(a.gpu)],cwd=root).returncode
            if rc!=0:raise SystemExit(f'FAIL {mode}: return code {rc}')
    print('GUI_BRIDGE_SMOKE_PASS',out,flush=True)
if __name__=='__main__':main()
