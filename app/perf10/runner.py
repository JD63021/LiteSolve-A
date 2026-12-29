# SPDX-License-Identifier: GPL-3.0-or-later
"""Native Windows runner for NodalS PERF10 SIMPLE and resident FGMRES."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from perf13.runner import _adapter, load_case, device
from perf13.memory import sample_gpu
from lite_runtime import ROOT, WINDOWS

HERE = Path(__file__).resolve().parent
WALL = HERE/'wall_sst'
PIN = '19353e263bfb1c95a68335bc79fbb52c711146a5'


def configure(case, threads=8, check_mesh=True):
    if not 1 <= threads <= 256:
        raise ValueError('Choose 1 to 256 host threads')
    if case.get('resident_engine')!='perf10' or case.get('flow_solver') not in ('simple','fgmres'):
        raise ValueError('Select PERF10 in Physics & solver, then prepare the case again.')
    if case.get('resident_linear',case['flow_solver'])!=case['flow_solver']:
        raise ValueError('PERF10 solver selection changed. Prepare the case again.')
    if case.get('fixed_iterations') or case.get('allow_linear_miss') or case.get('perf11_fp32'):
        raise ValueError('Use a steady PERF10 case with convergence checks and FP64 global fields.')
    policy=_adapter()
    policy.validate(case,check_mesh)
    cfg=policy.translated(case)
    cfg.update(resident_engine='perf10',field_precision='float64',perf10_source=PIN,
               cpu_threads=threads,host_threads=threads,wall_threads=threads)
    for key in ('graddiv','supg','pspg'):
        cfg.setdefault(key,1.)
    # The two GPU solvers have different validation rules in same-named modules.
    from .wall_sst.run_wall_sst import resolve
    return resolve(cfg)


def run_worker(path):
    cfg=json.loads(path.read_text(encoding='utf-8'))
    if cfg.get('resident_engine')!='perf10' or cfg.get('field_precision')!='float64':
        raise ValueError('Invalid PERF10 worker case')
    sys.path.insert(0,str(WALL))
    import run_a4_adaptive
    return run_a4_adaptive.run(cfg)


def main(argv=None,on_output=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path)
    parser.add_argument('--solver-root',type=Path)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--outer',type=int)
    parser.add_argument('--check',action='store_true',help='Validate mesh and case without building or solving')
    args=parser.parse_args(argv)
    case=load_case(args.case,args.solver_root)
    if args.outer is not None:
        case['outer_maxiter']=args.outer
    cfg=configure(case,args.threads)
    import numpy as np
    with np.load(cfg['mesh'],allow_pickle=False) as mesh:
        n,ne=len(mesh['X']),len(mesh['E'])
    mode=cfg['resident_linear']
    print(f'PERF10 {mode.upper()} | {ne:,} tets | {n:,} nodes | FP64 global fields and matrices',flush=True)
    print('Invariant Bazilevs, symmetric degree-6 wall quadrature, BF3 centroid k-tau SST',flush=True)
    if mode=='fgmres':
        print('SIMPLE steps 1 and 2, then coupled FGMRES with SIMPLE preconditioning',flush=True)
    if args.check:
        print('PERF10 case and named mesh validation PASS')
        return 0
    if not WINDOWS:
        raise RuntimeError('Use this PERF10 build with native Windows x64 Python.')
    uuid=device(args.gpu,engine='PERF10')
    prefix=Path(cfg['output'])
    out=prefix.with_name(prefix.name+'_perf10_'+mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    cfg.update(output=str(out),gpu_index=args.gpu,gpu_uuid=uuid)
    launch=out/'launch.case'
    launch.write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    shutil.copyfile(launch,out/'case.json')
    print('OUTPUT',out,flush=True)
    if on_output is not None:
        on_output(out)
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS=str(args.threads),OMP_DYNAMIC='false',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NODALS_RESIDENT_FGMRES=str(int(mode=='fgmres')),
             NODALS_RESIDENT_FG_RESTART=str(int(cfg.get('fgmres_restart',24))),
             NODALS_RESIDENT_FG_CAP=str(int(cfg.get('fgmres_maxiter',240))),
             NODALS_RESIDENT_FG_TOL=str(float(cfg['fgmres_rtol'])))
    build=[sys.executable,'-u',str(ROOT/'windows/build_perf10.py'),'--arch',env['CUDA_ARCH']]
    solve=[sys.executable,'-u','-m','perf10.runner','--worker',str(launch)]
    with (out/'run.log').open('w',encoding='utf-8') as log:
        for cmd in (build,solve):
            with subprocess.Popen(cmd,cwd=HERE.parent,env=env,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as proc:
                from contextlib import nullcontext
                monitor=sample_gpu(uuid,proc.pid,out,log,engine='PERF10') if cmd is solve else nullcontext()
                with monitor:
                    for line in proc.stdout:
                        print(line,end='',flush=True)
                        log.write(line)
                        log.flush()
                    rc=proc.wait()
            if cmd is build and rc:
                print('PERF10 build failed. See',out/'run.log',flush=True)
                return rc
    if rc in (0,3) and (out/'result.json').is_file():
        print('RESULT',out/'result.json',flush=True)
        return rc
    print('FAILED',rc,'see',out/'run.log',flush=True)
    return rc or 1


if __name__=='__main__':
    if sys.argv[1:2]==['--worker']:
        sys.exit(run_worker(Path(sys.argv[2])))
    sys.exit(main())
