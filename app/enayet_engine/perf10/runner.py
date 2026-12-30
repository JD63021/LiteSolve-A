# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated CUDA PERF10 SIMPLE launcher for an existing LiteSolve named mesh."""
import argparse
from datetime import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WALL = HERE/'wall_sst'
def load_case(path, solver_root=None):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path/('model.case' if (path/'model.case').is_file() else 'case.json')
    c = json.loads(path.read_text())
    root = Path(solver_root).expanduser().resolve() if solver_root else path.parent
    c['mesh'] = str((root/Path(c['mesh']).expanduser()).resolve())
    if path.name in ('case.json','launch.case'):
        c['output'] = str(path.parent.parent/'solution')
    else:
        c['output'] = str((root/Path(c['output']).expanduser()).resolve())
    return c


def configure(c,threads=16,check_mesh=True):
    if not 1<=threads<=256:
        raise ValueError('Choose 1 to 256 threads')
    if (c.get('resident_engine'),c.get('flow_solver'))!=('perf10','simple') or c.get('perf11_fp32'):
        raise ValueError('Prepare a PERF10 SIMPLE case')
    if c.get('benchmark_spec',{}).get('id')!='enayet_vmfl030' or c.get('pg_mode','off')!='off':
        raise ValueError('PERF10 Enayet requires centroid Spalding without pressure correction')
    if type(c.get('integrated_budget',False)) is not bool or c.get('wf_alpha',0)!=0:
        raise ValueError('Choose original or integrated k production and destruction without blending')
    if c.get('fixed_iterations') or c.get('allow_linear_miss'):
        raise ValueError('Use a steady run with residual checks')
    # app/perf13 and enayet_engine/perf13 have different adapters.
    spec=importlib.util.spec_from_file_location('_enayet_policy',HERE.parent/'perf13'/'resident_policy.py')
    policy=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    from .wall_sst.run_wall_sst import resolve
    policy.validate(c,check_mesh)
    cfg=policy.translated(c)
    cfg['wall_production']='integrated' if cfg.get('integrated_budget') else 'WF0'
    cfg.update(field_precision='float64',perf10_source='19353e263bfb1c95a68335bc79fbb52c711146a5',
               cpu_threads=threads,host_threads=threads,wall_threads=threads,
               perf6_verify=True,perf3_audit=True,final_diagnostics=True,
               diagnostics_enabled=True,tau_condition='strong',tau_gamma=0.)
    for key in ('graddiv','supg','pspg'):
        cfg.setdefault(key,1.)
    return resolve(cfg)


def device(gpu):
    if gpu<0:
        raise ValueError('Choose a nonnegative GPU index')
    if not shutil.which('nvidia-smi'):
        raise RuntimeError('PERF10 needs an NVIDIA GPU with nvidia-smi available')
    props = subprocess.check_output(['nvidia-smi','-i',str(gpu),
           '--query-gpu=uuid,name,memory.free,memory.total','--format=csv,noheader,nounits'],
           text=True).strip()
    uuid,name,free,total = [v.strip() for v in props.split(',')]
    if not uuid.startswith('GPU-'):
        raise RuntimeError('Cannot identify the selected physical GPU')
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID')
    if 'CUDA_ARCH' not in os.environ:
        try:
            cap=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=compute_cap',
                '--format=csv,noheader,nounits'],text=True).strip().replace('.','')
        except subprocess.CalledProcessError:
            cap=''
        os.environ['CUDA_ARCH']='sm_'+(cap if cap.isdigit() else '86')
    if not os.environ.get('NVCC'):
        for nvcc in ('/usr/local/cuda-12.2/bin/nvcc','/usr/local/cuda/bin/nvcc','nvcc'):
            if shutil.which(nvcc):
                os.environ['NVCC']=shutil.which(nvcc)
                break
    for tool in (os.environ.get('NVCC','nvcc'),os.environ.get('CXX','g++')):
        if not shutil.which(tool):
            raise RuntimeError('Missing compiler '+tool+'. Set NVCC and CXX before launching.')
    print(f'PERF10 GPU {gpu} {name} • free {free} / {total} MiB • {os.environ["CUDA_ARCH"]}',flush=True)
    return uuid


def run_worker(case):
    cfg = json.loads(Path(case).read_text())
    if cfg.get('resident_engine')!='perf10' or cfg.get('stabilization_metric')!='invariant' or cfg.get('scalar_execution')!='split' or cfg.get('scalar_reconstruction')!='direct':
        raise ValueError('Incompatible PERF10 worker request')
    sys.path.insert(0,str(WALL))
    from build_support import prepare
    # Two GUI instances can start on separate GPUs while this copy is unbuilt.
    build = WALL/'build'
    build.mkdir(exist_ok=True)
    with (build/'.compile.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prepare(cfg,case)
        import run_a4_adaptive

    return run_a4_adaptive.run(cfg)


def main(argv=None,on_output=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path,help='Project directory, model.case or earlier resident run directory')
    parser.add_argument('--solver-root',type=Path)
    parser.add_argument('--gpu',type=int,default=1)
    parser.add_argument('--threads',type=int,default=16)
    parser.add_argument('--outer',type=int)
    parser.add_argument('--check',action='store_true',help='Validate the case and mesh without CUDA or output files')
    args=parser.parse_args(argv)
    os.environ.update(OMP_NUM_THREADS=str(args.threads),OMP_DYNAMIC='false',OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1',NODALS_RESIDENT_FGMRES='0')
    c=load_case(args.case,args.solver_root)
    if args.outer is not None:
        c['outer_maxiter']=args.outer
    cfg=configure(c,args.threads)
    import numpy as np
    with np.load(cfg['mesh'],allow_pickle=False) as m:
        n,ne=len(m['X']),len(m['E'])
    print(f'PERF10 SIMPLE • FP64 fields, mixed precision assembly • {ne:,} tets • {n:,} nodes • BF3 centroid k-tau SST',flush=True)
    model='Integrated production + destruction' if cfg.get('integrated_budget') else 'Original SST'
    print(f'PERF10 | Invariant Bazilevs metric | symmetric degree-6 wall quadrature | {model} | tau floor (s)',cfg['tau_floor_s'],flush=True)
    mapped=cfg.get('mapped_inlet')
    if mapped:
        with np.load(cfg['mesh']) as m:
            faces=m['inlet_faces']
            ids=np.unique(faces)
            coords=m['X'][ids]
        if not np.array_equal(ids,mapped['nodes']):raise ValueError('Inlet node mismatch')
        values=np.column_stack([mapped[key] for key in ('ux','k','tau')])
        if values.shape!=(len(ids),3) or not np.isfinite(values).all() or (values[:,1:]<=0).any():
            raise ValueError('Invalid mapped inlet values')
        local=np.searchsorted(ids,faces)
        a,b,d=coords[local].transpose(1,0,2)
        area=np.linalg.norm(np.cross(b-a,d-a),axis=1)/2
        bulk=np.average(values[local,0].mean(1),weights=area)
        np.testing.assert_allclose(bulk,43000*cfg['nu'],rtol=1e-11,atol=0)
        print('INLET',mapped['meta']['label'],'bulk',bulk,'Re',bulk/cfg['nu'],flush=True)
    if args.check:
        print('PERF10 case and named mesh validation PASS (no GPU solve)')
        return 0
    uuid=device(args.gpu)
    prefix=Path(cfg['output'])
    out=prefix.with_name(prefix.name+'_perf10_simple_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    if mapped:
        np.savetxt(out/'inlet.csv',np.column_stack((ids,coords,values)),delimiter=',',comments='',
                   header='node,x_m,y_m,z_m,Ux_m_s,k_m2_s2,tau_s',fmt=['%d']+['%.17g']*6)
    cfg.update(output=str(out),gpu_index=args.gpu,gpu_uuid=uuid)
    case=out/'launch.case'
    case.write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n')
    shutil.copyfile(case,out/'case.json')
    print('OUTPUT',out,flush=True)
    if on_output is not None:on_output(out)
    print('PERF10 builds isolated libraries on first use. CUDA startup checks run before the solve.',flush=True)
    from .memory import sample_gpu
    with (out/'run.log').open('w') as log:
        cmd=[sys.executable,'-u','-m','perf10.runner','--worker',str(case)]
        with subprocess.Popen(cmd,cwd=HERE.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc, sample_gpu(uuid,proc.pid,out,log):
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line)
                log.flush()
            rc=proc.wait()
    if rc in (0,3) and (out/'result.json').is_file():
        print('RESULT',out/'result.json',flush=True)
        return rc
    print('FAILED',rc,'see',out/'run.log',flush=True)
    return rc or 1


if __name__=='__main__':
    if sys.argv[1:2]==['--worker']:
        sys.exit(run_worker(sys.argv[2]))
    sys.exit(main())
