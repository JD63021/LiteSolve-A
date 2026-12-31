# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated CUDA PERF13 SIMPLE launcher for an existing LiteSolve named mesh."""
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
STEP = 'vogel_eaton_step'
SLIP_STEP = 'vogel_eaton_step_3h'


def _adapter():
    # Use the same named-face and physical boundary validation as PERF10.
    path = HERE.parents[1]/'installers/resident/resident/run_resident.py'
    if not path.is_file():
        path = HERE/'resident_policy.py'
    spec = importlib.util.spec_from_file_location('_lite_resident_policy', path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    return policy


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


def configure(c, threads=16, check_mesh=True):
    if not 1 <= threads <= 256:
        raise ValueError('Choose 1 to 256 host threads')
    if c.get('resident_engine') not in ('perf10','perf13') or c.get('flow_solver') != 'simple':
        raise ValueError('PERF13 accepts a prepared resident SIMPLE case. Use PERF10 for FGMRES.')
    if c.get('fixed_iterations') or c.get('allow_linear_miss'):
        raise ValueError('Use a steady GUI convergence run with an iteration limit.')
    policy = _adapter()
    policy.validate(c, check_mesh)
    cfg = policy.translated(c)
    cfg.update(resident_engine='perf13', resident_linear='simple', field_precision='float32',
               perf11_fp32=True, wall_quadrature='duffy_27_36', stabilization_metric='legacy',
               tau_condition='strong', tau_gamma=0., wall_audit_every=100,
               cpu_threads=threads, wall_threads=threads, host_threads=threads,
               perf6_verify=True, perf3_audit=True, final_diagnostics=True,
               diagnostics_enabled=True, force_every=max(1,int(c.get('report_every',10))),
               nonlinear_residual_every=max(1,int(c.get('report_every',10))))
    for key in ('graddiv','supg','pspg'):
        cfg.setdefault(key,1.)
    if cfg.get('benchmark_spec',{}).get('id') in (STEP,SLIP_STEP):
        from nodals_gui.unified_step import validate, H
        speed = validate(cfg, cfg['benchmark_spec'])
        # Preserve the archived wide case's scaling and SIMPLE defaults.
        cfg.update(perf13_length_m=H, perf13_speed_m_s=speed,
                   simple_normalization='local',
                   pressure_relaxation=c.get('pressure_relaxation',.99),
                   momentum_damping=c.get('momentum_damping',.6))
    elif cfg.get('benchmark_spec',{}).get('id')=='turbulent_pipe_500D':
        from nodals_gui import pipe_500d as vm
        if cfg['benchmark_spec']!=vm.spec():raise ValueError('Incorrect 500D pipe metadata.')
        speed=next(v['speed_m_s'] for v in cfg['boundaries'].values() if v['type']=='velocity_inlet')
        vm.check_inputs(cfg,speed)
        if check_mesh:
            import numpy as np
            with np.load(cfg['mesh'],allow_pickle=False) as m:
                vm.check_plug(m,m['inlet_velocity'])
        cfg.update(perf13_length_m=vm.D,perf13_speed_m_s=vm.SPEED)
    else:
        cfg.update(perf13_length_m=1.,perf13_speed_m_s=1.)
    sys.path.insert(0,str(WALL))
    try:
        from run_wall_sst import resolve
        return resolve(cfg)
    finally:
        sys.path.pop(0)


def device(gpu):
    if gpu<0:
        raise ValueError('Choose a nonnegative GPU index')
    if not shutil.which('nvidia-smi'):
        raise RuntimeError('PERF13 needs an NVIDIA GPU with nvidia-smi available')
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
    print(f'PERF13 GPU {gpu} {name} • free {free} / {total} MiB • {os.environ["CUDA_ARCH"]}',flush=True)
    return uuid


def run_worker(case):
    cfg = json.loads(Path(case).read_text())
    sys.path.insert(0,str(WALL))
    from build_support import prepare
    # Two GUI instances can start on separate GPUs while this copy is unbuilt.
    build = WALL/'build'
    build.mkdir(exist_ok=True)
    with (build/'.compile.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prepare(cfg,case)
        import run_a4_adaptive
        from a4_scalar_fgs import install
        install(run_a4_adaptive.Native,cfg)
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
    print(f'PERF13 FP32 SIMPLE • {ne:,} tets • {n:,} nodes • BF3 centroid k-tau SST',flush=True)
    print('Sidewall mode', cfg.get('benchmark_spec',{}).get('sides','per patch'),flush=True)
    if args.check:
        print('PERF13 case and named mesh validation PASS (no GPU solve)')
        return 0
    uuid=device(args.gpu)
    prefix=Path(cfg['output'])
    out=prefix.with_name(prefix.name+'_perf13_simple_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    cfg.update(output=str(out),gpu_index=args.gpu,gpu_uuid=uuid)
    case=out/'launch.case'
    case.write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n')
    shutil.copyfile(case,out/'case.json')
    print('OUTPUT',out,flush=True)
    if on_output is not None:on_output(out)
    print('PERF13 builds isolated libraries on first use. CUDA startup checks run before the solve.',flush=True)
    from .memory import sample_gpu
    with (out/'run.log').open('w') as log:
        cmd=[sys.executable,'-u','-m','perf13.runner','--worker',str(case)]
        with subprocess.Popen(cmd,cwd=HERE.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc, sample_gpu(uuid,proc.pid,out,log):
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line)
                log.flush()
            rc=proc.wait()
    if rc in (0,3) and (out/'result.json').is_file():
        print('RESULT',out/'result.json',flush=True)
        if cfg.get('benchmark_spec',{}).get('id')=='turbulent_pipe_500D':
            from nodals_gui.unified_benchmark import report
            report(out)
        return rc
    print('FAILED',rc,'see',out/'run.log',flush=True)
    return rc or 1


if __name__=='__main__':
    if sys.argv[1:2]==['--worker']:
        sys.exit(run_worker(sys.argv[2]))
    sys.exit(main())
