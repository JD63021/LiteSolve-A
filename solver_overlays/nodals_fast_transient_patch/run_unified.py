#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
import argparse,ctypes,datetime,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def worker(case):
    cfg=json.loads(case.read_text());out=Path(cfg['output'])
    sys.path.insert(0,str(ROOT/'generalized_cpu'))
    from generalized_patches import Ports
    from unified.ports_normal import install as install_ports
    install_ports(Ports)
    import native
    from unified.coupled import install as install_coupled
    install_coupled(native.Native,ROOT/'build')
    from unified.amg_nodals import legacy_adapter,configure
    if cfg.get('unified_amg','legacy')!='legacy':
        configure(cfg)
        native.CachedAMG=legacy_adapter(cfg,ROOT/'build')
    else:
        os.environ.pop('NODALS_UNIFIED_AMG_SMOOTHER',None)
        os.environ.pop('NODALS_UNIFIED_AMG_SWEEPS',None)
    if cfg['backend']=='cpu':
        lib=ctypes.CDLL(str(ROOT/'build/generalized_cpu/libsimple_cpu.so'))
        lib.nodals_m2_set_threads.argtypes=[ctypes.c_int];lib.nodals_m2_set_threads.restype=ctypes.c_int
        if lib.simple_is_cuda() or lib.nodals_m2_set_threads(cfg['cpu_threads'])!=cfg['cpu_threads']:raise RuntimeError('CPU OpenMP thread setup failed')
        from cpu_amg_m5 import periodic_cached_amg
        if cfg.get('unified_amg','legacy')=='legacy':native.CachedAMG=periodic_cached_amg(native.CachedAMG,cfg,out/'amg_events.jsonl')
    if cfg.get('time_scheme','steady') in ('bdf1','bdf2'):from unified.transient import run
    elif cfg['flow_model']=='laminar':from RUN_GENERALIZED_CPU_LAMINAR import run
    elif cfg['flow_model']=='rans' and cfg.get('wall_normal','bf3')=='dcc':from unified.dcc_run import run
    elif cfg['flow_model']=='rans':from RUN_GENERALIZED_CPU_FLOW import run
    else:raise ValueError('Stage 1 supports steady laminar and k-tau RANS only')
    sys.exit(run(cfg))

def main():
    p=argparse.ArgumentParser();p.add_argument('case',type=Path);p.add_argument('--worker',action='store_true');p.add_argument('--backend',choices=['cpu','gpu']);p.add_argument('--solver',choices=['simple','fgmres']);p.add_argument('--schur',choices=['simple','pcd']);p.add_argument('--factor',choices=['lower','full']);p.add_argument('--threads',type=int);p.add_argument('--gpu',type=int);p.add_argument('--outer',type=int);p.add_argument('--fg-rtol',type=float);p.add_argument('--wall-sampling',choices=['adaptive','centroid']);p.add_argument('--pcd-cleanup',action='store_true');p.add_argument('--amg',choices=['nodals','pyamg','legacy']);p.add_argument('--amg-smoother',choices=['jacobi','l1jacobi','mcgs']);p.add_argument('--amg-sweeps',type=int);p.add_argument('--amg-omega',type=float);p.add_argument('--wall-normal',choices=['bf3','dcc']);p.add_argument('--dcc-penalty',type=float);p.add_argument('--transient-backend',choices=['assembled','fast_mono']);p.add_argument('--fast-smoother',choices=['point','block','asm']);a=p.parse_args()
    if a.worker:worker(a.case);return
    cfg=json.loads(a.case.read_text());cfg.setdefault('flow_model','rans');cfg.setdefault('flow_solver','simple');cfg.setdefault('time_scheme','steady')
    if cfg['time_scheme'] not in ('steady','bdf1','bdf2'):raise ValueError('time_scheme must be steady, bdf1 or bdf2')
    for k,v in dict(backend=a.backend,flow_solver=a.solver,schur=a.schur,factorization=a.factor,outer_maxiter=a.outer,fgmres_rtol=a.fg_rtol,wall_sampling=a.wall_sampling,wall_normal=a.wall_normal,dcc_penalty=a.dcc_penalty,transient_backend=a.transient_backend,fast_smoother=a.fast_smoother).items():
        if v is not None:cfg[k]=v
    if a.pcd_cleanup:cfg['pcd_cleanup']=True
    cfg.setdefault('unified_amg','nodals');cfg.setdefault('unified_amg_smoother','l1jacobi')
    for k,v in dict(unified_amg=a.amg,unified_amg_smoother=a.amg_smoother,unified_amg_sweeps=a.amg_sweeps,unified_amg_omega=a.amg_omega).items():
        if v is not None:cfg[k]=v
    if cfg['unified_amg']=='legacy' and cfg['flow_solver']!='simple':raise ValueError('legacy AMG only for original segregated solver; use pyamg for coupled reference')
    if cfg.get('flow_model')=='laminar' and cfg.get('wall_sampling')!='none':raise ValueError('Laminar requires wall_sampling=none')
    if cfg.get('transient_backend','assembled')=='fast_mono' and cfg['time_scheme']=='steady':raise ValueError('fast_mono requires BDF1 or BDF2')
    if cfg['time_scheme']!='steady' and (cfg['flow_model']!='laminar' or cfg['flow_solver']!='fgmres'):
        raise ValueError('Initial transient integration supports coupled laminar SIMPLE or PCD only; choose --solver fgmres')
    if any(v.get('type')=='slip' for v in cfg.get('boundaries',{}).values()):raise ValueError('Slip wall parity has not been validated in this integrated route; use physical walls for initial tests')
    if cfg.get('backend') not in ('cpu','gpu'):raise ValueError('Select CPU or GPU')
    if cfg.get('wall_normal','bf3') not in ('bf3','dcc'):raise ValueError('wall_normal must be bf3 or dcc')
    if cfg.get('wall_normal')=='dcc':
        if cfg['flow_model']!='rans' or cfg['time_scheme']!='steady' or cfg.get('wall_sampling')!='centroid':raise ValueError('DCC currently supports steady RANS with centroid wall sampling only; use --wall-sampling centroid')
        if not (ROOT/'build'/f"libdcc_{cfg['backend']}.so").is_file():raise RuntimeError('DCC library missing; run DCC installer for requested backend')
    if cfg['backend']=='gpu' and (ROOT/'build/UNIFIED_AMG_CPU_ONLY').exists():raise RuntimeError('GPU AMG patch not built; run BUILD_UNIFIED.sh both')
    if cfg.get('flow_solver')=='simple' and (cfg.get('schur','simple')!='simple' or cfg.get('factorization','full')!='full' or cfg.get('pcd_cleanup',False)):raise ValueError('PCD and triangular factorization require flow_solver=fgmres')
    if cfg.get('compact_segregated') or cfg.get('g4c2') or cfg.get('g4d1') or cfg.get('g4b_backend','host')!='host':raise ValueError('This validation route requires complete assembled matrices')
    if cfg.get('amg_backend','legacy')!='legacy':raise ValueError('Initial unified build uses legacy AMG; PMIS fast path retained separately')
    threads=a.threads if a.threads is not None else int(cfg.get('cpu_threads',16))
    if threads<1 or threads>256:raise ValueError('Invalid CPU threads')
    cfg.update(cpu_threads=threads,host_threads=threads,wall_threads=threads,amg_backend='legacy',amg_refresh='cached')
    cfg['adaptive_threads']=min(threads,int(cfg.get('adaptive_threads',8)))
    cfg['mesh']=str((ROOT/Path(cfg['mesh']).expanduser()).resolve())
    prefix=(ROOT/Path(cfg['output']).expanduser()).resolve();tag=f"{cfg['backend']}_{cfg['flow_solver']}_{cfg.get('schur','simple')}_{cfg.get('factorization','full')}_{cfg['unified_amg']}_{cfg['unified_amg_smoother']}"
    if cfg.get('wall_normal')=='dcc':tag+='_dcc'
    if cfg.get('transient_backend','assembled')=='fast_mono':tag+='_fast_mono_'+cfg.get('fast_smoother','block')
    out=prefix.with_name(prefix.name+'_'+tag+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);cfg['output']=str(out)
    case=out/'launch.case';case.write_text(json.dumps(cfg,indent=2)+'\n');(out/'case.json').write_text(case.read_text())
    env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NODALS_CPU_OMP_LIBDIR=str(ROOT/'build/generalized_cpu'))
    env.setdefault('OMP_PROC_BIND','close');env.setdefault('OMP_PLACES','cores')
    if cfg['backend']=='cpu':env['CUDA_VISIBLE_DEVICES']=''
    elif a.gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    print('OUTPUT',out,flush=True)
    with (out/'run.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),str(case),'--worker'],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        rc=proc.wait()
    if rc in (0,3) and (out/'result.json').is_file():print('RESULT',out/'result.json',flush=True)
    else:print('FAILED',rc,'see',out/'run.log',flush=True)
    sys.exit(rc)
if __name__=='__main__':main()
