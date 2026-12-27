#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build pinned PERF10 in an isolated worktree, test, then publish GUI route."""
import argparse,datetime,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
PIN='19353e263bfb1c95a68335bc79fbb52c711146a5'

def run(args,**kw):
    print('EXEC', ' '.join(map(str,args)),flush=True)
    return subprocess.run(list(map(str,args)),check=True,**kw)

def get(args,**kw):return subprocess.check_output(list(map(str,args)),text=True,**kw).strip()

def install(a):
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');target=Path(a.target).expanduser().resolve();root=Path(a.solver_root).expanduser().resolve();py=Path(os.path.abspath(os.path.expanduser(a.solver_python)));engine=Path(a.engine).expanduser().resolve()
    gui=target/'nodals_gui';base=root/'cases_unified/rans_pipe.case';runner=root/'run_unified.py'
    for p in (gui/'unified_gui.py',gui/'unified_core.py',gui/'unified_bridge.py',base,runner,py):
        if not p.is_file():raise FileNotFoundError(p)
    # Existing GUI/source contract checks before doing an expensive native build.
    old=runner.read_text();anchor="cfg=json.loads(a.case.read_text());cfg.setdefault('flow_model','rans');cfg.setdefault('flow_solver','simple');cfg.setdefault('time_scheme','steady')"
    if 'RESIDENT_PERF10_DISPATCH' not in old:
        if old.count(anchor)!=1:raise RuntimeError('Unexpected run_unified.py; no files changed')
        new=old.replace(anchor,anchor+'''
    # RESIDENT_PERF10_DISPATCH: explicit route, never silently fall back.
    if cfg.get('resident_engine')=='perf10':
        if a.backend not in (None,'gpu') or a.schur not in (None,'simple') or a.factor not in (None,'full') or a.pcd_cleanup or a.wall_normal not in (None,'bf3') or a.wall_sampling not in (None,'centroid') or a.amg is not None or a.amg_smoother is not None or a.fg_rtol is not None or a.amg_sweeps is not None or a.amg_omega is not None or a.dcc_penalty is not None or a.transient_backend is not None or a.fast_smoother is not None:
            raise ValueError('Use editable resident case controls or run_resident.py directly; incompatible override')
        cmd=[sys.executable,'-u',str(ROOT/'run_resident.py'),str(a.case)]
        for flag,value in [('--gpu',a.gpu),('--threads',a.threads),('--outer',a.outer),('--solver',a.solver)]:
            if value is not None:cmd.extend([flag,str(value)])
        os.execv(sys.executable,cmd)
''',1)
    else:new=old
    compile(new,str(runner),'exec')
    for p in HERE.rglob('*.py'):compile(p.read_text(),str(p),'exec')
    with tempfile.TemporaryDirectory(prefix='litesolve_m4_test_') as tmp:
        t=Path(tmp);(t/'nodals_gui').mkdir();(t/'tests').mkdir();shutil.copytree(HERE/'resident',t/'resident')
        for p in gui.glob('unified_*.py'):shutil.copy2(p,t/'nodals_gui'/p.name)
        for p in (HERE/'nodals_gui').glob('*.py'):shutil.copy2(p,t/'nodals_gui'/p.name)
        for p in (target/'unified_gui_tests').glob('test*.py'):shutil.copy2(p,t/'tests'/p.name)
        for p in (HERE/'tests').glob('test*.py'):shutil.copy2(p,t/'tests'/p.name)
        run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=t)
        for name in ('test_resident_core','test_resident_adapter'):
            exe=t/name;run([os.environ.get('CXX','g++'),'-std=c++17','-O2','-I'+str(HERE/'resident'),HERE/'tests'/(name+'.cpp'),'-o',exe]);run([exe])
    # Reuse only the exact isolated pinned M4 tree after a failed install.
    repo=Path(get(['git','-C',root,'rev-parse','--show-toplevel']))
    if subprocess.run(['git','-C',str(repo),'cat-file','-e',PIN+'^{commit}'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
        run(['git','-C',repo,'fetch','origin','experimental/nodals-lite-perf10'])
    run(['git','-C',repo,'cat-file','-e',PIN+'^{commit}'])
    mod=engine/'turbulence/nodals_lite';wall=mod/'wall_sst'
    def copy_exact(src,dst):
        if dst.exists() and dst.read_bytes()!=src.read_bytes():raise RuntimeError('Unexpected local file, preserving '+str(dst))
        if not dst.exists():shutil.copy2(src,dst)
    def pinned(rel):return subprocess.check_output(['git','-C',str(engine),'show',PIN+':turbulence/nodals_lite/'+rel]).decode('utf-8')
    if engine.exists():
        if not a.resume:raise FileExistsError('Use --resume for the failed M4 worktree, or choose another --engine')
        if get(['git','-C',engine,'rev-parse','HEAD'])!=PIN:raise RuntimeError('Existing engine is not the pinned PERF10 commit')
        # Reconstruct the exact M4 edits in scratch. Do not overwrite unrelated work.
        tracked=('src/simple_native.hpp','src/simple_native.cpp','wall_sst/run_wall_sst.py','wall_sst/perf6_schedule.py','wall_sst/run_a4_adaptive.py')
        with tempfile.TemporaryDirectory(prefix='verify_resident_m4_') as td:
            t=Path(td)
            for rel in tracked:
                q=t/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(pinned(rel))
            run([py,HERE/'resident/patch_perf10.py',t])
            for rel in tracked+('src/resident_fgmres_core.hpp','src/resident_fgmres_adapter.inc'):
                if not (mod/rel).is_file() or (mod/rel).read_bytes()!=(t/rel).read_bytes():raise RuntimeError('Existing engine differs from exact M4 patch: '+rel)
        print('RESUME exact M4 worktree; preserve compiled libraries and old logs',flush=True)
    else:
        engine.parent.mkdir(parents=True,exist_ok=True)
        run(['git','-C',repo,'worktree','add','--detach',engine,PIN]);assert get(['git','-C',engine,'rev-parse','HEAD'])==PIN
        run([py,HERE/'resident/patch_perf10.py',mod])
    # New patch changes only Python audits, not CUDA production code.
    sys.path.insert(0,str(HERE/'resident'))
    from patch_frozen_audit import patch as patch_audit
    patch_audit(mod,original=pinned('wall_sst/native_a4_adaptive.py'))
    for n in ('resident_worker.py','build_and_test.py'):copy_exact(HERE/'resident'/n,wall/n)
    stage=engine/'unified_resident_bridge';stage.mkdir(exist_ok=True);copy_exact(HERE/'resident/run_resident.py',stage/'run_resident.py');location=dict(module=str(mod),commit=PIN);(stage/'resident_perf10_location.json').write_text(json.dumps(location,indent=2)+'\n')
    # Build a validation case on the existing unified pipe (never overwrite it).
    c=json.loads(base.read_text());c.update(mesh=str((root/Path(c['mesh'])).resolve()),output=str(stage/'smoke'/'pipe'),backend='gpu',wall_normal='bf3',wall_sampling='centroid',flow_model='rans',flow_solver='simple',schur='simple',factorization='full',pcd_cleanup=False,initialization='mesh',outer_maxiter=8,fixed_iterations=True,report_every=2,vtu_every=4,checkpoint_every=4)
    c.pop('restart_checkpoint',None);c['resident_engine']='perf10';case=stage/'smoke.case';case.write_text(json.dumps(c,indent=2)+'\n')
    # Translation is executed in the solver environment, with its NumPy.
    translated=stage/'build.case';run([py,'-c',"import sys,json; from pathlib import Path; sys.path.insert(0,sys.argv[1]); from run_resident import validate,translated; c=json.loads(Path(sys.argv[2]).read_text()); validate(c); Path(sys.argv[3]).write_text(json.dumps(translated(c)))",stage,case,translated])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');env.setdefault('NVCC','/usr/local/cuda-12.2/bin/nvcc');env.setdefault('CUDA_ARCH','sm_86')
    run([py,wall/'build_and_test.py',translated],cwd=wall,env=env)
    for mode in ('simple','fgmres'):
        run([py,stage/'run_resident.py',case,'--gpu',a.gpu,'--threads',a.threads,'--solver',mode,'--fixed','--outer',8],env=env)
        outputs=sorted((stage/'smoke').glob('pipe_perf10_'+mode+'_*'));out=outputs[-1];d=json.loads((out/'result.json').read_text());h=json.loads((out/'history.json').read_text())
        if d.get('steps')!=8 or len(h)!=8 or d.get('resident_engine')!='perf10' or not (out/'checkpoint.npz').is_file() or not list((out/'vtu').glob('*.vtu')):raise RuntimeError('Incomplete resident smoke output '+str(out))
        if len(d.get('perf5_handoff_audits',[]))!=2 or not d.get('perf6',{}).get('checks'):raise RuntimeError('Resident handoff/residual audits missing')
        if 'scalar_v0_shear_rhs' not in d.get('perf3_frozen_audit',{}):raise RuntimeError('Nonzero production audit missing')
        if mode=='fgmres' and (len([r for r in h if 'fgmres_true_relative' in r])!=6 or not all(0<=r['fgmres_true_relative']<=float(c.get('fgmres_rtol',1e-3)) for r in h[2:])):raise RuntimeError('Resident FG true-residual smoke check failed')
        print('RESIDENT_PIPE_SMOKE PASS',mode,out,flush=True)
    # Only now publish new GUI and solver entry points. Back up affected files.
    backup=target/('backup_unified_m41_'+stamp);backup.mkdir();(backup/'solver').mkdir();(backup/'nodals_gui').mkdir()
    files={gui/p.name:p for p in (HERE/'nodals_gui').glob('*.py')};files.update({root/'run_resident.py':stage/'run_resident.py',root/'resident_perf10_location.json':stage/'resident_perf10_location.json',target/'UNIFIED-M4-README.md':HERE/'README.md',target/'UNIFIED-M4-TEST_RESULTS.txt':HERE/'TEST_RESULTS.txt',root/'retest_resident.py':HERE/'resident/retest_resident.py'})
    changed=[]
    try:
        for dst,src in files.items():
            rel=('solver' if dst.parent==root else 'nodals_gui' if dst.parent==gui else '')
            back=backup/rel/dst.name
            if dst.exists():shutil.copy2(dst,back)
            changed.append((dst,back));tmp=dst.with_name(dst.name+'.m4.tmp');shutil.copy2(src,tmp);tmp.replace(dst)
        back=backup/'solver/run_unified.py';shutil.copy2(runner,back);changed.append((runner,back));tmp=runner.with_name('run_unified.m4.tmp');tmp.write_text(new);tmp.replace(runner)
    except BaseException:
        for dst,back in reversed(changed):
            if back.exists():shutil.copy2(back,dst)
            else:dst.unlink(missing_ok=True)
        raise
    print('M4.1 INSTALLED',target,'\nRESIDENT ENGINE',mod,'\nBACKUP',backup,'\nNative CUDA and two eight-step pipe smoke tests passed. Assembled libraries and Adaptive untouched.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',default=str(Path.home()/'Downloads/LiteSolve-A_Unified'));p.add_argument('--solver-root',default=str(Path.home()/'NodalS_UNIFIED_STAGE1/turbulence/nodals_lite'));p.add_argument('--solver-python',default=str(Path.home()/'miniconda3/bin/python'));p.add_argument('--resume',action='store_true',help='Resume exact isolated M4 worktree');p.add_argument('--engine',default=str(Path.home()/'NodalS_LITE_PERF10_RESIDENT'));p.add_argument('--gpu',type=int,default=1);p.add_argument('--threads',type=int,default=16);a=p.parse_args();install(a)
