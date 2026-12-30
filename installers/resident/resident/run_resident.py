#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified case adapter to isolated, pinned PERF10 BF3 resident branch."""
import argparse,datetime,json,math,os,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def validate(c,check_mesh=True):
    if (c.get('flow_model'),c.get('time_scheme','steady'),c.get('backend'),c.get('wall_normal','bf3'),c.get('wall_sampling'))!=('rans','steady','gpu','bf3','centroid'):
        raise ValueError('Resident PERF10 requires steady GPU BF3 centroid k-tau RANS')
    if c.get('flow_solver') not in ('simple','fgmres') or c.get('schur','simple')!='simple' or c.get('factorization','full')!='full' or c.get('pcd_cleanup'):
        raise ValueError('Resident PERF10 supports SIMPLE and FGMRES+SIMPLE full only')
    if c.get('restart_checkpoint') or c.get('initialization','mesh')!='mesh':raise ValueError('Resident integration uses fresh mesh initial conditions')
    b=c.get('boundaries',{});ins=[v for v in b.values() if v['type']=='velocity_inlet'];outs=[v for v in b.values() if v['type']=='pressure_outlet'];walls=[v for v in b.values() if v['type']=='wall_function']
    slip={n for n,v in b.items() if v['type']=='slip'}
    bench=c.get('benchmark_spec',{})
    step=bench.get('id') in ('vogel_eaton_step','vogel_eaton_step_3h')
    if bench.get('id')=='vogel_eaton_step_3h' and bench.get('sides')!='slip':
        raise ValueError('The 3H step requires two slip sides')
    if step:
        side=bench.get('sides')
        if side not in ('wall_function','zero_velocity','slip') or slip!=({'left','right'} if side=='slip' else set()):
            raise ValueError('Step sidewall selection and slip patches disagree')
        for key in ('left','right'):
            patch=b.get(key,{})
            if patch.get('type')!=('slip' if side=='slip' else 'wall_function') or patch.get('velocity_constraint')!=('zero' if side=='zero_velocity' else None):
                raise ValueError('Prepare the step again after changing the sidewalls')
    elif slip and (bench.get('id')!='ahmed_body_25' or
                 slip!={'tunnel_roof','tunnel_side0','tunnel_side1','ground_upstream_slip'}):
        raise ValueError('Unsupported resident slip patches')
    if not ins or not outs or not walls or len(ins)+len(outs)+len(walls)+len(slip)!=len(b):
        raise ValueError('Require inlets, outlets and physical walls with supported patch types')
    if any(float(v.get('pressure_Pa',0.))!=0. for v in outs):raise ValueError('Resident candidate requires zero outlet traction on every outlet; use assembled solver for independent nonzero outlet pressures')
    k,om=float(ins[0]['k']),float(ins[0]['omega'])
    if not all(math.isfinite(z) and z>0 for z in (k,om)):raise ValueError('Positive inlet k and omega required')
    if any(not math.isclose(float(v['k']),k,rel_tol=1e-12) or not math.isclose(float(v['omega']),om,rel_tol=1e-12) for v in ins):raise ValueError('Resident candidate requires common inlet k/omega; inlet velocity may differ')
    if int(c.get('outer_maxiter',0))<4:raise ValueError('Resident run requires at least four outer iterations (two bootstrap steps)')
    for name in ('nu','density','relaxation','outer_rtol','global_rtol','fgmres_rtol'):
        v=float(c.get(name,0));
        if not math.isfinite(v) or v<=0:raise ValueError('Invalid '+name)
    if float(c['relaxation'])>1 or float(c.get('flow_relaxation',c['relaxation']))>1:raise ValueError('Invalid relaxation')
    if not 2<=int(c.get('fgmres_restart',24))<=64 or not 1<=int(c.get('fgmres_maxiter',240))<=10000 or not 0<float(c['fgmres_rtol'])<1:raise ValueError('Invalid resident FG controls (restart 2–64)')
    if check_mesh:
        with np.load(c['mesh'],allow_pickle=False) as m:
            for key in ('X','E','wall_faces','inlet_faces','outlet_faces','inlet_velocity','initial_velocity'):
                if key not in m:raise ValueError('Resident mesh missing '+key)
            # Avoid silently ignoring a named BC or a slip wall. The validated unified importer supplies these arrays.
            X,E=m['X'],m['E'];u=m['inlet_velocity'];u0=m['initial_velocity'];wall=m['wall_faces'];ip=m['inlet_faces'];op=m['outlet_faces']
            if X.ndim!=2 or X.shape[1]!=3 or E.ndim!=2 or E.shape[1]!=4 or len(E)==0 or u.shape!=X.shape or u0.shape!=X.shape or not all(np.isfinite(x).all() for x in (X,u,u0)):raise ValueError('Invalid resident mesh or initial fields')
            if bench.get('id')=='vogel_eaton_step_3h':
                width=3*.0381
                if not math.isclose(bench.get('width_m',0.),width) or not np.isclose(np.ptp(X[:,2]),width,atol=1e-7):
                    raise ValueError('Expected the 3H slip step mesh')
                for name,z in [('left',-width/2),('right',width/2)]:
                    if 'patch_'+name not in m or not np.allclose(X[m['patch_'+name],2],z,atol=2e-7,rtol=0):
                        raise ValueError('Misplaced slip side '+name)
            def keys(f):return {tuple(x) for x in np.sort(f,axis=1)}
            for name,bc in b.items():
                pre={'wall_function':'patch_','slip':'patch_','velocity_inlet':'inlet_patch_','pressure_outlet':'outlet_patch_'}[bc['type']]
                if pre+name not in m:raise ValueError('Resident mesh missing named boundary '+name)
            for typ,faces,pre in [('wall_function',wall,'patch_'),('velocity_inlet',ip,'inlet_patch_'),('pressure_outlet',op,'outlet_patch_')]:
                expected=keys(faces);used=set()
                for name,bc in b.items():
                    if bc['type']==typ or (typ=='wall_function' and bc['type']=='slip'):
                        f=keys(m[pre+name]);
                        if used&f:raise ValueError('Overlapping resident patches')
                        used|=f
                if used!=expected:raise ValueError('Resident boundary coverage mismatch: '+typ)
            physical=keys(wall)
            for name in slip:physical-=keys(m['patch_'+name])
            for key in ('traction_faces','turbulence_wall_faces'):
                if slip and key not in m:raise ValueError('Missing physical face subset '+key)
                if key in m and keys(m[key])!=physical:raise ValueError('Wrong physical wall coverage for '+key)
    return k,1./om

def translated(c):
    k,tau=validate(c,False);d=dict(c)
    # Retain actual physics and user convergence controls. Switch only algorithm knobs.
    for key in ('inlet_speed','inlet_direction','potential_initial_file','perf10_checkpoint','output_prefix','restart_checkpoint'):d.pop(key,None)
    d.update(resident_unified=True,resident_engine='perf10',resident_linear='fgmres' if c['flow_solver']=='fgmres' else 'simple',turbulence_model='ktau_sst',inlet_k=k,inlet_tau=tau,bf3=True,bf3_precision='full32',bf3_lowrank=True,stabilization_metric='invariant',stabilization_model='bazilevs',wall_quadrature='symmetric_degree6',scalar_reconstruction='direct',wall_profile='split',scalar_execution='split',nut_projection='dedicated',optimized_quadrature=True,fast_interior=2,compact_segregated=False,compact_walls=True,persistent_flow=True,host_lean=True,host_parallel=True,g4b_backend='host',g4c2=False,g4c_schur=False,g4d1=False,audit_g4b=False,audit_g4c=False,audit_nodal_blocks=False,pressure_cache_p1=True,pressure_cache_p2=True,perf3_cache_mode=2,perf4_mode=4,perf5_mode=2,perf10_pair_s=True,fp32_bulk_momentum=True,fp32_bulk_scalar=True,fp32_bulk_nut=True,direct_schur=True,nodal_block_backend='native',schur_approximation='block_A',momentum_mode='coupled',amg_backend='pmis',amg_smoother=c.get('unified_amg_smoother','l1jacobi'),amg_refresh_fine=True,amg_rebuild_every=50,amg_sweeps=1,amg_jacobi_omega=.7,amg_terminal=128,cf_theta=.25,cf_pmax=8,scalar_preconditioner='none',scalar_solver='fgs-fixed',k_sweeps=2,tau_sweeps=2,momentum_sweeps=2,pressure_rtol=.1,pressure_maxiter=20,pressure_relaxation=float(c.get('pressure_relaxation',.3)),momentum_damping=float(c.get('momentum_damping',.8)),simple_normalization='global',simple_maxiter=1,simple_rtol=1e-3,scalar_rtol=1e-3,scalar_maxiter=150,perf6_schedule=True,perf6_profile_simple=False,perf6_verify=True,perf3_audit=True,fixed_run_outputs=True,diagnostics_enabled=True,final_diagnostics=True,diagnostics_every=max(50,int(c.get('report_every',10))),nonlinear_residual_every=max(1,int(c.get('report_every',10))),pipe50_diagnostics=False,archive_checkpoints=False,live_monitor=False,initialization='mesh')
    # Original periodic pipe-only diagnostics are enabled only when valid section geometry exists.
    d.setdefault('checkpoint_every',50);d.setdefault('vtu_every',0);d.setdefault('fixed_iterations',False)
    return d

def main():
    p=argparse.ArgumentParser();p.add_argument('--solver-root',type=Path,default=ROOT);p.add_argument('case',type=Path);p.add_argument('--gpu',type=int,default=1);p.add_argument('--threads',type=int,default=16);p.add_argument('--outer',type=int);p.add_argument('--fixed',action='store_true');p.add_argument('--solver',choices=['simple','fgmres']);a=p.parse_args()
    c=json.loads(a.case.read_text());c['mesh']=str((a.solver_root/Path(c['mesh']).expanduser()).resolve());c['output']=str((a.solver_root/Path(c['output']).expanduser()).resolve())
    if a.outer is not None:c['outer_maxiter']=a.outer
    if a.fixed:c['fixed_iterations']=True
    if a.solver:c['flow_solver']=a.solver
    if not 1<=a.threads<=256 or a.gpu<0:raise ValueError('Invalid hardware controls')
    validate(c);d=translated(c);d.update(cpu_threads=a.threads,host_threads=a.threads,wall_threads=a.threads)
    conf=json.loads((a.solver_root/'resident_perf10_location.json').read_text());r=Path(conf['module']);wall=r/'wall_sst'
    if not (wall/'build/libsimple.so').is_file() or not (r/'RESIDENT_NATIVE_TEST.ok').is_file():raise RuntimeError('Resident backend not installed/tested; run M4 installer')
    if 'tau_floor_s' in d:
        from perf10_tau import prepare
        wall=prepare(wall)
    prefix=Path(d['output']);out=prefix.with_name(prefix.name+'_perf10_'+d['resident_linear']+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);d['output']=str(out)
    (out/'launch.case').write_text(json.dumps(d,indent=2)+'\n');(out/'case.json').write_text(json.dumps(d,indent=2)+'\n')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS=str(a.threads),OMP_DYNAMIC='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NODALS_RESIDENT_FGMRES=str(int(d['resident_linear']=='fgmres')),NODALS_RESIDENT_FG_RESTART=str(d.get('fgmres_restart',24)),NODALS_RESIDENT_FG_CAP=str(d.get('fgmres_maxiter',240)),NODALS_RESIDENT_FG_TOL=str(d.get('fgmres_rtol',1e-3)))
    print('OUTPUT',out,flush=True);print('RESIDENT_ENGINE PERF10',d['resident_linear'],'two audited SIMPLE bootstrap steps',flush=True)
    with (out/'run.log').open('w') as log:
        cmd=[sys.executable,'-u',str(wall/'resident_worker.py'),str(out/'launch.case')]
        cwd=wall
        bench=d.get('benchmark_spec',{})
        if bench.get('id')=='vogel_eaton_step' and bench.get('sides')=='zero_velocity':
            cwd=Path.cwd()
            if not (cwd/'nodals_gui/step_worker.py').is_file():
                raise RuntimeError('Launch this no-slip case from the LiteSolve-A app directory')
            cmd=[sys.executable,'-u','-m','nodals_gui.step_worker',str(wall),str(out/'launch.case')]
        proc=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        rc=proc.wait()
    if rc in (0,3) and (out/'result.json').is_file():print('RESULT',out/'result.json',flush=True)
    else:print('FAILED',rc,'see',out/'run.log',flush=True)
    return rc
if __name__=='__main__':sys.exit(main())
