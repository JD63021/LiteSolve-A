# SPDX-License-Identifier: GPL-3.0-or-later
"""Adapter from common named tetra mesh to the M4.3 resident monolithic solver.
Only graph/setup and accepted snapshots cross the Python/native interface.
"""
import ctypes as ct
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from . import backend as b, hierarchy

MODES={'point':1,'block':2,'asm':3}

def prepare(X,E,bc,uf,load,cfg):
    X=np.ascontiguousarray(X,dtype=np.float64); E=np.ascontiguousarray(E,dtype=np.int32).copy(); n=len(X)
    if X.shape!=(n,3) or E.ndim!=2 or E.shape[1]!=4 or not len(E) or E.min()<0 or E.max()>=n or not np.isfinite(X).all():raise ValueError('invalid named monolithic tetra mesh')
    det=np.linalg.det(X[E[:,1:]]-X[E[:,:1]])
    if np.any(det==0) or not np.isfinite(det).all():raise ValueError('degenerate tet')
    neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    bc=np.ascontiguousarray(bc,dtype=np.float64); uf=np.asarray(uf,dtype=np.int64);load=np.asarray(load,dtype=np.float64)
    if bc.shape!=(3*n,) or load.shape!=(3*n,) or not np.isfinite(bc).all() or not np.isfinite(load).all() or not len(uf) or np.any((uf<0)|(uf>=3*n)) or len(np.unique(uf))!=len(uf):raise ValueError('invalid named boundary data')
    mask=np.zeros(n,np.int32);np.bitwise_or.at(mask,uf%n,1<<(uf//n));free=mask!=0
    if np.any((mask!=0)&(mask!=7)):raise ValueError('named monolithic initial scope: full velocity Dirichlet or fully free node')
    if not np.any(mask==0):raise ValueError('named monolithic requires constrained inlet/walls')
    initial=np.zeros((4,n),np.float64);physical_load=np.r_[load,np.zeros(n)];physical_load[:3*n][~np.tile(free,3)]=0
    rows=np.repeat(E,4,axis=1).ravel();cols=np.tile(E,(1,4)).ravel();g=sp.csr_matrix((np.ones(len(rows),bool),(rows,cols)),shape=(n,n));g.sort_indices()
    if max(16*g.nnz,4*n*(1+int(cfg['restart'])),len(rows))>=2**31:raise ValueError('monolithic graph/index limit')
    nodes=np.arange(n);r=np.repeat(nodes,np.diff(g.indptr));diag=b.positions(g,nodes,nodes)
    # No Schur, pressure PCG or momentum colour sweep is allocated/used by monolithic mode.
    # Provide minimal valid legacy Mesh arrays for unused fields.
    offsets=np.array([0,n],np.int32);trans=b.positions(g,g.indices,r)
    arrays=[X,physical_load,E,g.indptr,g.indices,diag,trans,mask,offsets,nodes,g.indptr,g.indices,diag,r,np.arange(g.nnz),b.positions(g,rows,cols)]
    arrays=[np.ascontiguousarray(a,dtype=np.float32 if i<2 else np.int32) for i,a in enumerate(arrays)]
    arrays.extend([np.arange(n,dtype=np.int32),initial]);mesh=b.Mesh(n,len(E),1,*[a.ctypes.data for a in arrays]);return mesh,arrays,X,bc,np.ascontiguousarray(physical_load)

def integrate(X,E,bc,uf,load,cfg,scales,accepted,lib=None,trace_hook=None):
    cpu=cfg.get('backend','cpu')=='cpu';solver=cfg.get('fast_smoother','block')
    if solver not in MODES:raise ValueError('fast_smoother must be point, block or asm')
    dt=float(cfg['dt']);steps=int(cfg['n_steps']);pic=int(cfg.get('picard_maxiter',25));rtol=float(cfg.get('picard_rtol',1e-3));linear=float(cfg.get('fgmres_rtol',1e-3));atol=float(cfg.get('picard_atol',1e-10))
    scheme=cfg['time_scheme'];restart=int(cfg.get('fast_restart',24));cap=int(cfg.get('fgmres_maxiter',240));pre=int(cfg.get('fast_pre',2));post=int(cfg.get('fast_post',2));refresh=int(cfg.get('fast_refresh',0));width=int(cfg.get('fast_interp_width',2));terminal=int(cfg.get('fast_terminal_nodes',32));strength=float(cfg.get('fast_strength',.25))
    omega=float(cfg.get('fast_omega',.45 if solver=='point' else .6));patch_omega=float(cfg.get('fast_patch_omega',.75));nu=float(cfg['nu']);scales=np.asarray(scales,dtype=float)
    if scheme not in ('bdf1','bdf2') or min(dt,steps,pic,nu,restart,cap,pre,post,width,terminal)<=0 or terminal>128 or refresh<0 or not 0<rtol<1 or not 0<linear<1 or atol<0 or not 0<omega<=1 or not 0<patch_omega<=1 or not 0<strength<=1 or not np.isfinite([dt,nu,rtol,linear,atol,omega,patch_omega,strength,*scales]).all() or np.any(scales<=0):raise ValueError('invalid fast transient controls')
    c=dict(solver=solver,N=0,restart=restart,periodic=False,terminal_nodes=terminal,interp_width=width,strength=strength)
    start=time.perf_counter();m,arrays,X64,bc64,load64=prepare(X,E,bc,uf,load,c);plan,keep=hierarchy.build(m,arrays,c)
    sizes=[int(q.n) for q in plan];setup=time.perf_counter()-start
    opt=b.Options(steps,pic,restart,cap,2,0,0,int(cfg.get('verbose_picard',False)),int(not cpu and cfg.get('fast_cuda_graph',True)),0,MODES[solver],pre,post,refresh,int(cfg.get('fast_audit',True)),2 if scheme=='bdf2' else 1,dt,nu,float(cfg['supg']),float(cfg['pspg']),float(cfg['graddiv']),.85,linear,rtol,0.,omega,patch_omega)
    if lib is None:lib=b.compile_code(cpu)
    dll=ct.CDLL(str(lib));dll.fast_is_cuda.restype=b.I
    if bool(dll.fast_is_cuda())!= (not cpu):raise RuntimeError('wrong fast native backend')
    call=dll.named_mono_run;call.argtypes=[b.Mesh,b.Options,b.I,ct.POINTER(hierarchy.Plan),b.Report,b.Trace,b.P,b.I,b.P,b.P,b.P,b.D,b.D,b.D];call.restype=b.I
    print('FAST_MONOLITHIC_SETUP',dict(smoother=solver,nodes=m.n,tets=m.ne,levels=sizes,shared_interp_width=width,setup_seconds=setup,graph=bool(opt.graph),refresh=refresh,scales=scales.tolist(),periodic=False,pressure_pcg=False),flush=True)
    errors=[];last=np.zeros((4,m.n));older=last.copy();count=0
    @b.Trace
    def trace(step,j,mom,cont,rel,it,lin):
        try:
            if trace_hook:trace_hook(step,j,mom,cont,rel,it,lin)
            return 0
        except BaseException as e:errors.append(e);return 1
    @b.Report
    def report(step,ptr,stats):
        nonlocal last,older,count
        try:
            state=np.ctypeslib.as_array(ptr,shape=(4,m.n)).copy()
            vals=np.ctypeslib.as_array(stats,shape=(13,)).copy();p,f,w,rm,rc,change,seconds,mem,builds,calls,r0,rn,rel=vals
            if not np.isfinite(vals).all() or not np.isfinite(state).all():raise RuntimeError('nonfinite native result')
            if rn>max(atol,rtol*r0)*(1+1e-6) or w>linear*(1+1e-6):raise RuntimeError('native acceptance gate failed')
            u=state[:3].ravel();fixed=np.setdiff1d(np.arange(3*m.n),uf)
            if not np.array_equal(u[fixed],bc64[fixed]):raise RuntimeError('fixed velocity changed')
            order=2 if scheme=='bdf2' and step>1 else 1
            row=dict(it=step,time=step*dt,dt=dt,bdf_order=order,alpha=(1.5 if order==2 else 1.)/dt,picard_iterations=int(p),fgmres_iterations=int(f),worst_linear_relative=float(w),nonlinear_mom=float(rm),nonlinear_cont=float(rc),step_r0=float(r0),step_r=float(rn),step_rel=float(rel),step_target=max(atol,rtol*float(r0)),linear_converged=True,mass_pcg=0,laplacian_pcg=0,seconds=float(seconds),velocity_change=float(change),fast_buffer_MiB=float(mem),coarse_builds=int(builds),mg_setups=int(calls))
            accepted(row,u,state[3],last[:3].ravel(),older[:3].ravel());older,last=last,state;count+=1
            print(f'FAST_STEP {step}/{steps} t={step*dt:g} BDF{order} Pic={int(p)} FG={int(f)} rel={rel:.6e} dp_Pa={row.get("dp",0):.8g} flux%={row.get("outlet_flux_error_pct",0):+.4e} coarse_builds={int(builds)} s={seconds:.5f}',flush=True);return 0
        except BaseException as e:errors.append(e);return 1
    err=ct.create_string_buffer(2048);t=time.perf_counter()
    if call(m,opt,len(keep),plan,report,trace,err,len(err),bc64.ctypes.data,X64.ctypes.data,load64.ctypes.data,1./scales[0],1./scales[1],atol):
        if errors:raise errors[0]
        raise RuntimeError(err.value.decode())
    if count!=steps:raise RuntimeError('missing accepted steps')
    return last[:3].ravel(),last[3],time.perf_counter()-t
