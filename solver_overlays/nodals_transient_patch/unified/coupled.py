# SPDX-License-Identifier: GPL-3.0-or-later
"""Native assembled FGMRES with SIMPLE/PCD lower or full block factorization."""
import ctypes as ct
import os,time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from .pcd import PressureAux
from .amg_nodals import make_plan,configure,inverse_diagonal
P=ct.c_void_p; I=ct.c_int; F=ct.c_double

class Desc(ct.Structure):
    _fields_=[('n',I),('m',I),('nnz',I),('r',P),('c',P),('v',P)]
class Level(ct.Structure):
    _fields_=[('a',Desc),('p',Desc),('r',Desc),('di',P),('inv',P)]
class Options(ct.Structure):
    _fields_=[(s,I) for s in 'factor pcd cleanup sweeps cycles restart cap aux_pcg aux_cap'.split()]+[(s,F) for s in 'damping tol ms ps aux_tol'.split()]
class Result(ct.Structure):
    _fields_=[('it',I),('converged',I)]+[(s,F) for s in 'rel mom cont initial'.split()]+[(s,I) for s in 'mmax kmax msum ksum aux_calls'.split()]+[(s,F) for s in 'mrel krel'.split()]

def keep_ptr(a,keep,dtype=np.float64):
    a=np.ascontiguousarray(a,dtype=dtype);keep.append(a);return P(a.ctypes.data) if a.size else None

def desc(a,keep):
    a=a.tocsr();a.sort_indices();return Desc(*a.shape,a.nnz,keep_ptr(a.indptr,keep,np.int32),keep_ptr(a.indices,keep,np.int32),keep_ptr(a.data,keep))

class AMGPlan:
    def __init__(self,A,terminal=64):
        self.terminal=terminal;self.P=[];A=A.tocsr()
        if A.shape[0]>terminal:
            try:import pyamg
            except ImportError:raise RuntimeError('Install pyamg for assembled coarse mesh AMG (tiny matrices can use exact coarse inverse)')
            amg=pyamg.smoothed_aggregation_solver(A,symmetry='symmetric',max_coarse=terminal)
            self.P=[l.P.tocsr() for l in amg.levels[:-1]]
        self.update(A)
    def update(self,A):
        self.A=[A.tocsr()]
        for p in self.P:
            a=(p.T@self.A[-1]@p).tocsr();self.A.append(((a+a.T)*.5).tocsr())
        if self.A[-1].shape[0]>max(512,self.terminal*4):raise RuntimeError('AMG coarsening did not reach a small terminal grid')
    def pack(self,keep,safe=False,smoother="jacobi",omega=.72):
        levels=[];empty=sp.csr_matrix((0,0))
        for i,a in enumerate(self.A):
            d=a.diagonal();last=i==len(self.A)-1
            if np.any(~np.isfinite(d)) or np.any(d<=0):raise RuntimeError('Nonpositive AMG diagonal')
            p=empty if last else self.P[i];r=empty if last else p.T.tocsr()
            # Check terminal SPD rather than silently invert a pressure nullspace.
            inv=None
            if last:
                dense=a.toarray();np.linalg.cholesky((dense+dense.T)*.5);inv=keep_ptr(np.linalg.inv(dense),keep)
            # Native Jacobi uses .72 as its fixed multiplier. MCGS uses
            # the packed weighted inverse diagonal directly.
            di=inverse_diagonal(a,smoother,omega,safe or smoother!='jacobi')
            if smoother!='mcgs':di=di/.72
            levels.append(Level(desc(a,keep),desc(p,keep),desc(r,keep),keep_ptr(di,keep),inv))
        a=(Level*len(levels))(*levels);keep.append(a);return a,len(levels)

def node_blocks(A):
    nv=A.shape[0];nf=nv//3
    if nf*3!=nv:raise ValueError('Expected component-major 3-component free velocity')
    ix=np.arange(nf);h=np.empty((nf,3,3))
    for a in range(3):
        for b in range(3):h[:,a,b]=np.asarray(A[ix+a*nf,ix+b*nf]).ravel()
    sym=(h+h.transpose(0,2,1))*.5
    if np.any(np.linalg.eigvalsh(sym)[:,0]<=0):raise ValueError('Nonpositive symmetric momentum diagonal block')
    iv=np.linalg.inv(h);qi=np.linalg.inv(sym)
    r=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,:,None],qi.shape)
    c=np.broadcast_to(ix[:,None,None]+nf*np.arange(3)[None,None,:],qi.shape)
    Q=sp.coo_matrix((qi.ravel(),(r.ravel(),c.ravel())),shape=A.shape).tocsr()
    return iv,qi,Q

def color_nodes(A):
    nf=A.shape[0]//3;a=A.tocoo();mask=np.ones(a.nnz,dtype=bool)
    r=a.row[mask]%nf;c=a.col[mask]%nf;adj=sp.coo_matrix((np.ones(len(r),dtype=bool),(r,c)),shape=(nf,nf)).tocsr();adj=(adj+adj.T).tocsr()
    color=np.full(nf,-1,np.int32)
    for i in range(nf):
        used=set(color[adj.indices[adj.indptr[i]:adj.indptr[i+1]]]);k=0
        while k in used:k+=1
        color[i]=k
    if np.any((r!=c)&(color[r]==color[c])):raise RuntimeError('Invalid native momentum coloring')
    groups=[np.flatnonzero(color==i) for i in range(color.max()+1)]
    return np.r_[0,np.cumsum([len(g) for g in groups])].astype(np.int32),np.concatenate(groups).astype(np.int32)

class CoupledSolver:
    def __init__(self,backend,libdir):
        self.backend=backend;self.libdir=Path(libdir);self.lib=ct.CDLL(str(Path(libdir)/('libunified_gpu.so' if backend=='gpu' else 'libunified_cpu.so')))
        if bool(self.lib.unified_is_cuda())!=(backend=='gpu'):raise RuntimeError('Wrong coupled native backend')
        self.lib.unified_solve_v2.argtypes=[ct.POINTER(Desc),ct.POINTER(Level),I,ct.POINTER(Level),I,ct.POINTER(Level),I,P,P,P,I,P,P,I,P,I,P,Options,P,P,ct.POINTER(Result),P,I]
        self.lib.unified_solve_v2.restype=I
        self.aux=None;self.splan=None;self.mplan=None;self.kplan=None;self.calls=0
    def solve(self,blocks,rhs,bc,uf,u,p,cfg,scales,mesh=None,nut=None,continuity_rhs=None,alpha=0.):
        Af,Bf,Df,Gf,C=blocks;uf=np.asarray(uf);n=len(p);nf=len(uf)//3
        if not np.array_equal(uf,np.concatenate([uf[:nf]+a*n for a in range(3)])):raise ValueError('Velocity free mask must be component-major')
        A=Af[uf][:,uf].tocsr();B=Bf[:,uf].tocsr();D=Df[:,uf].tocsr();G=Gf[uf].tocsr();C=C.tocsr()
        f=(rhs-Af@bc)[uf];g=-(Df@bc)
        if continuity_rhs is not None:
            gc=np.asarray(continuity_rhs,dtype=np.float64)
            if gc.shape!=(n,) or not np.isfinite(gc).all():raise ValueError('Invalid continuity history load')
            g=g+gc
        if not np.isfinite(alpha) or alpha<0:raise ValueError('Invalid PCD time coefficient')
        b=np.r_[f,g];x=np.r_[u[uf],p].astype(np.float64)
        iv,qi,Q=node_blocks(A)
        # Original NodalS positive Schur approximation (symmetric divergence block).
        use_pcd=cfg.get('schur','simple')=='pcd';factor=cfg.get('factorization','full');cleanup=bool(cfg.get('pcd_cleanup',False))
        if cfg.get('schur','simple') not in ('simple','pcd') or factor not in ('lower','full'):raise ValueError('Unknown Schur/factorization')
        sm,omega,sweeps=configure(cfg)
        if not use_pcd or cleanup:
            S=(C+B@Q@B.T).tocsr();S=((S+S.T)*.5).tocsr()
            if self.splan is None or self.calls%max(1,int(cfg.get('coupled_amg_rebuild',10)))==0:self.splan=make_plan(S,cfg,'coupled_schur',self.libdir)
            else:self.splan.update(S)
        if use_pcd:
            if mesh is None:raise ValueError('PCD requires named mesh')
            if self.aux is None:
                self.aux=PressureAux(mesh['X'],mesh['E'],mesh['inlet_faces'],mesh['outlet_faces'],bc)
                self.mplan=make_plan(self.aux.M,cfg,'mass',self.libdir);self.kplan=make_plan(self.aux.Ki,cfg,'laplacian',self.libdir)
                print('PCD_AUX',self.aux.audit(),flush=True)
            Fp=self.aux.convection_diffusion(u,cfg['nu'],nut,alpha=alpha)
            inside,outside,kdi=self.aux.free,self.aux.out,1/self.aux.kdiag
        else:Fp=sp.csr_matrix((0,0));inside=outside=np.empty(0,np.int32);kdi=np.empty(0)
        aux_mode=cfg.get('pcd_aux_solver','vcycle')
        if aux_mode not in ('vcycle','pcg'):raise ValueError('pcd_aux_solver must be vcycle or pcg')
        aux_pcg=use_pcd and aux_mode=='pcg'
        off,ids=color_nodes(A);keep=[];mats=(Desc*5)(*[desc(m,keep) for m in (A,G,D,C,Fp)])
        sl,ns=self.splan.pack(keep,smoother=sm,omega=omega,safe=True) if not use_pcd or cleanup else (None,0);ml,nm=self.mplan.pack(keep,safe=aux_pcg,smoother=sm,omega=omega) if use_pcd else (None,0);kl,nk=self.kplan.pack(keep,safe=aux_pcg,smoother=sm,omega=omega) if use_pcd else (None,0)
        ptr=lambda a,d=np.float64:keep_ptr(a,keep,d)
        # Initial defect-based tolerance in a weighted momentum/continuity norm.
        opt=Options(int(factor=='full'),int(use_pcd),int(cleanup),int(cfg.get('coupled_momentum_sweeps',4)),int(cfg.get('coupled_amg_cycles',1)),int(cfg.get('fgmres_restart',24)),int(cfg.get('fgmres_maxiter',240)),int(aux_pcg),int(cfg.get('pcd_aux_maxiter',500)),float(cfg.get('coupled_momentum_damping',.8)),float(cfg.get('fgmres_rtol',1e-3)),max(float(scales[0]),1e-30),max(float(scales[1]),1e-30),float(cfg.get('pcd_aux_rtol',1e-7)))
        if not 0<opt.damping<=1:raise ValueError('Invalid smoother damping')
        res=Result();msg=ct.create_string_buffer(2048)
        status=self.lib.unified_solve_v2(mats,sl,ns,ml,nm,kl,nk,ptr(iv),ptr(qi),ptr(off,np.int32),len(off)-1,ptr(ids,np.int32),ptr(inside,np.int32),len(inside),ptr(outside,np.int32),len(outside),ptr(kdi),opt,ptr(b),P(x.ctypes.data),ct.byref(res),msg,2048)
        if status:raise RuntimeError(msg.value.decode())
        # Independently audit the actual physical operator on host (never use preconditioned norm for acceptance).
        uv,pv=x[:len(uf)],x[len(uf):];rm=np.linalg.norm(f-A@uv-G@pv)/opt.ms;rc=np.linalg.norm(g-D@uv+C@pv)/opt.ps
        rel=float(np.hypot(rm,rc)/max(res.initial,1e-30));self.calls+=1
        if not np.isfinite(rel) or abs(np.hypot(rm,rc)-np.hypot(res.mom,res.cont))>1e-8*max(1.,res.initial):raise RuntimeError('Native/host true residual disagreement')
        converged=bool(res.converged and (np.hypot(rm,rc)<=max(1e-13,1.01*opt.tol*res.initial)))
        h=dict(rm=float(rm),rc=float(rc),predictor=float(rm),pressure=float(rc),pcg=0,miss=int(not converged),fgmres_iterations=int(res.it),fgmres_true_relative=rel,linear_converged=converged,linear_solver='fgmres',schur=cfg.get('schur','simple'),factorization=factor)
        h.update(amg_backend=cfg.get('unified_amg','pyamg'),amg_smoother=sm)
        if self.calls==1:print('COUPLED_AMG',h['amg_backend'],sm,'sweeps',sweeps,'Schur',None if self.splan is None else [a.shape[0] for a in self.splan.A],'mass',None if self.mplan is None else [a.shape[0] for a in self.mplan.A],'Laplacian',None if self.kplan is None else [a.shape[0] for a in self.kplan.A],flush=True)
        print(f'COUPLED {h["schur"]}-{factor} FG={res.it} true_rel={rel:.6e} mom={rm:.6e} cont={rc:.6e} converged={converged}',flush=True)
        if aux_pcg:
            stats=dict(calls=res.aux_calls,mass_max_it=res.mmax,laplacian_max_it=res.kmax,mass_total_it=res.msum,laplacian_total_it=res.ksum,mass_max_true_rel=res.mrel,laplacian_max_true_rel=res.krel)
            h['pcd_aux_pcg']=stats
            print('PCD_AUX_PCG',stats,flush=True)
        if not converged and not cfg.get('allow_linear_miss',False):raise RuntimeError('FGMRES failed true residual target; use more iterations or preconditioner sweeps')
        return uv.copy(),pv.copy(),[h]


def install(Native,libdir):
    original_simple=Native.simple;original_flow=Native.flow
    if getattr(Native,'_unified_installed',False):return
    def flow(self,u,nut,k,*args,**kw):
        self._unified_nut=nut
        return original_flow(self,u,nut,k,*args,**kw)
    def simple(self,blocks,rhs,bc,uf,u,p,cfg,scales):
        if cfg.get('flow_solver','simple')=='simple':return original_simple(self,blocks,rhs,bc,uf,u,p,cfg,scales)
        if cfg.get('flow_solver')!='fgmres':raise ValueError('flow_solver must be simple or fgmres')
        if self.compact or self.g4c2 or self.g4b_bc:raise ValueError('FGMRES requires complete assembled physical matrix; disable compact/fused route')
        if not hasattr(self,'_unified_solver'):
            self._unified_solver=CoupledSolver(cfg['backend'],libdir)
            with np.load(cfg['mesh']) as f:self._unified_mesh={k:f[k] for k in ('X','E','inlet_faces','outlet_faces')}
        t=time.perf_counter();result=self._unified_solver.solve(blocks,rhs,bc,uf,u,p,cfg,scales,self._unified_mesh,getattr(self,'_unified_nut',None));self.stats['fgmres_native_total']=self.stats.get('fgmres_native_total',0.)+time.perf_counter()-t;return result
    Native.flow=flow;Native.simple=simple;Native._unified_installed=True
