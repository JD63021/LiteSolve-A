#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
import os, sys, ctypes as ct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from unified.coupled import AMGPlan, CoupledSolver, Level, P, I, F, keep_ptr
from unified.amg_nodals import configure, NodalPlan
from test_aux_pcg import plan,tridiag
from test_coupled import fixture
backend=os.environ.get('TEST_BACKEND','cpu');libdir=Path(os.environ.get('UNIFIED_LIBDIR',ROOT/'build'))
lib=CoupledSolver(backend,libdir).lib
lib.unified_aux_audit.argtypes=[ct.POINTER(Level),I,P,P,I,I,F,I,ct.POINTER(I),ct.POINTER(F),P,I];lib.unified_aux_audit.restype=I

def apply(p,b,s,w,mode=0,tol=1e-8):
    keep=[];l,n=p.pack(keep,safe=True,smoother=s,omega=w);x=np.zeros_like(b);it=I();rel=F();msg=ct.create_string_buffer(1024)
    rc=lib.unified_aux_audit(l,n,keep_ptr(b,keep),P(x.ctypes.data),mode,1,tol,500,ct.byref(it),ct.byref(rel),msg,len(msg))
    if rc:raise RuntimeError(msg.value.decode())
    true=np.linalg.norm(p.A[0]@x-b)/np.linalg.norm(b)
    assert abs(true-rel.value)<1e-9*max(1.,true)
    if mode:assert true<=tol*1.01
    return x,it.value,true

def main():
    use_nodals=not bool(os.getenv('TEST_SMOOTHERS_ONLY'))
    nx=ny=40;Ix=sp.eye(nx,format='csr');Iy=sp.eye(ny,format='csr')
    M=sp.kron(tridiag(nx,4,1),tridiag(ny,4,1),format='csr')/36
    K=sp.kron(tridiag(nx,2,-1),Iy,format='csr')+100*sp.kron(Ix,tridiag(ny,2,-1),format='csr')
    rng=np.random.default_rng(101);b=rng.normal(size=nx*ny);c=rng.normal(size=nx*ny)
    for name,A in [('mass',M),('laplacian',K)]:
        p=NodalPlan(A,dict(cf_theta=.25,cf_pmax=8),name,libdir) if use_nodals else plan(A,nx,ny)
        assert len(p.A)>1
        if use_nodals:
            for i,T in enumerate(p.P):
                exact=T.T@p.A[i]@T;assert np.linalg.norm((exact-p.A[i+1]).data)/max(np.linalg.norm(exact.data),1e-30)<1e-11
            assert np.allclose(np.asarray(p.P[0].sum(axis=1)).ravel(),1)
            p.update(A*1.01)
            for i,T in enumerate(p.P):
                exact=T.T@p.A[i]@T;assert np.linalg.norm((exact-p.A[i+1]).data)/max(np.linalg.norm(exact.data),1e-30)<1e-11
            print('PASS native PMIS hierarchy and PtAP refresh',name,flush=True)
        ref=spsolve(p.A[0],b)
        for s in ('l1jacobi','mcgs'):
            _,w,_=configure(dict(unified_amg_smoother=s))
            x1,_,r1=apply(p,b,s,w);z,_,_=apply(p,c,s,w)
            # Symmetry of a single complete V-cycle and positive quadratic form.
            asym=abs(b@z-c@x1)/max(abs(b@z),abs(c@x1),1e-30)
            assert asym<2e-9 and b@x1>0,(name,s,asym)
            x,it,rel=apply(p,b,s,w,1);err=np.linalg.norm(x-ref)/np.linalg.norm(ref)
            assert err<2e-6
            print('PASS',backend,name,s,'levels',[a.shape[0] for a in p.A],'symmetry',asym,'V-cycle',r1,'PCG',it,'rel',rel,'error',err,flush=True)
    # Actual coupled solver, forced multilevel on the tetrahedral fixture.
    if use_nodals:
        blocks,rhs,bc,uf,u,p,mesh,ref=fixture()
        for sm in ('l1jacobi','mcgs'):
            for schur in ('simple','pcd'):
                for factor in ('lower','full'):
                    cfg=dict(nu=.1,unified_amg='nodals',unified_amg_smoother=sm,unified_amg_terminal=4,schur=schur,factorization=factor,pcd_aux_solver='pcg',pcd_aux_rtol=1e-10,fgmres_rtol=1e-9,fgmres_restart=48,fgmres_maxiter=250)
                    sol=CoupledSolver(backend,libdir);uv,pv,h=sol.solve(blocks,rhs,bc,uf,u,p,cfg,(.05,.05),mesh)
                    err=np.linalg.norm(np.r_[uv,pv]-ref)/np.linalg.norm(ref);assert err<1e-7,(sm,schur,factor,err)
                    print('PASS NodalS PMIS coupled',backend,sm,schur,factor,err,flush=True)
if __name__=='__main__':main()
