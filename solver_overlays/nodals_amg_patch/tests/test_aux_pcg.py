#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Native PCG regression: exact discrete comparison and genuinely multilevel SPD tests."""
import ctypes as ct
import os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from unified.coupled import AMGPlan,CoupledSolver,Level,P,I,F,keep_ptr
from test_coupled import fixture

backend=os.environ.get('TEST_BACKEND','cpu')
libdir=Path(os.environ.get('UNIFIED_LIBDIR',ROOT/'build'))
solver=CoupledSolver(backend,libdir)
lib=solver.lib
lib.unified_aux_audit.argtypes=[ct.POINTER(Level),I,P,P,I,I,F,I,ct.POINTER(I),ct.POINTER(F),P,I]
lib.unified_aux_audit.restype=I

def audit(plan,b,mode,cycles=1,tol=1e-8,cap=500,expect_fail=False):
    keep=[];l,n=plan.pack(keep,safe=bool(mode));x=np.zeros_like(b);it=I();rel=F();msg=ct.create_string_buffer(1024)
    code=lib.unified_aux_audit(l,n,keep_ptr(b,keep),P(x.ctypes.data),mode,cycles,tol,cap,ct.byref(it),ct.byref(rel),msg,1024)
    if expect_fail:
        assert code and b'PCG failed' in msg.value,msg.value
        print('PASS explicit inner iteration-cap rejection:',msg.value.decode());return
    if code:raise RuntimeError(msg.value.decode())
    host=np.linalg.norm(plan.A[0]@x-b)/np.linalg.norm(b)
    assert abs(host-rel.value)<1e-9*max(1.,host),(host,rel.value)
    if mode:assert host<=1.01*tol,(host,tol)
    return x,it.value,host

def interp(n):
    # linear interpolation on every second node; no pyamg required for this test.
    nc=(n+1)//2;i=np.arange(n);k=i//2;odd=(i%2==1)&(k+1<nc)
    rows=np.r_[i,i[odd]];cols=np.r_[k,k[odd]+1];v=np.r_[np.where(odd,.5,1.),np.full(np.sum(odd),.5)]
    return sp.coo_matrix((v,(rows,cols)),shape=(n,nc)).tocsr()

def plan(A,nx,ny):
    p=object.__new__(AMGPlan);p.terminal=64;p.P=[]
    while nx*ny>64:
        px,py=interp(nx),interp(ny);p.P.append(sp.kron(px,py,format='csr'));nx,ny=px.shape[1],py.shape[1]
    p.update(A);return p

def tridiag(n,d,o):return sp.diags([np.full(n-1,o,dtype=float),np.full(n,d,dtype=float),np.full(n-1,o,dtype=float)],[-1,0,1],format='csr')

def main():
    b,r,bc,uf,u,p,mesh,ref=fixture()
    for factor in ('lower','full'):
        cfg=dict(nu=.1,schur='pcd',factorization=factor,pcd_aux_solver='pcg',pcd_aux_rtol=1e-11,fgmres_rtol=1e-10,fgmres_restart=32,fgmres_maxiter=250)
        sol=CoupledSolver(backend,libdir);uv,pv,h=sol.solve(b,r,bc,uf,u,p,cfg,(.05,.05),mesh)
        err=np.linalg.norm(np.r_[uv,pv]-ref)/np.linalg.norm(ref)
        assert err<1e-8 and h[0]['pcd_aux_pcg']['mass_max_true_rel']<=1e-11 and h[0]['pcd_aux_pcg']['laplacian_max_true_rel']<=1e-11
        assert h[0]['pcd_aux_pcg']['laplacian_max_it']==1 and h[0]['pcd_aux_pcg']['mass_max_it']==1
        print('PASS coupled PCD-PCG',factor,'solution error',err)
    nx,ny=40,40;Ix=sp.eye(nx,format='csr');Iy=sp.eye(ny,format='csr')
    M=sp.kron(tridiag(nx,4,1),tridiag(ny,4,1),format='csr')/36
    K=sp.kron(tridiag(nx,2,-1),Iy,format='csr')+100*sp.kron(Ix,tridiag(ny,2,-1),format='csr')
    rng=np.random.default_rng(101);rhs=rng.normal(size=nx*ny)
    for name,A in [('mass',M),('anisotropic laplacian',K)]:
        p=plan(A,nx,ny);ref=spsolve(A,rhs)
        x1,i1,r1=audit(p,rhs,0,cycles=1);x4,i4,r4=audit(p,rhs,0,cycles=4)
        x,it,rel=audit(p,rhs,1,tol=1e-8);err=np.linalg.norm(x-ref)/np.linalg.norm(ref)
        assert err<2e-6,(name,err)
        print('PASS multilevel',name,'levels',[a.shape[0] for a in p.A],'one_vcycle_rel',r1,'four_vcycle_rel',r4,'PCG_iters',it,'PCG_true_rel',rel,'direct_solution_error',err)
        audit(p,rhs,1,tol=1e-12,cap=1,expect_fail=True)

if __name__=='__main__':main()
