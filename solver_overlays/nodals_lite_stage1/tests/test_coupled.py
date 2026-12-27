# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent small assembled block test: not a full NodalS CFD validation."""
import os,sys,tempfile,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from unified.pcd import PressureAux
from unified.coupled import CoupledSolver
from unified.ports_normal import normal_values


def fixture():
    q=np.linspace(0,1,3);X=np.array([(i,j,k) for i in q for j in q for k in q]);E=[]
    nid=lambda i,j,k:i*9+j*3+k
    import itertools
    for i,j,k in itertools.product(range(2),repeat=3):
        for order in itertools.permutations(range(3)):
            p=np.array([i,j,k]);ids=[nid(*p)]
            for a in order:p[a]+=1;ids.append(nid(*p))
            E.append(ids)
    E=np.array(E,np.int32);F=np.sort(E[:,[[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1);F,c=np.unique(F,axis=0,return_counts=True);F=F[c==1]
    inlet=F[(X[F,0]==0).all(1)];out=F[(X[F,0]==1).all(1)]
    walls=F[~((X[F,0]==0).all(1)|(X[F,0]==1).all(1))]
    bc=np.zeros_like(X);nodes=np.unique(inlet);a=np.linalg.norm(np.cross(X[inlet[:,1]]-X[inlet[:,0]],X[inlet[:,2]]-X[inlet[:,0]]),axis=1)/2
    bc[nodes]=normal_values(X,inlet,a,np.tile([-1.,0,0],(len(a),1)),nodes,dict(speed_m_s=.3,normalize_flux=True),np.unique(walls))
    aux=PressureAux(X,E,inlet,out,bc.T.ravel());assert abs(aux.robin_flux-.3)<1e-13
    assert abs(aux.R.sum()-.3)<1e-13;assert np.max(abs(aux.K@np.ones(len(X))))<1e-12
    Fp=aux.convection_diffusion(bc.T.ravel(),.1);assert Fp[aux.free][:,aux.out].nnz==0;assert Fp[aux.out][:,aux.free].nnz==0
    # Independent assembly of divergence and test operator, and reference full direct solve.
    B=[];n=len(X);nu=.1
    for d in range(3):
        vals=np.broadcast_to(aux.vol[:,None,None]*aux.grad[:,None,:,d]/4,(len(E),4,4));B.append(aux.assemble(vals))
    B=sp.hstack(B,format='csr');A=sp.block_diag([nu*aux.K+.1*aux.M]*3,format='csr');D=B;G=-B.T.tocsr();C=.05*aux.K
    free=np.setdiff1d(np.arange(n),np.union1d(nodes,np.unique(walls)));uf=np.concatenate([free+d*n for d in range(3)]);bc=bc.T.ravel();rng=np.random.default_rng(123);rhs=rng.normal(size=3*n)*.005
    H=sp.bmat([[A[uf][:,uf],G[uf]],[D[:,uf],-C]],format='csr');b=np.r_[(rhs-A@bc)[uf],-D@bc];ref=spsolve(H,b)
    mesh=dict(X=X,E=E,inlet_faces=inlet,outlet_faces=out)
    return (A,B,D,G,C),rhs,bc,uf,bc.copy(),np.zeros(n),mesh,ref

def main():
    backend=os.getenv('TEST_BACKEND','cpu');libdir=Path(os.getenv('UNIFIED_LIBDIR',ROOT/'build'))
    b,r,bc,uf,u,p,mesh,ref=fixture();print('Independent mesh',len(mesh['X']),len(mesh['E']))
    for schur in ('simple','pcd'):
        for factor in ('lower','full'):
            sol=CoupledSolver(backend,libdir);cfg=dict(nu=.1,schur=schur,factorization=factor,fgmres_rtol=1e-10,fgmres_restart=32,fgmres_maxiter=250,coupled_momentum_sweeps=4)
            uv,pv,h=sol.solve(b,r,bc,uf,u,p,cfg,(.05,.05),mesh)
            err=np.linalg.norm(np.r_[uv,pv]-ref)/np.linalg.norm(ref)
            assert err<1e-8,(schur,factor,err);print('PASS',schur,factor,'relative solution error',err)
    # Hex-style optional SIMPLE cleanup after the PCD block application.
    sol=CoupledSolver(backend,libdir);cfg=dict(nu=.1,schur='pcd',factorization='full',pcd_cleanup=True,fgmres_rtol=1e-10,fgmres_maxiter=250)
    uv,pv,h=sol.solve(b,r,bc,uf,u,p,cfg,(.05,.05),mesh)
    err=np.linalg.norm(np.r_[uv,pv]-ref)/np.linalg.norm(ref);assert err<1e-8;print('PASS pcd cleanup relative solution error',err)
    # Exercise the native multilevel V-cycle and OpenMP loops on a larger
    # independent algebraic problem, without requiring pyamg in this test.
    from unified.coupled import AMGPlan
    n=400;I=sp.eye(n,format='csr');A=sp.diags(np.linspace(1,2,3*n),format='csr');B=sp.hstack([I,.2*I,.1*I],format='csr');D=B;G=-B.T.tocsr();C=.01*I
    rng=np.random.default_rng(19);rhs=rng.normal(size=3*n);bc0=np.zeros(3*n);uf0=np.arange(3*n);p0=np.zeros(n)
    H=sp.bmat([[A,G],[D,-C]],format='csr');ref0=spsolve(H,np.r_[rhs,p0]);sol=CoupledSolver(backend,libdir)
    # Manually provided valid injection graph to exercise Galerkin levels.
    plan=object.__new__(AMGPlan);plan.terminal=64;plan.P=[sp.coo_matrix((np.ones(n),(np.arange(n),np.arange(n)//8)),shape=(n,n//8)).tocsr()];sol.splan=plan;sol.calls=1
    uv,pv,h=sol.solve((A,B,D,G,C),rhs,bc0,uf0,bc0,p0,dict(nu=.1,schur='simple',factorization='full',fgmres_rtol=1e-10,fgmres_maxiter=100),(1.,1.))
    err=np.linalg.norm(np.r_[uv,pv]-ref0)/np.linalg.norm(ref0);assert err<1e-8;print('PASS 1600 unknown multilevel native solve relative error',err)
    # Disconnected inlet components with opposite normals must stay independent.
    f=np.array([[0,1,2],[3,4,5]]);X=np.zeros((6,3));a=np.ones(2);n=np.array([[1.,0,0],[-1.,0,0]])
    u=normal_values(X,f,a,n,np.arange(6),dict(speed_m_s=2.));assert np.allclose(u[:3],[-2,0,0]) and np.allclose(u[3:],[2,0,0])
    print('PASS independent inlet normals and PCD Robin/outlet auxiliary restriction')
if __name__=='__main__':main()
