# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent quadrature and direct-solve regression for transient native assembly."""
import sys,os,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from unified.transient_assembly import Assembly,bdf_coefficients
from unified.transient import march,residual
from unified.coupled import CoupledSolver
from unified.pcd import PressureAux
from unified.ports_normal import normal_values


def fixture(n=3):
    X=np.array(list(itertools.product(*[np.linspace(0,l,n) for l in (2.,1.,1.)])));E=[]
    for ijk in itertools.product(range(n-1),repeat=3):
        for perm in itertools.permutations(range(3)):
            a=np.array(ijk);t=[np.ravel_multi_index(tuple(a),(n,n,n))]
            for d in perm:a[d]+=1;t.append(np.ravel_multi_index(tuple(a),(n,n,n)))
            E.append(t)
    E=np.array(E,np.int32);F=np.sort(E[:,[[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1);F,c=np.unique(F,axis=0,return_counts=True);F=F[c==1]
    inlet=F[(X[F,0]==0).all(1)];out=F[(X[F,0]==2).all(1)];walls=F[~((X[F,0]==0).all(1)|(X[F,0]==2).all(1))]
    nodes=np.unique(inlet);bc=np.zeros_like(X);area=np.linalg.norm(np.cross(X[inlet[:,1]]-X[inlet[:,0]],X[inlet[:,2]]-X[inlet[:,0]]),axis=1)/2
    bc[nodes]=normal_values(X,inlet,area,np.tile([-1.,0,0],(len(area),1)),nodes,dict(speed_m_s=.2,normalize_flux=True),np.unique(walls))
    free=np.setdiff1d(np.arange(len(X)),np.union1d(nodes,np.unique(walls)));uf=np.concatenate([free+a*len(X) for a in range(3)])
    return dict(X=X,E=E,inlet_faces=inlet,outlet_faces=out),bc.T.ravel(),uf


def reference(ass,u,h,cfg,alpha,invdt):
    # Independent weak-form quadrature using vector basis functions, rather
    # than the native scalar nodal-pair reduction.
    n=ass.n;mat=np.zeros((4*n,4*n));rhs=np.zeros(4*n);B=np.zeros((n,3*n));nu=cfg['nu'];graddiv=cfg['graddiv'];supg=cfg['supg'];pspg=cfg['pspg']
    eye=np.eye(3)
    for ids in ass.E:
        x=ass.X[ids];J=(x[1:]-x[0]).T;V=abs(np.linalg.det(J))/6;gi=np.linalg.inv(J);grad=np.r_[-gi.sum(0)[None,:],gi];metric=.75*grad.T@grad;m2=np.sum(metric**2);g2=.25*np.sum(grad**2)
        vi=np.concatenate([ids+a*n for a in range(3)]);pi=ids+3*n;uvw=u[vi].reshape(3,4);hv=h[vi].reshape(3,4)
        gv=np.array([eye[a][:,None]*grad[i][None,:] for a in range(3) for i in range(4)]);div=np.trace(gv,axis1=1,axis2=2)
        for q in range(4):
            N=np.full(4,.13819660112501051518);N[q]=.58541019662496845446;weight=V/4;v=np.array([eye[a]*N[i] for a in range(3) for i in range(4)])
            wind=uvw@N;lag=hv@N;adv=gv@wind;strong=adv+alpha*v;tau=1/np.sqrt(36*nu**2*m2+4*invdt**2+wind@metric@wind);tc=1/(tau*g2)
            visc=np.einsum('iab,jab->ij',gv,gv+gv.transpose(0,2,1))-2/3*np.outer(div,div)
            a=nu*visc+v@strong.T+graddiv*tc*np.outer(div,div)+supg*tau*adv@strong.T
            b=-np.outer(N,div);d=b-pspg*tau*grad@strong.T;g=b.T+supg*tau*adv@grad.T;c=-pspg*tau*grad@grad.T
            mat[np.ix_(vi,vi)]+=weight*a;mat[np.ix_(pi,vi)]+=weight*d;mat[np.ix_(vi,pi)]+=weight*g;mat[np.ix_(pi,pi)]+=weight*c;B[np.ix_(ids,vi)]+=weight*b
            rhs[vi]+=weight*(v+supg*tau*adv)@lag;rhs[pi]-=weight*pspg*tau*grad@lag
    return mat,rhs,B

class Direct:
    def solve(self,blocks,f,bc,uf,u,p,cfg,scales,mesh=None,continuity_rhs=None,alpha=0.):
        A,B,D,G,C=blocks;g=continuity_rhs
        H=sp.bmat([[A[uf][:,uf],G[uf]],[D[:,uf],-C]],format='csr');b=np.r_[(f-A@bc)[uf],g-D@bc];z=spsolve(H,b);rel=np.linalg.norm(H@z-b)/max(np.linalg.norm(b),1e-30);assert rel<1e-10
        return z[:len(uf)],z[len(uf):],[dict(fgmres_iterations=0,fgmres_true_relative=rel,linear_converged=True)]


def main():
    backend=os.getenv('TEST_BACKEND','cpu');libdir=Path(os.getenv('UNIFIED_LIBDIR',ROOT/'build'));mesh,bc,uf=fixture();ass=Assembly(mesh['X'],mesh['E'],backend,libdir);n=ass.n
    cfg=dict(nu=.1,graddiv=1.,supg=1.,pspg=1.,dt=.5,n_steps=3,picard_rtol=1e-6,picard_atol=1e-10,picard_maxiter=25,fgmres_rtol=1e-7,fgmres_restart=32,fgmres_maxiter=240,coupled_momentum_sweeps=4,unified_amg='nodals' if (libdir/'libnodals_pmis_host.so').exists() else 'pyamg',unified_amg_smoother='l1jacobi')
    rng=np.random.default_rng(27);u=rng.normal(size=3*n)*.2;h=rng.normal(size=3*n)*.1
    for alpha,invdt in ((0.,0.),(2.,2.),(3.,2.)):
        blocks,f,g=ass.assemble(u,h,cfg,alpha,invdt);A,B,D,G,C=blocks;H=sp.bmat([[A,G],[D,-C]]).toarray();ref,rr,br=reference(ass,u,h,cfg,alpha,invdt)
        errs=[np.linalg.norm(H-ref)/np.linalg.norm(ref),np.linalg.norm(np.r_[f,g]-rr)/np.linalg.norm(rr),np.linalg.norm(B.toarray()-br)/np.linalg.norm(br)]
        assert max(errs)<2e-13,errs;print('TRANSIENT_QUADRATURE_PASS',backend,alpha,errs,flush=True)
    # Temporal mass and history exactly cancel for constant-in-time fields,
    # even with SUPG/PSPG. Use identical stabilization timescale in both calls.
    b0,f0,g0=ass.assemble(u,np.zeros_like(u),cfg,0.,2.);b1,f1,g1=ass.assemble(u,3*u,cfg,3.,2.);p=rng.normal(size=n)
    r0=residual(b0,f0,g0,uf,u,p);r1=residual(b1,f1,g1,uf,u,p)
    assert max(np.linalg.norm(a-b) for a,b in zip(r0,r1))<1e-12
    assert np.linalg.norm(g1)>0;print('TRANSIENT_HISTORY_CANCELLATION_PASS',flush=True)
    old=np.ones(3*n)*2;older=np.ones(3*n)*1.5
    a,h2,order=bdf_coefficients('bdf2',2,.5,old,older);assert a==3 and order==2 and np.allclose(h2,6.5)
    a,h1,order=bdf_coefficients('bdf2',1,.5,old,older);assert a==2 and order==1 and np.allclose(h1,4.)
    load=np.zeros(3*n)
    for scheme in ('bdf1','bdf2'):
        cfg.update(time_scheme=scheme,schur='simple',factorization='full',pcd_cleanup=False)
        direct=[];march(ass,Direct(),cfg,bc,uf,load,mesh,lambda r,u,p,*_:direct.append((r.copy(),u.copy(),p.copy())))
        for schur in ('simple','pcd'):
            cfg.update(schur=schur,pcd_cleanup=schur=='pcd');records=[]
            sol=CoupledSolver(backend,libdir);march(ass,sol,cfg,bc,uf,load,mesh,lambda r,u,p,*_:records.append((r.copy(),u.copy(),p.copy())))
            assert len(records)==len(direct)==3;errs=[]
            for (r,u,p),(rd,ud,pd) in zip(records,direct):
                e=np.linalg.norm(np.r_[u-ud,p-pd])/max(np.linalg.norm(np.r_[ud,pd]),1e-30);errs.append(e);assert e<3e-5,(scheme,schur,e)
                assert r['step_r']<=r['step_target'] and r['linear_converged']
            assert [r[0]['bdf_order'] for r in records]==([1,1,1] if scheme=='bdf1' else [1,2,2]);assert records[-1][0]['pspg_history_norm']>0
            print('TRANSIENT_MARCH_PASS',backend,scheme,schur,'relative direct-solve differences',errs,flush=True)
    # PCD temporal term restricted on exactly the existing auxiliary graph.
    pa=PressureAux(mesh['X'],mesh['E'],mesh['inlet_faces'],mesh['outlet_faces'],bc);F0=pa.convection_diffusion(bc,cfg['nu'],alpha=0);F1=pa.convection_diffusion(bc,cfg['nu'],alpha=3);Q=sp.diags(pa.mask);expected=3*(Q@pa.M@Q+sp.diags(pa.M.diagonal()*(1-pa.mask)))
    assert np.linalg.norm((F1-F0-expected).data)<1e-12;print('PCD_BDF_MASS_PASS',flush=True)
    ass.close();print('ALL_TRANSIENT_COMPONENT_TESTS_PASS',backend,flush=True)
if __name__=='__main__':main()
