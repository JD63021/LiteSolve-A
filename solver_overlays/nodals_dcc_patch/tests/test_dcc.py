#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check native DCC basis, pressure shift, physical reconstruction and complete operator rotation."""
import sys,os,itertools
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from unified.dcc_assembly import Assembly,physical_cells
from unified.dcc_geometry import setup,trace

def fixture(N=3):
    X=np.array(list(itertools.product(np.linspace(0,1,N+1),repeat=3)));E=[];n=N+1
    ix=lambda i:i[0]*n*n+i[1]*n+i[2]
    for pos in itertools.product(range(N),repeat=3):
        for perm in itertools.permutations(range(3)):
            p=np.array(pos);t=[ix(p)]
            for a in perm:p[a]+=1;t.append(ix(p))
            E.append(t)
    E=np.asarray(E,'i4');det=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1));neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    f=np.sort(E[:,[[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1);f,c=np.unique(f,axis=0,return_counts=True);f=f[c==1];inlet=np.all(X[f,0]==0,axis=1);outlet=np.all(X[f,0]==1,axis=1);walls=f[~(inlet|outlet)]
    return dict(X=X,E=E,wall_faces=walls,traction_faces=walls,inlet_faces=f[inlet],outlet_faces=f[outlet])

def make(m,backend):
    g=setup(m);off=np.r_[0,np.cumsum(np.where(g.mask!=0,27,4))].astype('i4')
    # Positive deterministic synthetic distance by local q index. Same under rotation.
    d=np.linspace(.05,.25,int(off[-1]));return Assembly(m,.01,backend,ROOT/'build',d,off,4.)

def rel(a,b):
    if sp.issparse(a):return float(sp.linalg.norm(a-b)/max(sp.linalg.norm(b),1e-30))
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))

def main():
    backend=os.getenv('TEST_BACKEND','cpu');m=fixture();a=make(m,backend);g=a.g;X=g.X;n=g.n
    Q,_=np.linalg.qr(np.array([[1.,2.,3.],[4.,2.,-1.],[2.,-3.,4.]]));Q[:,0]*=np.linalg.det(Q)
    mr=dict(m,X=X@Q.T);b=make(mr,backend);u=np.c_[.2+.03*X[:,1],.02*X[:,2],.01*X[:,0]];k=.003+.001*X[:,0];t=.08+.005*X[:,1];nut=.0001*(1+X[:,2]);U=u.T.copy().ravel();Ur=(u@Q.T).T.copy().ravel()
    M,f,w=a.flow(U,nut,k);N,fr,wr=b.flow(Ur,nut,k);T=sp.kron(Q,sp.eye(n),format='csr');A,B,D,G,C=M
    errs=[rel(N[0],T@A@T.T),rel(N[1],B@T.T),rel(N[2],D@T.T),rel(N[3],T@G),rel(N[4],C),rel(fr,T@f),rel(wr[:,:3],w[:,:3]@Q.T),rel(wr[:,3:],w[:,3:])]
    for mode in (0,1,2):
        z=a.scalar(U,k,t,mode);v=b.scalar(Ur,k,t,mode)
        errs+=([rel(v,z)] if mode==2 else [rel(v[0],z[0]),rel(v[1],z[1])])
    errs.append(rel(physical_cells(b.g,u@Q.T),physical_cells(g,u)@Q.T))
    assert max(errs)<2e-10,errs
    print('DCC_ROTATION',backend,errs,flush=True)
    # Normal trace invariance and exact pressure-shift identity for natural traction.
    tr=trace(g,u,True);print('DCC_WALL',tr,'geometry',a.audit,flush=True);assert tr['max_abs_vertex_un']<1e-12
    nodes=np.unique(m['inlet_faces']);free=np.setdiff1d(np.arange(n),nodes);uf=np.concatenate([free+i*n for i in range(3)])
    load=np.zeros_like(X);F=m['outlet_faces'];tri=X[F];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal*=np.sign(normal[:,0])[:,None];np.add.at(load,F.ravel(),np.repeat(-normal/6,3,axis=0))
    err=rel((G@np.ones(n))[uf],load.T.ravel()[uf]);print('DCC_PRESSURE_SHIFT',err,flush=True);assert err<1e-11
    # Compare actual frozen algebraic solution after rotation (direct reference).
    bc=np.zeros(3*n);bc[nodes]=.2;bc_r=T@bc
    def solve(blocks,rhs,bc):
        A,B,D,G,C=blocks;H=sp.bmat([[A[uf][:,uf],G[uf]],[D[:,uf],-C]],format='csc');rhs=np.r_[(rhs-A@bc)[uf],-D@bc];y=spsolve(H,rhs);assert rel(H@y,rhs)<1e-9;v=bc.copy();v[uf]=y[:len(uf)];return v,y[len(uf):]
    x,p=solve(M,f,bc);y,q=solve(N,fr,bc_r);print('DCC_FROZEN_SOLVE',backend,rel(y,T@x),rel(q,p),flush=True);assert max(rel(y,T@x),rel(q,p))<1e-9
    if backend=='gpu':
        ref=make(m,'cpu');Z,z,zw=ref.flow(U,nut,k);e=[rel(m0,m1) for m0,m1 in zip(M,Z)]+[rel(f,z),rel(w,zw)]
        for mode in (0,1,2):
            s=a.scalar(U,k,t,mode);r=ref.scalar(U,k,t,mode);e+=([rel(s,r)] if mode==2 else [rel(s[0],r[0]),rel(s[1],r[1])])
        print('DCC_CPU_GPU',e,flush=True);assert max(e)<2e-10
    print('PASS',backend,'DCC volume/face/pressure/scalars/rotation/frozen solve',flush=True)
if __name__=='__main__':main()
