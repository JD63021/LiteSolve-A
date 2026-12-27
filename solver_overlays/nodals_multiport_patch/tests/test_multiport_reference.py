#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
import sys,time,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pathlib import Path
from scipy.sparse.linalg import spsolve
from unified.dcc_assembly import Assembly,physical_pcd
from unified.dcc_geometry import setup,trace
from unified.coupled import CoupledSolver
from wall_distance import evaluate
from test_multiport import fixture
m,patches,U,load,unit,total=fixture(False,False);U*=3;load*=18
X,E=m['X'],m['E'];g=setup(m);n=len(X);dist,off,_=evaluate(X,E,m['wall_faces'],g.mask,threads=4);ass=Assembly(m,1.5e-5,'cpu',ROOT/'build',dist,off);physical_pcd(g)
ids=np.unique(m['inlet_faces']);wall=np.unique(m['wall_faces']);free=np.setdiff1d(np.arange(n),ids);uf=np.concatenate([free+j*n for j in range(3)]);fixedt=np.union1d(ids,wall);ft=np.setdiff1d(np.arange(n),fixedt);bc=U.T.copy().ravel();kb=np.zeros(n);tb0=np.zeros(n);ki=1.5*(.05*3)**2;ti=.09**.25*.0021/np.sqrt(ki);kbc=np.full(n,ki);tbc=np.full(n,ti);right=np.unique(patches['inlet_right']);kbc[right]=1.5*(.05*2.4)**2;tbc[right]=.09**.25*.0021/np.sqrt(kbc[right]);kb[ids]=kbc[ids];wden=np.bincount(g.W.ravel(),weights=np.repeat(g.area/3,3),minlength=n)
for mode in ('simple','hybrid'):
    c=dict(nu=1.5e-5,unified_amg='nodals',unified_amg_smoother='l1jacobi',coupled_momentum_sweeps=4,coupled_momentum_damping=.8,coupled_amg_cycles=1,fgmres_rtol=1e-3,fgmres_restart=24,fgmres_maxiter=240,factorization='full',coupled_amg_rebuild=10,pcd_aux_solver='vcycle',schur='simple' if mode=='simple' else 'pcd',pcd_cleanup=mode=='hybrid');solver=CoupledSolver('cpu',ROOT/'build');u=bc.copy();p=np.zeros(n);k=kbc.copy();tau=tbc.copy();nut=ass.scalar(u,k,tau,2);base=None
    def assemble():
        a,f,w=ass.flow(u,nut,k);return a,f+load,w
    def res(a,f):
        A,B,D,G,C=a;return np.linalg.norm((f-A@u-G@p)[uf]),np.linalg.norm(D@u-C@p)
    def scalar(which,free,b):
        A,f=ass.scalar(u,k,tau,which);z=b.copy();z[free]=spsolve(A[free][:,free].tocsc(),(f-A@b)[free]);return z
    for step in range(1,301):
        a,f,w=assemble();num=np.bincount(g.W.ravel(),weights=np.repeat(g.area*np.log(np.maximum(w[:,7],1e-8))/3,3),minlength=n);tb=tau.copy();tb[wall]=np.exp(-num[wall]/wden[wall]);tb[ids]=tbc[ids];tau[fixedt]=tb[fixedt]
        if base is None:
            A,B,D,G,C=a;rm,rc=res(a,f);sc=np.full(3*n,3.);base=(max(rm,.001*np.linalg.norm((abs(A)@sc)[uf])),max(rc,.001*np.linalg.norm(abs(D)@sc)))
        uv,pv,h=solver.solve(a,f,bc,uf,u,p,c,base,m,nut);y=bc.copy();y[uf]=uv;ch=np.linalg.norm(np.r_[y-u,pv-p])/max(np.linalg.norm(np.r_[y,pv]),1e-30);u+=.7*(y-u);p+=.7*(pv-p)
        ky=np.maximum(scalar(0,free,kb),1e-12);kc=np.linalg.norm(ky-k)/np.linalg.norm(k);k+=.7*(ky-k);k[ids]=kbc[ids]
        tb0[fixedt]=tb[fixedt];ty=np.clip(scalar(1,ft,tb0),np.maximum(1e-8,tau/2),np.minimum(1e4,tau*2));ty[fixedt]=tb[fixedt];tc=np.linalg.norm(ty-tau)/np.linalg.norm(tau);tau+=.7*(ty-tau);tau[ids]=tbc[ids];nut+=.7*(ass.scalar(u,k,tau,2)-nut)
        if step%10==0 or max(ch,kc,tc)<1e-4:
            a,f,w=assemble();rm,rc=np.array(res(a,f))/base;print('PROGRESS',mode,step,rm,rc,ch,kc,tc,flush=True)
            if step>=20 and max(ch,kc,tc)<1e-4 and max(rm,rc)<1e-3:break
    print('MANIFOLD_RESULT',mode,step,rm,rc,ch,kc,tc,trace(g,u.reshape(3,n).T,True),flush=True)
    if max(ch,kc,tc)>1e-4 or max(rm,rc)>1e-3:raise RuntimeError('not converged')
