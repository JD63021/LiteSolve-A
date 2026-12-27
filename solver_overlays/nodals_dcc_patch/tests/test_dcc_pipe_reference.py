#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Small-pipe nonlinear reference: native DCC, PMIS/FGMRES, direct scalar solves."""
import sys,time,os,json
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from unified.dcc_assembly import Assembly,physical_pcd,physical_cells
from unified.dcc_geometry import setup,trace
from unified.coupled import CoupledSolver
nr,nz=2,16;D=.0889;R=D/2;nu=1.460735e-5;Ub=10000*nu/D;L=50*D
qxy=[[0.,0.]]
for j in range(1,nr+1):
    theta=np.linspace(0,np.pi/2,2*j+1);xy=R*j/nr*np.c_[np.cos(theta),np.sin(theta)];xy[0,1]=0.;xy[-1,0]=0.;qxy.extend(xy)
qxy=np.array(qxy);qt=np.sort(Delaunay(qxy).simplices,axis=1);xy=[];lookup={};tri=[]
for sx,sy in ((1,1),(-1,1),(-1,-1),(1,-1)):
    ids=[]
    for v in qxy*[sx,sy]:
        key=tuple(np.round(v/R,13))
        if key not in lookup:lookup[key]=len(xy);xy.append(v)
        ids.append(lookup[key])
    tri.extend(np.array(ids)[qt])
xy=np.array(xy);tri=np.array(tri,np.int32);ns=len(xy);z=np.linspace(0,L,nz+1);X=np.c_[np.tile(xy,(nz+1,1)),np.repeat(z,ns)];E=[]
for j in range(nz):
    a,b,c=(tri+j*ns).T;A,B,C=a+ns,b+ns,c+ns;E.extend([np.c_[a,b,c,C],np.c_[a,b,B,C],np.c_[a,A,B,C]])
E=np.concatenate(E).astype(np.int32);det=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1));neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1];n=len(X);f=np.sort(E[:,[[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1);f,count=np.unique(f,axis=0,return_counts=True);f=f[count==1];inlet=f[(f<ns).all(1)];out=f[(f>=nz*ns).all(1)];walls=f[~((f<ns).all(1)|(f>=nz*ns).all(1))];m=dict(X=X,E=E,wall_faces=walls,traction_faces=walls,inlet_faces=inlet,outlet_faces=out)
g=setup(m);off=np.r_[0,np.cumsum(np.where(g.mask!=0,27,4))].astype('i4');N4=np.full((4,4),.13819660112501051518);np.fill_diagonal(N4,.58541019662496845446);N27=[]
for j in range(3):
    for i in range(4):
        N=np.full(4,[.2146028712591517,.0406739585346113,.3223378901422757][j]);N[i]=[.3561913862225449,.877978124396166,.0329863295731731][j];N27.append(N)
for i in range(4):
    for j in range(4):
        if i==j:continue
        N=np.full(4,.0636610018750175);N[i]=.2696723314583159;N[j]=.6030056647916491;N27.append(N)
N27=np.array(N27+[[.25]*4]*3);dist=np.empty(int(off[-1]));wallxy=xy[np.isclose(np.linalg.norm(xy,axis=1),R)];wallxy=wallxy[np.argsort(np.arctan2(wallxy[:,1],wallxy[:,0]))];normal=wallxy+np.roll(wallxy,-1,axis=0);normal/=np.linalg.norm(normal,axis=1)[:,None];h=np.sum(normal*wallxy,axis=1)
for i,e in enumerate(E):dist[off[i]:off[i+1]]=np.min(h-(N27 if g.mask[i] else N4)@X[e,:2]@normal.T,axis=1)
ass=Assembly(m,nu,'cpu',ROOT/'build',dist,off);physical_pcd(ass.g);print('PIPE',n,len(E),ass.audit,flush=True)
inids=np.unique(inlet);wall=np.unique(walls);free=np.setdiff1d(np.arange(n),inids);uf=np.concatenate([free+i*n for i in range(3)]);fixed=np.union1d(inids,wall);ft=np.setdiff1d(np.arange(n),fixed);bc=np.zeros(3*n);bc[2*n+inids]=Ub;ki=1.5*(.05*Ub)**2;ti=(.09**.25*.07*D)/np.sqrt(ki);den=np.bincount(walls.ravel(),weights=np.repeat(g.area/3,3),minlength=n)
cfg=dict(nu=nu,unified_amg='nodals',unified_amg_smoother='l1jacobi',coupled_momentum_sweeps=4,coupled_amg_cycles=1,fgmres_rtol=1e-3,fgmres_restart=24,fgmres_maxiter=240,factorization='full',coupled_amg_rebuild=10,pcd_aux_solver='vcycle')
for mode in ('simple','hybrid'):
    cfg.update(schur='simple' if mode=='simple' else 'pcd',pcd_cleanup=mode=='hybrid');solver=CoupledSolver('cpu',ROOT/'build');u=np.zeros(3*n);u[2*n:]=Ub;U=u.reshape(3,n).T;U[free]-=np.einsum('nij,nj->ni',g.kernel[free],U[free]);u=U.T.copy().ravel();p=np.zeros(n);k=np.full(n,ki);t=np.full(n,ti);nut=ass.scalar(u,k,t,2);scales=None
    def residual(bl,f):
        A,B,D,G,C=bl;return np.linalg.norm((f-A@u-G@p)[uf]),np.linalg.norm(D@u-C@p)
    def scalar(which,free,b):
        M,f=ass.scalar(u,k,t,which);q=b.copy();q[free]=spsolve(M[free][:,free].tocsc(),(f-M@b)[free]);return q
    for step in range(1,151):
        blocks,rhs,w=ass.flow(u,nut,k);tb=t.copy();num=np.bincount(walls.ravel(),weights=np.repeat(g.area*np.log(np.maximum(w[:,7],1e-8))/3,3),minlength=n);tb[wall]=np.exp(-num[wall]/den[wall]);tb[inids]=ti;t[fixed]=tb[fixed]
        if scales is None:
            A,B,D,G,C=blocks;r0,r1=residual(blocks,rhs);v=np.full(3*n,Ub);scales=(max(r0,.001*np.linalg.norm((abs(A)@v)[uf])),max(r1,.001*np.linalg.norm(abs(D)@v)))
        uv,pv,h=solver.solve(blocks,rhs,bc,uf,u,p,cfg,scales,m,nut);y=bc.copy();y[uf]=uv;change=np.linalg.norm(np.r_[y-u,pv-p])/np.linalg.norm(np.r_[y,pv]);u+=.7*(y-u);p+=.7*(pv-p)
        kb=np.zeros(n);kb[inids]=ki;ky=np.maximum(scalar(0,free,kb),1e-12);kc=np.linalg.norm(ky-k)/np.linalg.norm(k);k+=.7*(ky-k)
        tb0=np.zeros(n);tb0[fixed]=tb[fixed];ty=np.clip(scalar(1,ft,tb0),np.maximum(1e-8,t/2),np.minimum(1e4,t*2));ty[fixed]=tb[fixed];tc=np.linalg.norm(ty-t)/np.linalg.norm(t);t+=.7*(ty-t);nut+=.7*(ass.scalar(u,k,t,2)-nut)
        if step%10==0 or max(change,kc,tc)<1e-4:
            b,f,w=ass.flow(u,nut,k);rm,rc=np.array(residual(b,f))/scales;print('PIPE_PROGRESS',mode,step,rm,rc,change,kc,tc,flush=True)
            if step>=20 and max(change,kc,tc)<1e-4 and max(rm,rc)<1e-3:break
    assert step<151 and max(change,kc,tc)<1e-4 and max(rm,rc)<1e-3
    U=u.reshape(3,n).T;tr=trace(g,U,True);assert tr['max_abs_vertex_un']<1e-10;print('PIPE_RESULT',mode,step,rm,rc,change,kc,tc,float(p[inids].mean()-p[np.unique(out)].mean()),tr,flush=True)
