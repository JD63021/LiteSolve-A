#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent multiport native DCC operator, static-cache, pressure and Robin audit."""
from pathlib import Path
import sys,os
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from unified.multiport import manifold,topology,outward,open_trace_plan,open_trace_audit
from unified.dcc_geometry import setup,trace
from unified.dcc_assembly import Assembly,physical_pcd,physical_cells
from unified.ports_normal import normal_values
from unified.pcd import PressureAux

def relative(a,b):return np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300)

def fixture(curved=False,grouped=False):
    X,E,patches=manifold(1,curved,grouped);F,own=topology(E);index={tuple(f):o for f,o in zip(F,own)}
    def cat(prefix):return np.vstack([f for k,f in patches.items() if k.startswith(prefix)])
    m=dict(X=X,E=E,wall_faces=cat('wall_'),inlet_faces=cat('inlet_'),outlet_faces=cat('outlet_'))
    m['traction_faces']=m['wall_faces'];m['turbulence_wall_faces']=m['wall_faces'];n=len(X);U=np.zeros_like(X);load=np.zeros_like(X);unit=load.copy();total=0.
    for name,f in patches.items():
        owner=np.array([index[tuple(sorted(v))] for v in f]);a,normal=outward(X,E,f,owner)
        if name.startswith('inlet_'):
            ids=np.unique(f);speed=.8 if name=='inlet_right' else 1.
            U[ids]=normal_values(X,f,a,normal,ids,dict(speed_m_s=speed,normalize_flux=True))
            flux=-np.sum(a*np.einsum('fi,fi->f',U[f].mean(1),normal));assert np.isclose(flux,speed*a.sum(),rtol=1e-12);total+=flux
        if name.startswith('outlet_'):
            p={'outlet_1':0.,'outlet_2':.01,'outlet_3':-.01}[name]
            w=np.repeat(-a[:,None]*normal/3,3,axis=0);np.add.at(load,f.ravel(),p*w);np.add.at(unit,f.ravel(),w)
    return m,patches,U,load.T.ravel(),unit.T.ravel(),total

def test(backend,curved,grouped):
    m,patches,U,load,unit,total=fixture(curved,grouped);g=setup(m);n=g.n;plan=open_trace_plan(g,m)
    off=np.r_[0,np.cumsum(np.where(g.mask!=0,27,4))].astype('i4');d=np.full(int(off[-1]),.003)
    ass=Assembly(m,1.5e-5,backend,ROOT/'build',d,off);rng=np.random.default_rng(314);v=U+.1*rng.standard_normal(U.shape);ids=np.unique(m['inlet_faces']);v[ids]=U[ids];u=v.T.copy().ravel();bc=U.T.copy().ravel();k=np.full(n,.003);nut=np.full(n,1e-5)
    blocks,f,w=ass.flow(u,nut,k);A,B,D,G,C=blocks
    blocks2,_,_=ass.flow(u*.81,nut*2,k*1.1)
    assert blocks2[1] is B and ass.static_B_hits==1 and ass.static_B_max_rel<=1e-12
    assert relative(blocks2[0].data,A.data)>1e-8
    free=np.setdiff1d(np.arange(n),ids);uf=np.concatenate([free+j*n for j in range(3)])
    assert relative((G@np.ones(n))[uf],unit[uf])<1e-10
    assert np.linalg.norm(C@np.ones(n))/max(np.linalg.norm(abs(C)@np.ones(n)),1e-300)<1e-12
    H=sp.bmat([[A[uf][:,uf],G[uf]],[D[:,uf],-C]],format='csc');b=np.r_[(f+load-A@bc)[uf],-D@bc]
    y=spsolve(H,b);shift=.75;y2=spsolve(H,b+np.r_[shift*unit[uf],np.zeros(n)])
    assert relative(H@y,b)<1e-9 and relative(y2,np.r_[y[:len(uf)],y[len(uf):]+shift])<1e-8
    aux=PressureAux(g.X,g.E,m['inlet_faces'],m['outlet_faces'],bc);assert np.isclose(aux.R.sum(),total,rtol=1e-12)
    physical_pcd(g);Fp=aux.convection_diffusion(u,1.5e-5,nut);assert np.isfinite(Fp.data).all()
    corrected=bc.copy();corrected[uf]=y[:len(uf)];uu=corrected.reshape(3,n).T;wdiag=trace(g,uu,True);odiag=open_trace_audit(g,plan,uu)
    assert wdiag['max_abs_vertex_un']<1e-10
    for mode in (0,1,2):
        s=ass.scalar(corrected,k,np.full(n,.01),mode)
        assert (np.isfinite(s).all() if mode==2 else np.isfinite(s[0].data).all() and np.isfinite(s[1]).all())
    print('MULTIPORT_NATIVE_PASS',backend,'curved',curved,'grouped',grouped,'nodes',n,'tets',len(g.E),'patches',list(patches),'multiple_wall_face_tets',ass.audit['multi_face'],'B_reuse',ass.static_B_hits,'B_rel',ass.static_B_max_rel,'pressure_shift_rel',relative(y2,np.r_[y[:len(uf)],y[len(uf):]+shift]),'Robin',float(aux.R.sum()),'wall',wdiag,'open',odiag,flush=True)

if __name__=='__main__':
    for curved,grouped in ((False,False),(True,False),(True,True)):test(os.environ.get('TEST_BACKEND','cpu'),curved,grouped)
