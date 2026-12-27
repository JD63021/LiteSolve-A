#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the inherited SIMPLE predictor/PCG/correction with new AMG data."""
import ctypes as ct
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from unified.coupled import Desc,Level,P,I,F,keep_ptr,desc,node_blocks,color_nodes
from unified.amg_nodals import NodalPlan,configure,inverse_diagonal
from test_coupled import fixture
class Params(ct.Structure):
    _fields_=[(k,I) for k in ('mode','sweeps','cap','steps')]+[(k,F) for k in ('damp','alpha','ptol','mscale','cscale','tol')]
class Result(ct.Structure):
    _fields_=[(k,F) for k in ('rm','rc','mrel','pr')]+[(k,I) for k in ('pcg','miss')]
backend=os.environ.get('TEST_BACKEND','cpu');libdir=Path(os.environ.get('UNIFIED_LIBDIR',ROOT/'build'))
lib=ct.CDLL(str(libdir/('libsimple.so' if backend=='gpu' else 'libsimple_cpu.so')))
lib.simple_solve.argtypes=[ct.POINTER(Desc),ct.POINTER(Level),I,P,I,P,P,P,P,P,P,P,Params,ct.POINTER(Result),ct.POINTER(I),P,I];lib.simple_solve.restype=I
assert bool(lib.simple_is_cuda())==(backend=='gpu')

def fdesc(a,keep):
    a=a.tocsr();a.sort_indices();return Desc(*a.shape,a.nnz,keep_ptr(a.indptr,keep,np.int32),keep_ptr(a.indices,keep,np.int32),keep_ptr(a.data,keep,np.float32))

def main():
    (Af,Bf,Df,Gf,C),rhs,bc,uf,u,p,mesh,ref=fixture()
    A=Af[uf][:,uf].tocsr();B=Bf[:,uf].tocsr();D=Df[:,uf].tocsr();G=Gf[uf].tocsr();f=(rhs-Af@bc)[uf];g=-Df@bc
    iv,qi,Q=node_blocks(A);S=(C+B@Q@B.T).tocsr();S=((S+S.T)*.5).tocsr();off,ids=color_nodes(A)
    # Compare a single inherited SIMPLE predictor/corrector against an exact
    # Schur solve. The synthetic mixed fixture is not a steady SIMPLE
    # nonlinear convergence benchmark.
    ur=u[uf].copy();pr=p.copy();nf=len(ur)//3;predictor=f-G@pr
    for _ in range(4):
        for c in range(len(off)-1):
            j=ids[off[c]:off[c+1]];idx=j[:,None]+nf*np.arange(3)
            rr=(predictor-A@ur)[idx];ur[idx]+=.8*np.einsum('ijk,ik->ij',iv[j],rr)
    dp=spsolve(S,D@ur-C@pr-g);ur-=.5*(Q@(B.T@dp));pr+=.5*dp
    reference=np.r_[ur,pr]
    plan=NodalPlan(S,dict(unified_amg_terminal=4),'segregated_schur',libdir)
    for s in ('l1jacobi','mcgs'):
        _,w,_=configure(dict(unified_amg_smoother=s));keep=[];mats=(Desc*7)(*[desc(m,keep) for m in (A,B,D,G,C,B.T,S)])
        levels=[];empty=sp.csr_matrix((0,0))
        for i,a in enumerate(plan.A):
            last=i==len(plan.A)-1;p1=empty if last else plan.P[i];r1=empty if last else p1.T.tocsr();di=inverse_diagonal(a,s,w);inv=keep_ptr(np.linalg.inv(a.toarray()),keep,np.float32) if last else None
            levels.append(Level(fdesc(a,keep),fdesc(p1,keep),fdesc(r1,keep),keep_ptr(di,keep,np.float32),inv))
        ld=(Level*len(levels))(*levels);uv=np.ascontiguousarray(u[uf]).copy();pv=np.ascontiguousarray(p).copy();par=Params(0,4,300,1,.8,.5,1e-7,1.,1.,1e-8);res=(Result*par.steps)();done=I();msg=ct.create_string_buffer(2048)
        ptr=lambda a,d=np.float64:keep_ptr(a,keep,d)
        code=lib.simple_solve(mats,ld,len(ld),ptr(off,np.int32),len(off)-1,ptr(ids,np.int32),ptr(A.diagonal()),ptr(np.r_[iv.ravel(),qi.ravel()]),ptr(f),ptr(g),P(uv.ctypes.data),P(pv.ctypes.data),par,res,ct.byref(done),msg,len(msg))
        if code:raise RuntimeError(msg.value.decode())
        r=res[done.value-1];err=np.linalg.norm(np.r_[uv,pv]-reference)/np.linalg.norm(reference)
        assert r.pr<=1.05e-7 and err<2e-6,(s,r.pr,err,done.value)
        print('PASS inherited SIMPLE single correction',backend,s,'PCG',r.pcg,'error against exact Schur correction',err,'pressure_rel',r.pr,flush=True)
if __name__=='__main__':main()
