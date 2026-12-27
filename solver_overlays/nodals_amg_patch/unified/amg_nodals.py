# SPDX-License-Identifier: GPL-3.0-or-later
"""NodalS PMIS host setup + shared native CPU/CUDA V-cycle adapters."""
import ctypes as ct
from pathlib import Path
import time, os
import numpy as np
from scipy import sparse as sp
from scipy.linalg import cho_factor
P=ct.c_void_p; I=ct.c_int; F=ct.c_double
class Input(ct.Structure):
    _fields_=[('n',I),('m',I),('nnz',I),('r',P),('c',P),('v',P)]
class Output(ct.Structure):
    _fields_=Input._fields_

def csr(a):
    a=a.tocsr(copy=True);a.sum_duplicates();a.sort_indices();a.eliminate_zeros();return a

def pack(a):
    a=csr(a)
    if max(*a.shape,a.nnz)>=2**31:raise ValueError('PMIS requires 32-bit sparse indices')
    keep=(np.ascontiguousarray(a.indptr,dtype=np.int32),np.ascontiguousarray(a.indices,dtype=np.int32),np.ascontiguousarray(a.data,dtype=np.float64))
    return Input(*a.shape,a.nnz,*[P(v.ctypes.data) for v in keep]),keep

class NativePMIS:
    def __init__(self,libdir):
        self.lib=ct.CDLL(str(Path(libdir)/'libnodals_pmis_host.so'))
        self.lib.nodals_pmis_transfer.argtypes=[Input,F,I,I,I,I,P,I];self.lib.nodals_pmis_transfer.restype=P
        self.lib.nodals_pmis_ptap.argtypes=[Input,Input,I,P,I];self.lib.nodals_pmis_ptap.restype=P
        self.lib.nodals_pmis_view.argtypes=[P,ct.POINTER(Output)];self.lib.nodals_pmis_view.restype=I
        self.lib.nodals_pmis_free.argtypes=[P];self.lib.nodals_pmis_free.restype=None
    def get(self,h,msg):
        if not h:raise RuntimeError('NodalS PMIS: '+msg.value.decode())
        try:
            o=Output()
            if self.lib.nodals_pmis_view(h,ct.byref(o)):raise RuntimeError('PMIS output exceeds index range')
            arr=lambda a,t,n:np.ctypeslib.as_array(ct.cast(a,ct.POINTER(t)),shape=(n,)).copy()
            return sp.csr_matrix((arr(o.v,F,o.nnz),arr(o.c,I,o.nnz),arr(o.r,ct.c_int64,o.n+1)),shape=(o.n,o.m))
        finally:self.lib.nodals_pmis_free(h)
    def transfer(self,a,theta,pmax,interp,absolute,level):
        d,keep=pack(a);msg=ct.create_string_buffer(2048)
        return self.get(self.lib.nodals_pmis_transfer(d,theta,pmax,int(interp=='exti'),int(absolute),level,msg,len(msg)),msg)
    def ptap(self,a,p,level):
        d,keep=pack(a);t,hold=pack(p);msg=ct.create_string_buffer(2048)
        c=self.get(self.lib.nodals_pmis_ptap(d,t,level,msg,len(msg)),msg)
        return csr((c+c.T)*.5)

def smoother(cfg):
    s=cfg.get('unified_amg_smoother','jacobi')
    if s not in ('jacobi','l1jacobi','mcgs'):raise ValueError('unknown AMG smoother')
    w=float(cfg.get('unified_amg_omega',.85 if s=='l1jacobi' else 1. if s=='mcgs' else .72))
    sweeps=int(cfg.get('unified_amg_sweeps',2))
    if not 0<w<=1 or not 1<=sweeps<=8:raise ValueError('invalid AMG damping or sweeps')
    return s,w,sweeps

def configure(cfg):
    s,w,k=smoother(cfg)
    os.environ.update(NODALS_UNIFIED_AMG_SMOOTHER=s,NODALS_UNIFIED_AMG_SWEEPS=str(k),NODALS_UNIFIED_AMG_OMEGA=str(w))
    return s,w,k

def inverse_diagonal(a,s,w,safe=True):
    d=a.diagonal();l1=np.asarray(abs(a).sum(axis=1)).ravel()
    if not np.all(np.isfinite(d)) or np.any(d<=0) or np.any(l1<=0):raise RuntimeError('invalid AMG diagonal')
    if s=='mcgs':return w/d
    if s=='l1jacobi':return w/l1
    scale=min(1.,1.8/(w*max(np.max(l1/d),1e-30))) if safe else 1.
    return w*scale/d

class NodalPlan:
    def __init__(self,A,cfg,kind,libdir):
        self.terminal=int(cfg.get('unified_amg_terminal',64));self.theta=float(cfg.get('cf_theta',.25));self.pmax=int(cfg.get('cf_pmax',8));self.interp=cfg.get('unified_amg_interp','exti');self.kind=kind
        if not 4<=self.terminal<=512 or self.interp not in ('direct','exti'):raise ValueError('invalid native AMG setup options')
        self.pm=NativePMIS(libdir);self.P=[];self.A=[csr(A)];self.diagonal_terminal=False
        t=time.perf_counter()
        for l in range(32):
            a=self.A[-1]
            if a.shape[0]<=self.terminal:break
            if a.nnz==a.shape[0]:
                if a.shape[0]<=512:break
                raise RuntimeError('large diagonal-only level: AMG unnecessary; use a diagonal preconditioner')
            absolute=kind=='mass' or cfg.get('unified_amg_strength','negative')=='absolute'
            try:p=self.pm.transfer(a,self.theta,self.pmax,self.interp,absolute,l)
            except RuntimeError as e:
                if absolute or 'did not reduce' not in str(e):raise
                print('PMIS using absolute-strength fallback for',kind,l,flush=True)
                try:p=self.pm.transfer(a,self.theta,self.pmax,self.interp,True,l)
                except RuntimeError as e2:
                    if a.shape[0]<=128 and 'did not reduce' in str(e2):break
                    raise
            if p.shape[1]>=a.shape[0] or np.max(abs(np.asarray(p.sum(axis=1)).ravel()-1))>1e-10:raise RuntimeError('invalid PMIS transfer')
            self.P.append(p);self.A.append(self.pm.ptap(a,p,l+1))
        else:raise RuntimeError('PMIS exceeded level cap')
        if self.A[-1].shape[0]>max(128,self.terminal) and not (self.A[-1].nnz==self.A[-1].shape[0] and self.A[-1].shape[0]<=512):raise RuntimeError('PMIS terminal too large')
        print('NODALS_AMG',kind,'build',self.summary(), 'seconds',time.perf_counter()-t,flush=True)
    def update(self,A):
        self.A=[csr(A)]
        for l,p in enumerate(self.P):self.A.append(self.pm.ptap(self.A[-1],p,l+1))
    def summary(self):
        return dict(levels=[a.shape[0] for a in self.A],nnz=[a.nnz for a in self.A],operator_complexity=sum(a.nnz for a in self.A)/self.A[0].nnz,interpolation_nnz=sum(p.nnz for p in self.P))
    def pack(self,keep,safe=False,smoother='jacobi',omega=.72):
        from .coupled import AMGPlan
        return AMGPlan.pack(self,keep,safe,smoother,omega)

def make_plan(A,cfg,kind,libdir):
    if cfg.get('unified_amg','pyamg')=='nodals':return NodalPlan(A,cfg,kind,libdir)
    from .coupled import AMGPlan
    return AMGPlan(A,terminal=int(cfg.get('unified_amg_terminal',64)))

def legacy_adapter(cfg,libdir):
    """Keep original segregated SIMPLE pressure PCG and ABI, swap hierarchy."""
    s,w,k=configure(cfg)
    class Adapter:
        def __init__(self,S,lib,msg):
            self.calls=0;self.lib=lib;self.msg=msg;self._refresh(S,True)
        def _refresh(self,S,build):
            t=time.perf_counter();self.native_peak=0.
            if build:self.plan=make_plan(S,cfg,'segregated_schur',libdir)
            else:self.plan.update(S)
            self.A=self.plan.A;self.P=self.plan.P;self.R=[p.T.tocsr() for p in self.P];self.D=[inverse_diagonal(a,s,w) for a in self.A];self.coarse=cho_factor(self.A[-1].toarray())
            dt=time.perf_counter()-t;self.symbolic_seconds=dt if build else 0.;self.numeric_seconds=0. if build else dt
            if build or self.calls%10==0:print('UNIFIED_SEGREGATED_AMG',cfg.get('unified_amg'),s,'build' if build else 'refresh',[a.shape[0] for a in self.A],dt,flush=True)
        def update(self,S):
            self.calls+=1;self._refresh(S,self.calls%max(1,int(cfg.get('coupled_amg_rebuild',10)))==0)
    return Adapter
