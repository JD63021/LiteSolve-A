# SPDX-License-Identifier: GPL-3.0-or-later
"""General affine tetrahedral laminar assembly; same physical blocks as steady NodalS."""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy import sparse as sp
P=ct.c_void_p; I=ct.c_int; F=ct.c_double
class Phys(ct.Structure):
    _fields_=[(k,F) for k in ('nu','gd','supg','pspg','alpha','invdt')]

def ptr(a):return P(a.ctypes.data)

class Assembly:
    def __init__(self,X,E,backend,libdir):
        self.handle=None
        self.X=np.ascontiguousarray(X,dtype=np.float64);self.E=np.ascontiguousarray(E,dtype=np.int32).copy();self.n=len(X);n=self.n
        if self.X.shape!=(n,3) or not np.isfinite(self.X).all() or self.E.ndim!=2 or self.E.shape[1]!=4 or not len(self.E) or self.E.min()<0 or self.E.max()>=n:raise ValueError('invalid transient tetra mesh')
        J=(self.X[self.E[:,1:]]-self.X[self.E[:,:1]]).transpose(0,2,1);det=np.linalg.det(J)
        if np.any(det==0) or not np.isfinite(det).all():raise ValueError('degenerate tetrahedra')
        neg=det<0;self.E[neg,1:3]=self.E[neg,1:3][:,::-1]
        J=(self.X[self.E[:,1:]]-self.X[self.E[:,:1]]).transpose(0,2,1);self.vol=np.linalg.det(J)/6
        inv=np.linalg.inv(J);self.grad=np.concatenate([-inv.sum(1)[:,None,:],inv],axis=1)
        self.metric=.75*np.einsum('eia,eib->eab',self.grad,self.grad);self.m2=np.sum(self.metric**2,axis=(1,2));self.g2=.25*np.sum(self.grad**2,axis=(1,2))
        geo=np.ascontiguousarray(np.column_stack([self.vol,self.grad.reshape(-1,12),self.metric.reshape(-1,9),self.m2,self.g2]),dtype=np.float64)
        rows=np.repeat(self.E,4,axis=1).ravel();cols=np.tile(self.E,(1,4)).ravel()
        self.graph=sp.coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr();self.graph.sort_indices();nz=self.graph.nnz
        if max(n,len(self.E),nz)>=2**31:raise ValueError('32-bit CSR limit')
        keys=np.repeat(np.arange(n,dtype=np.int64),np.diff(self.graph.indptr))*n+self.graph.indices
        target=rows.astype(np.int64)*n+cols;slots=np.searchsorted(keys,target)
        if np.any(slots>=nz) or not np.array_equal(keys[slots],target):raise RuntimeError('transient assembly graph audit failed')
        slots=np.ascontiguousarray(slots,dtype=np.int32)
        # Unstabilized divergence B does not depend on time or velocity.
        B=[]
        for a in range(3):
            values=np.broadcast_to(-.25*self.vol[:,None,None]*self.grad[:,None,:,a],(len(E),4,4)).ravel()
            B.append(sp.coo_matrix((values,(rows,cols)),shape=(n,n)).tocsr())
        self.B=sp.hstack(B,format='csr');self.nz=nz
        self.lib=ct.CDLL(str(Path(libdir)/f'libunified_transient_{backend}.so'));self.lib.transient_is_cuda.restype=I
        if bool(self.lib.transient_is_cuda())!=(backend=='gpu'):raise RuntimeError('wrong transient native backend')
        self.lib.transient_create.argtypes=[I,I,I,P,P,P,P,I];self.lib.transient_create.restype=P
        self.lib.transient_assemble.argtypes=[P,P,P,Phys,P,P,P,I];self.lib.transient_assemble.restype=I
        self.lib.transient_destroy.argtypes=[P];self.lib.transient_destroy.restype=None
        msg=ct.create_string_buffer(2048);self.handle=self.lib.transient_create(n,len(E),nz,ptr(self.E),ptr(slots),ptr(geo),msg,len(msg))
        if not self.handle:raise RuntimeError(msg.value.decode())
    def close(self):
        if self.handle:self.lib.transient_destroy(self.handle);self.handle=None
    def __del__(self):self.close()
    def assemble(self,u,history,cfg,alpha,invdt):
        u=np.ascontiguousarray(u,dtype=np.float64);history=np.ascontiguousarray(history,dtype=np.float64)
        if u.shape!=(3*self.n,) or history.shape!=u.shape or not np.isfinite(u).all() or not np.isfinite(history).all():raise ValueError('invalid velocity/history')
        phys=Phys(float(cfg['nu']),float(cfg['graddiv']),float(cfg['supg']),float(cfg['pspg']),float(alpha),float(invdt))
        if not np.isfinite([getattr(phys,k) for k,_ in Phys._fields_]).all() or min(phys.gd,phys.supg,phys.pspg,phys.alpha,phys.invdt)<0 or phys.nu<=0:raise ValueError('invalid BDF/physical coefficients')
        data=np.empty((16,self.nz));rhs=np.empty(4*self.n);msg=ct.create_string_buffer(2048)
        status=self.lib.transient_assemble(self.handle,ptr(u),ptr(history),phys,ptr(data),ptr(rhs),msg,len(msg))
        if status:raise RuntimeError(msg.value.decode())
        if not np.isfinite(data).all() or not np.isfinite(rhs).all():raise RuntimeError('nonfinite transient assembly')
        def mat(k):return sp.csr_matrix((data[k],self.graph.indices,self.graph.indptr),shape=(self.n,self.n))
        A=sp.bmat([[mat(4*a+b) for b in range(3)] for a in range(3)],format='csr')
        G=sp.vstack([mat(4*a+3) for a in range(3)],format='csr');D=sp.hstack([mat(12+a) for a in range(3)],format='csr');C=mat(15)
        return (A,self.B,D,G,C),rhs[:3*self.n],rhs[3*self.n:]

def bdf_coefficients(scheme,step,dt,old,older):
    if not np.isfinite(dt) or dt<=0 or step<1 or scheme not in ('bdf1','bdf2'):raise ValueError('invalid constant-step BDF settings')
    if scheme=='bdf1' or step==1:return 1/dt,old/dt,1
    return 1.5/dt,(2*old-.5*older)/dt,2
