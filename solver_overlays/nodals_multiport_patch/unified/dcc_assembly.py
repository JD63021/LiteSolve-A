# SPDX-License-Identifier: GPL-3.0-or-later
"""Native affine DCC assembly adapter. Algebraic coefficients are component-major.
The original NodalS_MultiPort kernels use a fixed scalar adjacency and FP64
19-entry blocks, preserving the separate B, D and G blocks for SIMPLE/FGMRES.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from . import dcc_geometry as geo
P=ct.c_void_p; I=ct.c_int; F=ct.c_double
class Mesh(ct.Structure):
    _fields_=[(k,I) for k in ('n','ne','nf','dcc')]+[(k,P) for k in 'X E slot mask L links wids rp ci pos M rhs states stat'.split()]+[('nu',F),('penalty',F),('gauge_nodes',P),('gauge',P),('ngauge',I),('distance',P),('offset',P),('gamma',F)]

def physical_cells(g,u):
    u=np.asarray(u).reshape(-1,3)
    v=u[g.E].copy(); v[g.cells]=geo.local_velocity(g,u);return v

def physical_pcd(plan):
    """Install only in the dedicated DCC worker. No change to pressure BCs."""
    from .pcd import PressureAux
    def convection_diffusion(self,U,nu,nut=None,alpha=0.):
        if not np.array_equal(self.E,plan.E) or not np.array_equal(self.X,plan.X):raise ValueError('DCC PCD geometry mismatch')
        U=np.asarray(U,dtype=float).reshape(3,self.n).T
        nut=np.zeros(self.n) if nut is None else np.asarray(nut,dtype=float).reshape(self.n)
        eff=float(nu)+nut[self.E].mean(1)
        if np.any(~np.isfinite(eff)) or np.any(eff<=0) or not np.isfinite(alpha) or alpha<0:raise ValueError('Invalid DCC PCD diffusion')
        wind=np.einsum('eik,eka->eia',self.Mloc,physical_cells(plan,U));adv=np.einsum('eia,eja->eij',wind,self.grad)
        F=self.assemble(eff[:,None,None]*self.Kloc+adv+float(alpha)*self.Mloc)+self.R
        Q=sp.diags(self.mask);d=np.zeros(self.n);d[self.out]=F.diagonal()[self.out]
        if np.any(abs(d[self.out])<=1e-30):raise ValueError('PCD zero outlet diagonal')
        return (Q@F@Q+sp.diags(d)).tocsr()
    PressureAux.convection_diffusion=convection_diffusion

class Assembly:
    def __init__(self,mesh,nu,backend,libdir,dist,off,penalty=4.):
        self.g=g=geo.setup(mesh);self.audit=geo.audit(g);self.n=n=g.n
        self.backend=backend;self.nu=float(nu);self.penalty=float(penalty)
        if not np.isfinite(self.nu) or self.nu<=0 or not np.isfinite(self.penalty) or self.penalty<=0:raise ValueError('Invalid DCC viscosity/penalty')
        if not np.all(g.phys):raise ValueError('Initial DCC integration is restricted to physical walls')
        E=g.E; det=np.linalg.det((g.X[E[:,1:]]-g.X[E[:,:1]]).transpose(0,2,1))
        if np.any(det<=0) or not np.isfinite(det).all():raise ValueError('DCC requires positive tetrahedra')
        self.dist=np.ascontiguousarray(dist,dtype='f8').ravel();self.off=np.ascontiguousarray(off,dtype='i4')
        if self.off.shape!=(len(E)+1,) or self.off[0]!=0 or self.off[-1]!=self.dist.size or np.any(np.diff(self.off)!=np.where(g.mask!=0,27,4)) or not np.isfinite(self.dist).all():raise ValueError('Incorrect DCC wall distance quadrature layout')
        r=np.repeat(E,4,axis=1).ravel();c=np.tile(E,(1,4)).ravel()
        self.pattern=sp.coo_matrix((np.ones(r.size),(r,c)),shape=(n,n)).tocsr();self.pattern.sort_indices();self.rp=self.pattern.indptr.astype('i4');self.ci=self.pattern.indices.astype('i4');self.nz=len(self.ci)
        keys=np.repeat(np.arange(n,dtype=np.int64),np.diff(self.rp))*n+self.ci
        idx=r.astype(np.int64)*n+c;self.pos=np.searchsorted(keys,idx).astype('i4')
        if np.any(self.pos>=self.nz) or not np.array_equal(keys[self.pos],idx):raise ValueError('DCC graph scatter mismatch')
        self.M=np.empty((self.nz,19));self.rhs=np.empty((n,3));self.states=np.empty((len(g.W),8));self.gids=np.flatnonzero(np.trace(g.kernel,axis1=1,axis2=2)>.5).astype('i4');self.gauge=np.ascontiguousarray(g.kernel[self.gids])
        self.g.L=np.ascontiguousarray(g.L,dtype='f8');g.slot=np.ascontiguousarray(g.slot,dtype='i4');g.links=np.ascontiguousarray(g.links,dtype='i4');g.wids=np.ascontiguousarray(g.wids,dtype='i4');g.mask=np.ascontiguousarray(g.mask,dtype='i4')
        ptr=lambda a:P(a.ctypes.data)
        self.m=Mesh(n,len(E),len(g.links),1,*[ptr(x) for x in (g.X,E,g.slot,g.mask,g.L,g.links,g.wids,self.rp,self.ci,self.pos,self.M,self.rhs,self.states)],None,self.nu,self.penalty,ptr(self.gids),ptr(self.gauge),len(self.gids),ptr(self.dist),ptr(self.off),0.)
        self.lib=ct.CDLL(str(Path(libdir)/f'libdcc_{backend}.so'))
        if self.lib.dcc_abi()!=1 or bool(self.lib.dcc_is_cuda())!=(backend=='gpu'):raise RuntimeError('DCC library/backend mismatch')
        self.lib.dcc_flow.argtypes=[ct.POINTER(Mesh),P,P,P,I,I,P,I];self.lib.dcc_flow.restype=I
        self.lib.dcc_scalar.argtypes=[ct.POINTER(Mesh),P,P,P,I,P,P,I,P,I];self.lib.dcc_scalar.restype=I
        self.msg=ct.create_string_buffer(2048)
    def _fields(self,u,*scalars):
        U=np.ascontiguousarray(np.asarray(u,dtype='f8').reshape(3,self.n).T);vs=[np.ascontiguousarray(v,dtype='f8') for v in scalars]
        if not all(v.shape==(self.n,) for v in vs) or not all(np.isfinite(v).all() for v in (U,*vs)):raise ValueError('Invalid DCC fields')
        return U,vs
    def csr(self,v):return sp.csr_matrix((np.ascontiguousarray(v),self.ci,self.rp),shape=(self.n,self.n))
    def flow(self,u,nut,k):
        U,(nut,k)=self._fields(u,nut,k);ptr=lambda a:P(a.ctypes.data)
        status=self.lib.dcc_flow(ct.byref(self.m),ptr(U),ptr(nut),ptr(k),len(self.g.cells),len(self.g.W),self.msg,len(self.msg))
        if status:raise RuntimeError(self.msg.value.decode())
        if not all(np.isfinite(v).all() for v in (self.M,self.rhs,self.states)):raise RuntimeError('Nonfinite DCC momentum assembly')
        M=self.M
        A=sp.bmat([[self.csr(M[:,3*i+j]) for j in range(3)] for i in range(3)],format='csr')
        G=sp.vstack([self.csr(M[:,9+i]) for i in range(3)],format='csr')
        D=sp.hstack([self.csr(M[:,12+i]) for i in range(3)],format='csr')
        B=sp.hstack([self.csr(M[:,15+i]) for i in range(3)],format='csr')
        C=self.csr(M[:,18])
        for a in (A,B,D,G,C):a.sort_indices()
        # B is geometric (no wind/viscosity dependence). Native SIMPLE's P1
        # cache checks *object identity*, not merely the CSR sparsity pattern.
        # Never freeze a changing operator: check the actual freshly assembled
        # coefficients against the retained geometric matrix on every call.
        if not hasattr(self,'_static_B'):
            self._static_B=B
            self.static_B_hits=0
            self.static_B_max_rel=0.
        else:
            old=self._static_B
            if B.shape!=old.shape or not np.array_equal(B.indptr,old.indptr) or not np.array_equal(B.indices,old.indices):
                raise RuntimeError('DCC geometric divergence graph changed')
            err=float(np.linalg.norm(B.data-old.data)/max(np.linalg.norm(old.data),1e-300))
            if not np.isfinite(err) or err>1e-12:raise RuntimeError(f'DCC geometric divergence changed: {err:.3e}')
            self.static_B_hits+=1;self.static_B_max_rel=max(self.static_B_max_rel,err)
        return (A,self._static_B,D,G,C),self.rhs.T.copy().ravel(),self.states.copy()
    def scalar(self,u,k,tau,mode):
        U,(k,tau)=self._fields(u,k,tau);ptr=lambda a:P(a.ctypes.data)
        val=np.empty(self.n if mode==2 else self.nz);rhs=np.empty(self.n)
        status=self.lib.dcc_scalar(ct.byref(self.m),ptr(U),ptr(k),ptr(tau),mode,ptr(val),ptr(rhs),len(self.g.cells),self.msg,len(self.msg))
        if status:raise RuntimeError(self.msg.value.decode())
        if not np.isfinite(val).all() or not np.isfinite(rhs).all():raise RuntimeError('Nonfinite DCC scalar assembly')
        if mode==2:
            if np.any(val<=0) or np.any(rhs<0):raise RuntimeError('Invalid DCC viscosity projection')
            return rhs/val
        return self.csr(val),rhs
