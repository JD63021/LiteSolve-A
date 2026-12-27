# SPDX-License-Identifier: GPL-3.0-or-later
"""P1 pressure auxiliary operators; kinematic pressure formulation.
Hex H481 convention: Fp=alpha*M+nu_eff*K+adv+R, R=integral(-u_D.n) Ni Nj.
The physical operator has natural outlet traction. Auxiliary K/F restrict outlet
couplings; diagonal outlet lift preserves full rank for the physical pressure DOFs.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags

class PressureAux:
    def __init__(self,X,E,inlet_faces,outlet_faces,bc):
        self.X=np.asarray(X,dtype=float);self.E=np.asarray(E,dtype=np.int32);self.n=len(X)
        self.out=np.unique(outlet_faces);self.free=np.setdiff1d(np.arange(self.n),self.out)
        if not len(self.free) or not len(self.out):raise ValueError('PCD requires interior and outlet pressure nodes')
        xe=self.X[self.E];J=(xe[:,1:]-xe[:,:1]).transpose(0,2,1)
        self.vol=abs(np.linalg.det(J))/6
        if not np.all(np.isfinite(self.vol)) or np.any(self.vol<=0):raise ValueError('Degenerate PCD tetrahedron')
        inv=np.linalg.inv(J);self.grad=np.concatenate([-inv.sum(axis=1)[:,None,:],inv],axis=1)
        self.rows=np.repeat(self.E,4,axis=1).ravel();self.cols=np.tile(self.E,(1,4)).ravel()
        self.Mloc=self.vol[:,None,None]*(np.ones((4,4))+np.eye(4))/20
        self.Kloc=self.vol[:,None,None]*np.einsum('eia,eja->eij',self.grad,self.grad)
        self.M=self.assemble(self.Mloc);self.K=self.assemble(self.Kloc)
        self.R,self.robin_flux=self.robin(inlet_faces,bc)
        self.Ki=self.K[self.free][:,self.free].tocsr()
        self.kdiag=self.K.diagonal()[self.out]
        if np.any(self.kdiag<=0):raise ValueError('PCD outlet Laplacian diagonal invalid')
        # Symmetric block restriction with original boundary diagonal; no physical p=0 row replacement.
        self.mask=np.ones(self.n);self.mask[self.out]=0
    def assemble(self,local):
        m=coo_matrix((local.ravel(),(self.rows,self.cols)),shape=(self.n,self.n)).tocsr();m.sort_indices();return m
    def robin(self,faces,bc):
        f=np.asarray(faces,dtype=np.int32);U=np.asarray(bc).reshape(3,self.n).T
        # Recover outward orientation independently of input face vertex order.
        local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
        ff=np.sort(self.E[:,local].reshape(-1,3),axis=1);order=np.lexsort(ff.T[::-1]);s=ff[order]
        same=np.all(s[1:]==s[:-1],axis=1);one=~(np.r_[False,same]|np.r_[same,False]);owner={tuple(v):int(i)//4 for v,i in zip(s[one],order[one])}
        own=np.array([owner[tuple(sorted(v))] for v in f]);x=self.X[f];cross=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);a=np.linalg.norm(cross,axis=1)/2
        n=cross/(2*a[:,None]);n*=np.sign(np.einsum('ij,ij->i',n,x.mean(1)-self.X[self.E[own]].mean(1)))[:,None]
        # Exact integral of linear trace times Ni Nj: degree-three simplex moments.
        q=-np.einsum('fja,fa->fj',U[f],n)
        tensor=np.empty((3,3,3))
        import math
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    count=np.bincount([i,j,k],minlength=3)
                    tensor[i,j,k]=2*np.prod([math.factorial(int(v)) for v in count])/math.factorial(5)
        r=a[:,None,None]*np.einsum('fk,ijk->fij',q,tensor)
        R=coo_matrix((r.ravel(),(np.repeat(f,3,axis=1).ravel(),np.tile(f,(1,3)).ravel())),shape=(self.n,self.n)).tocsr()
        flux=float(np.sum(a*q.mean(1)))
        if not np.isclose(R.sum(),flux,rtol=1e-11,atol=1e-13):raise RuntimeError('PCD Robin integral audit failed')
        return R,flux
    def convection_diffusion(self,U,nu,nut=None,alpha=0.):
        U=np.asarray(U,dtype=float).reshape(3,self.n).T
        if nut is None:nut=np.zeros(self.n)
        nut=np.asarray(nut,dtype=float).reshape(self.n)
        eff=float(nu)+nut[self.E].mean(1)
        if not np.all(np.isfinite(eff)) or np.any(eff<=0) or not np.isfinite(alpha) or alpha<0:raise ValueError('Invalid PCD diffusivity/time coefficient')
        # Integral Ni * (U . grad Nj); P1 U exactly integrated with consistent mass.
        wind=np.einsum('eik,eka->eia',self.Mloc,U[self.E]);adv=np.einsum('eia,eja->eij',wind,self.grad)
        F=self.assemble(eff[:,None,None]*self.Kloc+adv+float(alpha)*self.Mloc)+self.R
        Q=diags(self.mask);d=np.zeros(self.n);d[self.out]=F.diagonal()[self.out]
        if np.any(abs(d[self.out])<=1e-30):raise ValueError('PCD zero auxiliary F outlet diagonal')
        return (Q@F@Q+diags(d)).tocsr()
    def audit(self):
        return {'robin_integral':float(self.R.sum()),'inlet_flux':self.robin_flux,'outlet_nodes':len(self.out),'interior_nodes':len(self.free),'K_constant_max':float(np.max(abs(self.K@np.ones(self.n))))}
