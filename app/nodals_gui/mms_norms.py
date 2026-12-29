# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact volume integrals of the P1 errors on linear tetrahedra."""
from math import factorial, log, prod, sqrt
import numpy as np

I,J=np.triu_indices(4,1)


def gram():
    """Normalized moments of the four barycentric coordinates and six edge products."""
    eye=np.eye(4,dtype=int)
    powers=np.vstack((eye,eye[I]+eye[J]))
    def moment(a):
        return 6*prod(factorial(int(n)) for n in a)/factorial(3+int(a.sum()))
    return np.array([[moment(a+b) for b in powers] for a in powers])


M=gram()
L=np.linalg.cholesky(M)


def norms(X,E,u,p,c):
    """Integrate on the meshed volume. Input p is kinematic pressure in m²/s²."""
    X,u,p=map(lambda v:np.asarray(v,dtype=np.float64),(X,u,p))
    p=p.reshape(-1)
    if X.shape!=(len(p),3) or u.shape!=X.shape or not len(E) or E.ndim!=2 or E.shape[1]!=4:
        raise ValueError('Incompatible MMS field dimensions.')
    if not all(np.isfinite(a).all() for a in (X,u,p)) or E.min()<0 or E.max()>=len(X):
        raise ValueError('Invalid field values or tetrahedron indices.')
    D,U,rho=c['diameter'],c['speed'],c['density']
    grad=32*rho*c['nu']*U/D**2
    p_exact=grad*(c['length']-X[:,2])
    dp=p*rho-p_exact
    coeff=8*U/D**2
    exact_z=2*U-coeff*np.sum(X[:,:2]**2,axis=1)
    volume=np.empty(len(E))
    chunk=24576
    nodal_weights=np.zeros(len(X))
    for start in range(0,len(E),chunk):
        e=E[start:start+chunk]
        x=X[e]
        v=np.linalg.det(x[:,1:]-x[:,:1])/6
        if not (v>0).all():raise ValueError('Nonpositive tetrahedron volume.')
        volume[start:start+len(e)]=v
        nodal_weights+=np.bincount(e.ravel(),weights=np.repeat(v/4,4),minlength=len(X))
    V=float(volume.sum())
    shift=float(nodal_weights@dp/V)
    dp-=shift
    p_exact-=float(nodal_weights@p_exact/V)
    du2=ref_u2=dp2=ref_p2=0.
    max_edge2=0.
    for start in range(0,len(E),chunk):
        e=E[start:start+chunk]
        v=volume[start:start+len(e)]
        def square(a):
            # M = L Lᵀ. This form avoids cancellation of large cross terms.
            b=a@L[:a.shape[1],:a.shape[1]]
            return float(v@np.einsum('ij,ij->i',b,b))
        x=X[e]
        d=x[:,I]-x[:,J]
        r2=d[:,:,0]**2+d[:,:,1]**2
        max_edge2=max(max_edge2,float(np.max(r2+d[:,:,2]**2)))
        # Exact curved profile = its P1 interpolant plus six edge products.
        edge=coeff*r2
        z=exact_z[e]
        du2+=square(u[e,0])+square(u[e,1])+square(np.c_[u[e,2]-z,-edge])
        ref_u2+=square(np.c_[z,edge])
        dp2+=square(dp[e])
        ref_p2+=square(p_exact[e])
    if min(ref_u2,ref_p2)<=0:raise ValueError('Degenerate reference norms.')
    return dict(volume_m3=V,h_max_m=sqrt(max_edge2),p_shift_Pa=shift,
                velocity_L2=sqrt(du2),pressure_L2=sqrt(dp2),
                velocity_rel=sqrt(du2/ref_u2),pressure_rel=sqrt(dp2/ref_p2),
                velocity_ref_L2=sqrt(ref_u2),pressure_ref_L2=sqrt(ref_p2))


def add_rates(row,previous=None):
    """Two-level orders for the unnormalized volume norms."""
    for name in ('velocity','pressure'):
        k=name+'_L2'
        order=None
        if previous and row[k]>0 and previous[k]>0:
            ratio=previous['h_m']/row['h_m']
            if ratio<=1:raise ValueError('Refinement spacing did not decrease.')
            order=log(previous[k]/row[k])/log(ratio)
        row[name+'_order']=order
    return row
