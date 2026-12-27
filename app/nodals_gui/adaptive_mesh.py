# SPDX-License-Identifier: GPL-3.0-only
"""Conforming polygonal pipe: fixed structured annulus and graded 2-D Delaunay core.
Axial planes stay fixed during the bulk study. Units SI.
"""
import hashlib
import numpy as np
from scipy.spatial import Delaunay


def predicted_tets(ntheta, nz, nr):
    """Exact expected count for this ring distribution and axial extrusion."""
    nc=1+sum(max(4,4*int(np.ceil(ntheta*(j/nr)**1.25/4))) for j in range(1,nr))
    return 3*nz*(3*ntheta+2*nc-2)


def core_quality(X,E,layer_tets):
    """Mean-ratio quality: 1 regular, 0 degenerate. Core only, no wall tets."""
    parts=[]
    for start in range(layer_tets,len(E),32768):
        x=X[E[start:start+32768]]
        edge2=sum(np.sum((x[:,i]-x[:,j])**2,axis=1) for i in range(4) for j in range(i+1,4))
        det=np.abs(np.linalg.det(x[:,1:]-x[:,:1]))
        parts.append(12*(det/2)**(2/3)/edge2)
    q=np.concatenate(parts)
    return dict(core_q_min=float(q.min()),core_q_p01=float(np.percentile(q,1)),core_q_median=float(np.median(q)))


def mesh_pipe(diameter, length, ntheta, nz, nr, height, max_tets=300000):
    if not (diameter>0 and length>0 and 8<=ntheta<=256 and ntheta%4==0 and 4<=nz<=512 and 1<=nr<=64 and 0<height<diameter/2):
        raise ValueError('Invalid pipe dimensions/resolution/layer')
    R=diameter/2; r=R-height
    theta=np.arange(ntheta)*2*np.pi/ntheta
    unit=np.c_[np.cos(theta),np.sin(theta)]
    # Annulus and its interface come first: their IDs do not depend on nr.
    fixed=np.vstack([R*unit,r*unit]); core=[np.zeros((1,2))]
    # Radius grows more slowly near the centre; interface spacing remains fixed.
    for j in range(1,nr):
        f=(j/nr)**1.25; n=max(4,4*int(np.ceil(ntheta*f/4)))
        t=np.arange(n)*2*np.pi/n
        core.append(r*f*np.c_[np.cos(t),np.sin(t)])
    core=np.vstack(core); nc=len(core)
    # planar Euler triangle count for a convex ntheta-gon with nc interior nodes
    predicted=predicted_tets(ntheta,nz,nr)
    if predicted!=3*nz*(3*ntheta+2*nc-2):raise ValueError("Inconsistent mesh prediction")
    if predicted>max_tets:raise ValueError(f'Cell cap: {predicted:,} > {max_tets:,}')
    xy=np.vstack([fixed,core]); ns=len(xy)
    tc=Delaunay(xy[ntheta:]).simplices+ntheta
    # Two triangles per annular quad, no core points in the layer.
    j=np.arange(ntheta); k=(j+1)%ntheta
    tw=np.vstack([np.c_[j,k,ntheta+k],np.c_[j,ntheta+j,ntheta+k]])
    # Fixed nodes across all z planes first, so exact layer connectivity is retained.
    z=np.linspace(0,length,nz+1); nf=2*ntheta
    X=np.vstack([np.c_[np.tile(fixed,(nz+1,1)),np.repeat(z,nf)],np.c_[np.tile(core,(nz+1,1)),np.repeat(z,nc)]])
    ids=np.hstack([np.arange((nz+1)*nf).reshape(-1,nf), (nz+1)*nf+np.arange((nz+1)*nc).reshape(-1,nc)])
    def extrude(T):
        T=np.sort(T,axis=1); out=[]
        for iz in range(nz):
            a,b,c=ids[iz,T].T; A,B,C=ids[iz+1,T].T
            out.extend([np.c_[a,b,c,C],np.c_[a,b,B,C],np.c_[a,A,B,C]])
        out=np.concatenate(out).astype('i4'); x=X[out]; det=np.linalg.det(x[:,1:]-x[:,:1]);
        if np.any(abs(det)<1e-24):raise ValueError('Degenerate child tet')
        out[det<0,1:3]=out[det<0,1:3][:,::-1]
        return out
    EW=extrude(tw); EC=extrude(tc); E=np.vstack([EW,EC]);
    if len(E)!=predicted:raise ValueError('Unexpected core triangulation')
    loc=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    fs,counts=np.unique(np.sort(E[:,loc].reshape(-1,3),axis=1),axis=0,return_counts=True)
    if counts.max()!=2:raise ValueError('Nonmanifold pipe mesh')
    F=fs[counts==1]; zz=X[F,2]; inlet=np.all(zz==0,axis=1); outlet=np.all(zz==length,axis=1); wall=~(inlet|outlet)
    if not np.allclose(np.linalg.norm(X[F[wall],:2],axis=2),R,rtol=1e-12,atol=1e-12):raise ValueError('Crack or unexpected wall face')
    if wall.sum()!=2*ntheta*nz:raise ValueError('Incorrect wall triangulation')
    vol=np.linalg.det(X[E[:,1:]]-X[E[:,:1]]).sum()/6
    expected=ntheta*R**2*np.sin(2*np.pi/ntheta)/2*length
    if not np.isclose(vol,expected,rtol=1e-10):raise ValueError('Volume mismatch')
    h=hashlib.sha256();h.update(X[:(nz+1)*nf].tobytes());h.update(EW.tobytes())
    meta=dict(nodes=len(X),tets=len(E),layer_tets=len(EW),core_tets=len(EC),layer_hash=h.hexdigest(),height_m=height,nr=nr,ntheta=ntheta,nz=nz,volume_m3=float(vol))
    meta.update(core_quality(X,E,len(EW)))
    return dict(X=X,E=E,patch__inlet=F[inlet],patch__outlet=F[outlet],patch__walls=F[wall]),meta
