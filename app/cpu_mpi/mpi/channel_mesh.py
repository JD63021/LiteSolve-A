# SPDX-License-Identifier: Apache-2.0
"""Channel fixture extracted from NodalS tests/audit_cpu_omp_m1.py."""
import numpy as np

def mesh(nx,ny,nz,ratio):
    # Unit-length channel, two side-wall directions, smoothly graded in z.
    # 6 conforming Freudenthal tetrahedra per brick.
    z=np.r_[0.,np.cumsum(ratio**np.minimum(np.arange(nz),np.arange(nz)[::-1]))]; z/=z[-1]
    X=np.stack(np.meshgrid(np.linspace(0,4,nx+1),np.linspace(0,1,ny+1),z,indexing='ij'),axis=-1).reshape(-1,3)
    ids=np.arange(len(X),dtype=np.int32).reshape(nx+1,ny+1,nz+1)
    a=ids[:-1,:-1,:-1].ravel(); b=ids[1:,:-1,:-1].ravel(); c=ids[:-1,1:,:-1].ravel(); d=ids[:-1,:-1,1:].ravel()
    e=ids[1:,1:,:-1].ravel(); f=ids[1:,:-1,1:].ravel(); g=ids[:-1,1:,1:].ravel(); h=ids[1:,1:,1:].ravel()
    E=np.stack([np.stack(t,axis=1) for t in [(a,b,e,h),(a,b,f,h),(a,c,e,h),(a,c,g,h),(a,d,f,h),(a,d,g,h)]],axis=1).reshape(-1,4)
    q=X[E]; det=np.einsum('ij,ij->i',q[:,1]-q[:,0],np.cross(q[:,2]-q[:,0],q[:,3]-q[:,0])); neg=det<0
    E[neg,1],E[neg,2]=E[neg,2].copy(),E[neg,1].copy()
    if np.any(det==0): raise RuntimeError('degenerate mesh')
    mask=np.zeros(len(E),np.int32)
    for f in range(4):
        face=X[E[:,[j for j in range(4) if j!=f]]]
        wall=np.any(np.stack([np.all(face[:,:,axis]==v,axis=1) for axis in (1,2) for v in (0.,1.)]),axis=0)
        mask|=wall.astype(np.int32)<<f
    return np.ascontiguousarray(X),np.ascontiguousarray(np.c_[E,mask],dtype=np.int32)
