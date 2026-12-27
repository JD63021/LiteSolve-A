# SPDX-License-Identifier: GPL-3.0-or-later
"""General named patch fixture and DCC open trace audit; no solver changes."""
from itertools import product, permutations
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
LOCAL=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])

def topology(E):
    ff=np.sort(E[:,LOCAL].reshape(-1,3),axis=1);f,inv,c=np.unique(ff,axis=0,return_inverse=True,return_counts=True);inv=inv.ravel()
    if c.max()>2:raise ValueError('Nonmanifold mesh')
    ix=np.argsort(inv);start=np.r_[0,np.cumsum(c[:-1])];a=ix[start]//4
    two=c==2;b=ix[start[two]+1]//4
    adj=coo_matrix((np.ones(len(b),dtype=bool),(a[two],b)),shape=(len(E),len(E))).tocsr()
    if connected_components(adj,directed=False,return_labels=False)!=1:raise ValueError('Mesh has disconnected fluid regions')
    single=c==1;return f[single],a[single]

def outward(X,E,F,owner):
    x=X[F];cross=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);length=np.linalg.norm(cross,axis=1)
    if np.any(length<=0):raise ValueError('Degenerate boundary face')
    n=cross/length[:,None];s=np.sign(np.einsum('fi,fi->f',n,x.mean(1)-X[E[owner]].mean(1)))
    if np.any(s==0):raise ValueError('Invalid face owner')
    return length/2,n*s[:,None]

def manifold(refine=1,curved=False,group_inlets=False):
    """Earlier NodalS_MultiPort manifold: two opposed inlets, 3 outlets.
    Header 120x30x30 mm, 3 outlet channels 20x90x30 mm. No external mesher.
    Each of six normal-direction wall groups may contain disconnected surfaces.
    """
    if not 1<=refine<=4:raise ValueError('refine must be 1..4')
    r=refine;nodes={};X=[];E=[];eye=np.eye(3,dtype=int)
    def node(q):
        q=tuple(q)
        if q not in nodes:nodes[q]=len(X);X.append(q)
        return nodes[q]
    for i,j,k in product(range(12*r),range(12*r),range(3*r)):
        if j>=3*r and not any(a*r<=i<b*r for a,b in ((1,3),(5,7),(9,11))):continue
        q=np.array([i,j,k])
        for p in permutations(range(3)):
            a=q+eye[p[0]];b=a+eye[p[1]];c=b+eye[p[2]];E.append([node(v) for v in (q,a,b,c)])
    X=np.array(X,float)*(.01/r);E=np.array(E,'i4');F,owner=topology(E);xyz=X[F];used=np.zeros(len(F),bool);patches={}
    masks={'inlet_left':np.isclose(xyz[:,:,0],0).all(1),'inlet_right':np.isclose(xyz[:,:,0],.12).all(1)}
    end=np.isclose(xyz[:,:,1],.12).all(1)
    for i,(a,b) in enumerate(((1,3),(5,7),(9,11)),1):masks[f'outlet_{i}']=end&(xyz[:,:,0].mean(1)>a*.01)&(xyz[:,:,0].mean(1)<b*.01)
    for name,sel in masks.items():
        if not sel.any() or np.any(used&sel):raise ValueError('Invalid manifold ports')
        patches[name]=F[sel];used|=sel
    _,normal=outward(X,E,F,owner);axis=abs(normal).argmax(1);sgn=normal[np.arange(len(F)),axis]>0
    for j,label in enumerate('xyz'):
        for sign,lab in ((False,'minus'),(True,'plus')):
            sel=~used&(axis==j)&(sgn==sign)
            if sel.any():patches[f'wall_{label}_{lab}']=F[sel];used|=sel
    if not used.all():raise ValueError('Unassigned boundary')
    if group_inlets:patches['inlet_group']=np.vstack((patches.pop('inlet_left'),patches.pop('inlet_right')))
    if curved:
        x,y,z=X.T;X[:,0]-=.002*np.sin(np.pi*y/.03)*np.sin(np.pi*z/.03)*np.maximum(0,1-x/.025)
    det=np.linalg.det((X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1));E[det<0,1:3]=E[det<0,1:3][:,::-1]
    if np.min(abs(det))<=1e-15 or not np.isfinite(det).all():raise ValueError('Degenerate manifold cell')
    return X,E,patches

def open_trace_plan(g,m):
    """Verify DCC leaves the normal trace of every open face unchanged."""
    E,X=g.E,g.X
    # Match only open faces; O(ne log ne) at setup, never in the nonlinear loop.
    F,own=topology(E);index={tuple(f):int(o) for f,o in zip(F,own)}
    ids=np.vstack((m['inlet_faces'],m['outlet_faces']));owner=np.array([index[tuple(sorted(f))] for f in ids]);local=(E[owner,:,None]==ids[:,None,:]).argmax(1)
    if not np.array_equal(E[owner[:,None],local],ids):raise ValueError('Open face local index mismatch')
    area,n=outward(X,E,ids,owner);maps=np.broadcast_to(np.eye(3),(len(ids),3,3,3)).copy();s=g.slot[owner];sel=s>=0;maps[sel]=g.L[s[sel,None],local[sel]]
    err=float(np.max(abs(np.einsum('fa,fjab->fjb',n,maps)-n[:,None,:])))
    if err>1e-10:raise RuntimeError(f'DCC open normal trace mismatch {err:.3e}')
    return dict(faces=ids,normal=n,area=area,maps=maps,owner=owner,local=local,basis_max=err)

def open_trace_audit(g,plan,U):
    raw=U[plan['faces']];phys=np.einsum('fjab,fjb->fja',plan['maps'],raw);n=plan['normal'];err=float(np.max(abs(np.einsum('fja,fa->fj',phys-raw,n))))
    scale=max(1.,float(np.max(abs(U))))
    if err>1e-10*scale:raise RuntimeError(f'DCC physical open normal trace mismatch {err:.3e}')
    return dict(open_normal_basis_max=plan['basis_max'],open_normal_velocity_max=err)
