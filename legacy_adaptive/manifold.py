"""Conforming structured tetrahedra in a rectangular manifold; no mesher needed."""
from itertools import product,permutations
import numpy as np
from boundary_conditions import exterior,prepare

def mesh(refine=2,curved=False):
    r=refine; nodes={}; X=[]; E=[]
    def node(q):
        q=tuple(q)
        if q not in nodes:nodes[q]=len(X);X.append(q)
        return nodes[q]
    eye=np.eye(3,dtype=int)
    for i,j,k in product(range(12*r),range(12*r),range(3*r)):
        if j>=3*r and not any(a*r<=i<b*r for a,b in [(1,3),(5,7),(9,11)]):continue
        q=np.array([i,j,k]);
        for perm in permutations(range(3)):
            a=q+eye[perm[0]];b=a+eye[perm[1]];c=b+eye[perm[2]]
            E.append([node(v) for v in (q,a,b,c)])
    X=np.array(X,float)*(.01/r);E=np.array(E,'i4');F,_,_=exterior(E); xyz=X[F]; masks={}
    masks['inlet_left']=np.isclose(xyz[:,:,0],0).all(1)
    masks['inlet_right']=np.isclose(xyz[:,:,0],.12).all(1)
    end=np.isclose(xyz[:,:,1],.12).all(1)
    for i,(a,b) in enumerate([(1,3),(5,7),(9,11)],1):masks[f'outlet_{i}']=end&(xyz[:,:,0].mean(1)>a*.01)&(xyz[:,:,0].mean(1)<b*.01)
    masks['walls']=~np.logical_or.reduce(list(masks.values()))
    patches={k:F[v] for k,v in masks.items()}
    if curved:
        # warp only the left end and taper into the manifold; creates a nonplanar inlet.
        x,y,z=X.T;X[:,0]-=.002*np.sin(np.pi*y/.03)*np.sin(np.pi*z/.03)*np.maximum(0,1-x/.025)
    return X,E,patches
