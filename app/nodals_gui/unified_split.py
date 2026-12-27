# SPDX-License-Identifier: GPL-3.0-or-later
"""Global pulling triangulation from previous manifold experiment."""
import numpy as np
FACES={6:((0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)),
       7:((0,3,2,1),(0,1,4),(1,2,4),(2,3,4),(3,0,4)),
       5:((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))}
REF={6:np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1]]),
     7:np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[.5,.5,1]]),
     5:np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])}
NODES={4:4,5:8,6:6,7:5}

def det(x):
    return np.einsum('...i,...i->...',x[...,1,:]-x[...,0,:],np.cross(x[...,2,:]-x[...,0,:],x[...,3,:]-x[...,0,:]))

def split_pattern(kind,order):
    root=min(range(len(order)),key=order.__getitem__); out=[]
    for face in FACES[kind]:
        if root in face:continue
        j=min(range(len(face)),key=lambda i:order[face[i]])
        face=face[j:]+face[:j]
        for i in range(1,len(face)-1):
            t=[root,face[0],face[i],face[i+1]]
            if det(REF[kind][t])<0:t[2],t[3]=t[3],t[2]
            out.append(t)
    return np.array(out,dtype=np.int32)

def split(kind,conn):
    if kind==4:return conn.copy()
    # Group by relative order (at most 720 patterns for prisms).
    order=np.argsort(np.argsort(conn,axis=1),axis=1)
    patterns,inv=np.unique(order,axis=0,return_inverse=True)
    parts=[]
    for i,p in enumerate(patterns):
        parts.append(conn[inv==i][:,split_pattern(kind,p)].reshape(-1,4))
    return np.concatenate(parts)

