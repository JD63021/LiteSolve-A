"""Small reflection-symmetric, extruded linear-tet Re=10,000 verification pipe.
The CAD cylinder is exact; the 32-segment boundary of the FE mesh is polygonal.
The same quarter-Delaunay/extrusion construction is used in NodalS' CPU pipe test.
"""
import numpy as np
from scipy.spatial import Delaunay
D=.0889
L=50*D
NU=1.460735e-5
RE=10000.
UB=RE*NU/D
K=1.5*(.05*UB)**2
OMEGA=np.sqrt(K)/(.09**.25*.07*D)
NAME='pipe50D_re10000.step'
NR=4
NZ=64


def port_names(meta):
    # Cylinder aligned with +Z. Require exactly two end faces and one side.
    if len(meta['surfaces'])!=3: raise ValueError('The structured demo must have three CAD faces.')
    b=np.array(meta['bounds']);dims=b[3:]-b[:3]
    if not np.allclose(dims,[D,D,L],atol=2e-6,rtol=1e-5): raise ValueError('Unexpected demo pipe dimensions.')
    names={}
    for s in meta['surfaces']:
        box=s['bounds']; z=s['center'][2]
        name='inlet' if abs(z)<1e-6 and abs(box[5]-box[2])<2e-6 else 'outlet' if abs(z-L)<1e-6 and abs(box[5]-box[2])<2e-6 else 'wall'
        names[str(s['tag'])]=name
    if set(names.values())!={'inlet','outlet','wall'}:raise ValueError('Unable to identify pipe end faces.')
    return names


def generate(nr=NR,nz=NZ):
    if nr<2 or nz<4 or nz%4:raise ValueError('Invalid pipe dimensions')
    R=D/2; qxy=[[0.,0.]]
    for j in range(1,nr+1):
        theta=np.linspace(0,np.pi/2,2*j+1)
        xy=R*j/nr*np.c_[np.cos(theta),np.sin(theta)];xy[0,1]=0.;xy[-1,0]=0.;qxy.extend(xy)
    qxy=np.array(qxy);qt=np.sort(Delaunay(qxy).simplices,axis=1)
    xy=[];lookup={};tri=[]
    for sx,sy in ((1,1),(-1,1),(-1,-1),(1,-1)):
        ids=[]
        for v in qxy*[sx,sy]:
            key=tuple(np.round(v/R,13))
            if key not in lookup:lookup[key]=len(xy);xy.append(v)
            ids.append(lookup[key])
        tri.extend(np.array(ids)[qt])
    xy=np.array(xy);tri=np.array(tri,np.int32);ns=len(xy);z=np.linspace(0,L,nz+1)
    X=np.c_[np.tile(xy,(nz+1,1)),np.repeat(z,ns)];E=[]
    for j in range(nz):
        a,b,c=(tri+j*ns).T;A,B,C=a+ns,b+ns,c+ns
        E.extend([np.c_[a,b,c,C],np.c_[a,b,B,C],np.c_[a,A,B,C]])
    E=np.concatenate(E).astype(np.int32);det=np.linalg.det(X[E[:,1:]]-X[E[:,:1]])
    if np.any(det==0):raise ValueError('Degenerate tetrahedron')
    neg=det<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    loc=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    f,k=np.unique(np.sort(E[:,loc].reshape(-1,3),axis=1),axis=0,return_counts=True)
    if k.max()!=2:raise ValueError('Nonconforming extrusion')
    f=f[k==1];inlet=np.all(f<ns,axis=1);outlet=np.all(f>=nz*ns,axis=1);wall=~(inlet|outlet)
    if not np.all(np.isclose(np.linalg.norm(X[f[wall],:2],axis=2),R,rtol=1e-10)):raise ValueError('Unexpected lateral faces')
    S={tuple(t) for t in np.sort(E,axis=1)}
    for sx,sy in ((-1,1),(1,-1)):
        perm=np.array([lookup[tuple(np.round(v/R,13))] for v in xy*[sx,sy]])
        p=(np.arange(nz+1)[:,None]*ns+perm).ravel()
        if not all(tuple(t) in S for t in np.sort(p[E],axis=1)):raise ValueError('Reflection symmetry failed')
    a=xy[tri];area=abs((a[:,1,0]-a[:,0,0])*(a[:,2,1]-a[:,0,1])-(a[:,1,1]-a[:,0,1])*(a[:,2,0]-a[:,0,0]))/2
    return dict(X=X,E=E,section_nodes=np.arange(len(X)).reshape(-1,ns),section_tri=tri,section_area=area,section_s=z,axis=np.array([0.,0.,1.]),diameter=np.array(D)),dict(inlet=f[inlet],outlet=f[outlet],wall=f[wall])
