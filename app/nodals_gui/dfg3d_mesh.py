# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-span meshes for Schäfer–Turek 3D-1Z. All coordinates in metres."""
import numpy as np
from .unified_core import audit_mesh,save_raw,write,integer,positive

L,H,D=2.5,.41,.1
XC,YC=.5,.2
TAPS=np.array([[XC-D/2,YC,H/2],[XC+D/2,YC,H/2]])
KEYS=('method','sectors','rings','span','up','down','h','cap')
DEFAULT=dict(method='swept',sectors=48,rings=10,span=16,up=9,down=32,h=.045,cap=600000)
WALLS=('cylinder','bottom','top','front','back')


def settings(raw):
    c={**DEFAULT,**raw}
    for key,lo,hi in [('sectors',16,512),('rings',3,160),('span',4,256),
                      ('up',2,400),('down',4,1200),('cap',1,10000000)]:
        c[key]=integer(c[key],key,lo,hi)
    c['h']=positive(c['h'],'Bulk spacing')
    if c['method'] not in ('swept','gmsh'):raise ValueError('Select a mesh method.')
    if c['span']%2 or c['sectors']%8:
        raise ValueError('Use even span intervals and a multiple of 8 cylinder sectors.')
    return {k:c[k] for k in KEYS}


def count(c):
    return 6*c['span']*(c['sectors']*c['rings']+(c['sectors']//4)*(c['up']+c['down']))


def graded(t):
    return .5*t+.25*(1-np.cos(np.pi*t))


def section(c):
    """Quadrant-matched O-grid joining a square outer block to straight ducts."""
    n=c['sectors']//8
    points=[]
    keys=[]
    idx={}
    tri=[]
    def node(x,y,key):
        xy=(round(float(x),13),round(float(y),13))
        if xy not in idx:
            idx[xy]=len(points)
            points.append(xy)
            keys.append(key)
        return idx[xy]
    def strip(a,b):
        for j in range(len(a)-1):
            tri.extend(((a[j],a[j+1],b[j]),(a[j+1],b[j+1],b[j])))
    t=np.arange(n+1)/n
    outer=2*graded(.5+.5*t)-1
    co=np.cos(t*np.pi/4)
    si=np.sin(t*np.pi/4)
    for sx in (-1,1):
        for sy in (-1,1):
            for swap in (False,True):
                arc=np.array([si,co] if swap else [co,si]).T*D/2
                side=np.array([outer,np.ones_like(t)] if swap else [np.ones_like(t),outer]).T
                start=arc*[sx,sy]+[XC,YC]
                end=side*[sx*.2,sy*H/2]+[XC,H/2]
                for i,s in enumerate(graded(np.arange(c['rings']+1)/c['rings'])):
                    row=[node(x,y,(0,i,swap,j)) for j,(x,y) in enumerate((1-s)*start+s*end)]
                    if i:strip(old,row)
                    old=row
            for i,t0 in enumerate(np.linspace(0,1,c['up' if sx<0 else 'down']+1)):
                x=.3*(1-t0) if sx<0 else .7+(L-.7)*(.42*t0+.58*t0*t0)
                row=[node(x,H/2*(1+sy*v),(1,i,0,j)) for j,v in enumerate(outer)]
                if i:strip(old,row)
                old=row
    # One edge ordering per cross-section, including all block interfaces.
    tri=np.asarray([sorted(q,key=keys.__getitem__) for q in tri],dtype=np.int32)
    return np.asarray(points),tri


def swept(c):
    if count(c)>c['cap']:raise ValueError(f"Need {count(c):,} tets. Increase the cap or use fewer intervals.")
    xy,tri=section(c)
    n=len(xy)
    nz=c['span']
    z=H*graded(np.arange(nz+1)/nz)
    X=np.c_[np.tile(xy,(nz+1,1)),np.repeat(z,n)]
    a,b,d=tri.T
    # Opposite sweeps from the midspan ensure exact reflection in z.
    slab=np.vstack((np.c_[a,b,d,d+n],np.c_[a,b,b+n,d+n],np.c_[a,a+n,b+n,d+n]))
    half=(slab[None,:,:]+np.arange(nz//2,dtype=np.int32)[:,None,None]*n).reshape(-1,4)
    E=np.vstack((half,(nz-half//n)*n+half%n))
    if len(E)!=count(c):raise ValueError('Unexpected element count.')
    return X,E


def gmsh_volume(c):
    """A 3D Delaunay fill. Four vertical cylinder seams include the midspan taps."""
    if c['h']<(L*H**2/c['cap'])**(1/3):
        raise ValueError('Bulk size too small for the tetrahedron cap. Increase the size or the cap.')
    import gmsh as gm
    gm.initialize(['LiteSolve-A','-nopopup'],readConfigFiles=False)
    try:
        gm.model.add('DFG3D1Z')
        geo=gm.model.geo
        corners=[geo.addPoint(x,y,0) for x,y in [(0,0),(L,0),(L,H),(0,H)]]
        box=[geo.addLine(p,corners[(i+1)%4]) for i,p in enumerate(corners)]
        mid=geo.addPoint(XC,YC,0)
        points=[geo.addPoint(XC+x*D/2,YC+y*D/2,0) for x,y in ((1,0),(0,1),(-1,0),(0,-1))]
        arcs=[geo.addCircleArc(p,mid,points[(i+1)%4]) for i,p in enumerate(points)]
        base=geo.addPlaneSurface([geo.addCurveLoop(box),geo.addCurveLoop(arcs)])
        geo.extrude([(2,base)],0,0,H)
        geo.synchronize()
        for _,edge in gm.model.getEntities(1):
            x0,y0,z0,x1,y1,z1=gm.model.getBoundingBox(1,edge)
            if x0>XC-D and x1<XC+D:
                gm.model.mesh.setTransfiniteCurve(edge,(c['span'] if z1-z0>H/2 else c['sectors']//4)+1)
        for k,v in [('Algorithm3D',1),('MeshSizeExtendFromBoundary',0),('MeshSizeFromPoints',0),
                    ('MeshSizeFromCurvature',0),('MaxNumThreads3D',1)]:
            gm.option.setNumber('Mesh.'+k,v)
        field=gm.model.mesh.field
        tag=field.add('MathEval')
        field.setString(tag,'F',f"Min({c['h']}, {np.pi*D/c['sectors']} + 0.28*Abs(Sqrt((x-0.5)^2+(y-0.2)^2)-0.05))")
        field.setAsBackgroundMesh(tag)
        gm.model.mesh.generate(3)
        tags,xyz,_=gm.model.mesh.getNodes()
        e=gm.model.mesh.getElementsByType(4)[1].reshape(-1,4)
        used,inv=np.unique(e,return_inverse=True)
        order=np.argsort(tags)
        return xyz.reshape(-1,3)[order[np.searchsorted(tags[order],used)]],inv.reshape(-1,4).astype(np.int32)
    finally:gm.finalize()


def exterior(X,E):
    from .unified_core import LOCAL
    keys=np.sort(E[:,LOCAL].reshape(-1,3),axis=1)
    keys=keys[np.lexsort(keys.T[::-1])]
    both=np.all(keys[:-1]==keys[1:],axis=1)
    f=keys[~(np.r_[both,False]|np.r_[False,both])]
    xyz=X[f]
    faces={}
    rest=np.ones(len(f),dtype=bool)
    for name,j,v in [('inlet',0,0),('outlet',0,L),('bottom',1,0),('top',1,H),
                     ('front',2,0),('back',2,H)]:
        take=np.all(abs(xyz[:,:,j]-v)<1.e-9,axis=1)
        faces[name]=f[take]
        rest&=~take
    faces['cylinder']=f[rest]
    radii=np.linalg.norm(X[np.unique(f[rest]),:2]-[XC,YC],axis=1)
    if not len(radii) or not np.allclose(radii,D/2,rtol=0,atol=1.e-8):
        raise ValueError('Expected one cylinder and a closed 3D channel.')
    return faces


def tap_ids(X,cylinder):
    nodes=np.unique(cylinder)
    ids=[]
    for p in TAPS:
        dist=np.linalg.norm(X[nodes]-p,axis=1)
        if np.min(dist)>1.e-8:raise ValueError('Pressure taps must be cylinder nodes at midspan.')
        ids.append(int(nodes[np.argmin(dist)]))
    return ids


def generate(folder,raw):
    c=settings(raw)
    X,E=(swept if c['method']=='swept' else gmsh_volume)(c)
    if len(E)>c['cap']:raise ValueError(f"Mesh has {len(E):,} tets. Increase the cap or coarsen it.")
    E,faces,audit=audit_mesh(X,E,exterior(X,E))
    audit.update(taps=tap_ids(X,faces['cylinder']),settings=c)
    if abs(audit['volume_m3']/(L*H**2-np.pi*D**2*H/4)-1)>.001:
        raise ValueError('Unexpected volume for the 3D channel.')
    save_raw(folder/'raw.npz',X,E,faces)
    write(folder/'mesh_report.json',audit)
    from .solver_adapter import write_mesh_vtu
    write_mesh_vtu(folder/'mesh.vtu',X,E)
    surface=['back','inlet','cylinder']
    ix=np.unique(np.vstack([faces[k] for k in surface]))
    np.savez_compressed(folder/'preview.npz',X=X[ix],**{k:np.searchsorted(ix,faces[k]) for k in surface})
    print(f"DFG 3D-1Z   {len(E):,} tets   {len(X):,} nodes   quality {audit['min_quality']:.4g}",flush=True)
