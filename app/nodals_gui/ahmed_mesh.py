# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-width A5 tunnel, restored from PREPARE_A5, scale 1.5."""
import math
import numpy as np
from .unified_core import positive

L,W,H,G,R,S=1.044,.389,.288,.05,.1,.222
XMIN,XMAX,YMAX,ZMAX,SPLIT=-6.5,8.5,.935,1.4,-3.4
BODY=('body_front','body_side0','body_side1','body_roof','body_underbody','body_slant','body_base')
SLIP=('tunnel_roof','tunnel_side0','tunnel_side1','ground_upstream_slip')
KINDS={**dict.fromkeys(BODY+('ground',),'wall'),**dict.fromkeys(SLIP,'slip'),'inlet':'inlet','outlet':'outlet'}
DEFAULTS={'body':.00975,'gap':.016,'wake':.0645}
ANGLE=25

def geometry(g):
    model=g.model
    o=model.occ
    b=o.addBox(-L,-W/2,G,L,W,H)
    o.synchronize()
    edges=set()
    for d,e in model.getBoundary(model.getBoundary([(3,b)],False,False),False,False):
        bb=model.getBoundingBox(d,e)
        if d==1 and abs(bb[0]+L)<1e-5 and abs(bb[3]+L)<1e-5:
            edges.add(e)
    if len(edges)!=4:raise ValueError('Expected four nose edges')
    rounded=o.fillet([b],sorted(edges),[R])
    dx=S*math.cos(math.radians(ANGLE))
    dz=S*math.sin(math.radians(ANGLE))
    zt=G+H
    pts=[o.addPoint(x,-W/2-.02,z) for x,z in [(-dx,zt),(0,zt-dz),(0,zt)]]
    lines=[o.addLine(pts[i],pts[(i+1)%3]) for i in range(3)]
    f=o.addPlaneSurface([o.addCurveLoop(lines)])
    wedge=[v for v in o.extrude([(2,f)],0,W+.04,0) if v[0]==3]
    body,_=o.cut(rounded,wedge)
    if len(body)!=1 or abs(o.getMass(*body[0])-.11076763002292586)>1e-7:
        raise ValueError('Unexpected Ahmed body CAD volume')
    up=o.addBox(XMIN,-YMAX,0,SPLIT-XMIN,2*YMAX,ZMAX)
    down=o.addBox(SPLIT,-YMAX,0,XMAX-SPLIT,2*YMAX,ZMAX)
    fluid,_=o.cut([(3,down)],body)
    volumes,_=o.fragment([(3,up)],fluid)
    o.synchronize()
    volumes=[v for v in volumes if v[0]==3]
    if len(volumes)!=2:raise ValueError('Lost the upstream slip transition')
    downstream=max(volumes,key=lambda v:o.getCenterOfMass(*v)[0])[1]
    faces=[]
    tol=2e-5
    for d,t in sorted(model.getBoundary(volumes,combined=True,oriented=False)):
        bb=model.getBoundingBox(d,t)
        def flat(axis,v):return abs(bb[axis]-v)<tol and abs(bb[axis+3]-v)<tol
        if flat(0,XMIN):name='inlet'
        elif flat(0,XMAX):name='outlet'
        elif flat(2,0):name='ground_upstream_slip' if bb[3]<=SPLIT+tol else 'ground'
        elif flat(2,ZMAX):name='tunnel_roof'
        elif flat(1,-YMAX):name='tunnel_side0'
        elif flat(1,YMAX):name='tunnel_side1'
        elif flat(0,0):name='body_base'
        elif flat(2,G):name='body_underbody'
        elif flat(2,zt):name='body_roof'
        elif flat(1,-W/2):name='body_side0'
        elif flat(1,W/2):name='body_side1'
        elif abs(bb[0]+dx)<tol and abs(bb[3])<tol and abs(bb[2]-(zt-dz))<tol:name='body_slant'
        elif bb[0]>=-L-tol and bb[3]<=-L+R+tol:name='body_front'
        else:raise ValueError('Unexpected Ahmed tunnel surface '+str(bb))
        faces.append(dict(id=str(t),label=name,suggested=KINDS[name],area=o.getMass(d,t),
                          center=list(o.getCenterOfMass(d,t)),type=model.getType(d,t)))
    if {f['label'] for f in faces}!=set(KINDS):raise ValueError('Incomplete Ahmed surface set')
    return dict(volume=downstream,volumes=[t for d,t in volumes],volume_m3=sum(o.getMass(*v) for v in volumes),
                faces=faces,bounds=[XMIN,-YMAX,0,XMAX,YMAX,ZMAX],gmsh_version=g.__version__)

def sizing(g,meta,req,h,fields):
    sizes={k:positive(req.get('ahmed_sizes',DEFAULTS)[k],k+' mesh size') for k in DEFAULTS}
    if max(sizes.values())>h:raise ValueError('Regional sizes must be at most the far-field h')
    f=g.model.mesh.field
    def add(kind,**values):
        t=f.add(kind)
        for k,v in values.items():f.setNumber(t,k,v)
        return t
    body=[int(v['id']) for v in meta['faces'] if v['label'] in BODY]
    d=add('Distance',Sampling=150)
    f.setNumbers(d,'SurfacesList',body)
    # Coarsen the outer threshold with the body. Smaller boxes still win.
    outer=max(.016,sizes['body'])
    fields.extend([add('Threshold',InField=d,SizeMin=outer,SizeMax=h,DistMin=.025,DistMax=.55),
                   add('Threshold',InField=d,SizeMin=sizes['body'],SizeMax=max(.045,outer),
                       DistMin=.002,DistMax=.09,StopAtDistMax=1)])
    for key,bounds,thick in [('gap',(-1.2,.25,-.29,.29,0,.10),.12),('wake',(-.3,2.,-.45,.45,0,.6),.4)]:
        fields.append(add('Box',VIn=sizes[key],VOut=h,Thickness=thick,
                          **dict(zip(('XMin','XMax','YMin','YMax','ZMin','ZMax'),bounds))))
    local=[float(v) for v in req['local'].values() if float(v)>0]
    hmin=min([*sizes.values(),*local]+([req['box']['h']] if req.get('box') else []))
    g.option.setNumber('Mesh.MeshSizeMin',hmin)
    return dict(algorithm='Gmsh Delaunay 3D',regional_targets_m=sizes,far_m=h,
                outer_transition_m=[.025,.55],near_transition_m=[.002,.09])

def wall_stats(meta,faces,index,E,X):
    rows=[]
    for face in meta['faces']:
        if face['label'] not in BODY:continue
        f=faces[face['id']]
        own=[index[tuple(x)] for x in np.sort(f,axis=1)]
        tri=X[f]
        a=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        y=np.abs(np.einsum('ij,ij->i',X[E[own]].mean(1)-tri[:,0],a))/np.linalg.norm(a,axis=1)
        rows.append(y)
    return np.quantile(np.concatenate(rows),[0,.1,.5,.9,1]).tolist()
