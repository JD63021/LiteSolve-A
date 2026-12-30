# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-domain structured sections swept and split into conforming mirrored tets."""
import math
import numpy as np
from . import unified_sudo as sudo, unified_choi as choi
from .unified_core import positive,integer,audit_mesh,read,write,save_raw


def plan(req):
    kind=req['source']
    d=positive(req['diameter'],'Diameter')
    h=positive(req['first'],'First normal thickness')
    g=positive(req['growth'],'Growth')
    if not 1.0<=g<=2.0:raise ValueError('Choose growth between 1 and 2')
    axial=integer(req['axial'],'Intervals per diameter',2,200)
    if h>=.25*d:raise ValueError('Use first thickness below one quarter of the diameter or duct side')
    if kind=='choi180':
        up,arc,down=choi.UP,math.pi*choi.RC,choi.DOWN
        # Exact requested wall spacing and growth up to a uniform central core.
        widths=[]
        for j in range(128):
            widths.append(h*g**j)
            if sum(widths)>=d/2-1e-15*d:break
        else:raise ValueError('Over 128 cells per half-side. Increase the first height or growth.')
        lo,hi=h,widths[-1]
        for _ in range(60):
            mid=(lo+hi)/2
            if sum(min(mid,a) for a in widths)<d/2:lo=mid
            else:hi=mid
        widths=[min(hi,w) for w in widths]
        if abs(sum(widths)-d/2)>1e-9*d:
            raise ValueError('For uniform spacing choose an integer number of cells across each half-side, or increase growth.')
        n=len(widths)
        rings=transition=0
        name='Graded square'
    elif kind in ('cylinder','sudo90'):
        up,arc,down=(positive(req.get('length',50*d),'Pipe length'),0.,0.) if kind=='cylinder' else (sudo.UP,math.pi*sudo.RC/2,sudo.DOWN)
        n=integer(req['sectors'],'Circumferential divisions',16,512)
        if n%8:raise ValueError('Circumferential divisions must be a multiple of 8')
        # Convert the face-normal height on the faceted pipe to radial spacing.
        radial=h/math.cos(math.pi/n)
        n//=8
        widths=[radial]
        while sum(widths)+widths[-1]*g<=.245*d:
            if len(widths)>=128:raise ValueError('Over 128 rings. Increase the first height or growth.')
            widths.append(widths[-1]*g)
        rings=len(widths)
        transition=max(1,round(n*.45))
        name='Circular O-grid'
    else:raise ValueError('Unsupported swept geometry')
    if kind!='cylinder':
        fixed=choi if kind=='choi180' else sudo
        if d!=fixed.D:raise ValueError('Incorrect benchmark diameter')
    steps=[int(math.ceil(up/d*axial-1e-10)),0,int(math.ceil(down/d*axial-1e-10))]
    if arc:
        multiple=4 if kind=='choi180' else 6
        steps[1]=multiple*int(math.ceil(arc/d*axial/multiple))
    count=24*(n*n+2*n*(rings+transition))*sum(steps)
    return dict(method=name,first_m=h,growth=g,intervals=steps,quarter_n=n,
                radial_rings=rings,transition_rows=transition,widths_m=widths,
                expected_tets=count,axial_per_D=axial)


def quadrant(d,p):
    n=p['quarter_n']
    r=d/2
    if p['radial_rings']:
        inner=r-sum(p['widths_m'])
        axis=np.linspace(0,.52*inner,n+1)
    else:
        axis=np.r_[0.,r-np.cumsum(p['widths_m'])[-2::-1],r]
    pts=[(x,y) for y in axis for x in axis]
    def ix(i,j):return j*(n+1)+i
    quads=[[ix(i,j),ix(i+1,j),ix(i+1,j+1),ix(i,j+1)] for j in range(n) for i in range(n)]
    ring=np.array([ix(n,i) for i in range(n+1)]+[ix(i,n) for i in range(n-1,-1,-1)])
    if p['radial_rings']:
        square=np.array(pts)[ring]
        a=np.linspace(0,math.pi/2,2*n+1)
        unit=np.c_[np.cos(a),np.sin(a)]
        unit[-1,0]=0.
        t=p['transition_rows']
        levels=[square+(inner*unit-square)*(i/t) for i in range(1,t+1)]
        levels.extend(unit*rad for rad in (r-np.cumsum(p['widths_m']))[-2::-1])
        levels.append(r*unit)
        for row in levels:
            new=np.arange(len(pts),len(pts)+len(ring))
            pts.extend(row)
            quads.extend(np.c_[ring[:-1],new[:-1],new[1:],ring[1:]])
            ring=new
    pts=np.asarray(pts)
    q=np.array(quads)
    # Prefer the shorter diagonal. In the square corner connect the corner
    # to the interior node, splitting the two physical faces across cells.
    alt=np.linalg.norm(pts[q[:,1]]-pts[q[:,3]],axis=1)+1e-12*d < np.linalg.norm(pts[q[:,0]]-pts[q[:,2]],axis=1)
    q[alt]=np.roll(q[alt],1,axis=1)
    tri=np.vstack((q[:,[0,1,2]],q[:,[0,2,3]]))
    v=pts[tri[:,1:]]-pts[tri[:,:1]]
    if np.any(np.linalg.det(v)<=0):raise ValueError('Inverted cross-section. Adjust radial grading.')
    return pts,np.sort(tri,axis=1),np.sort(np.c_[ring[:-1],ring[1:]],axis=1)


def cross_section(d,p):
    q,tri,edges=quadrant(d,p)
    signs=np.array([[1,1],[-1,1],[1,-1],[-1,-1]])
    sec,maps=np.unique((signs[:,None]*q).reshape(-1,2),axis=0,return_inverse=True)
    maps=maps.reshape(4,-1)
    return sec,maps[:,tri].reshape(-1,3).astype('i'),maps[:,edges].reshape(-1,2).astype('i')


def path(kind,d,steps,pipe_length_D=50.):
    a,b,c=steps
    if kind=='cylinder':
        z=np.linspace(0,pipe_length_D*d,a+1)
        return np.c_[0*z,0*z,z],np.tile([1.,0.,0.],(len(z),1)),np.array([0.,1.,0.])
    square=kind=='choi180'
    m=choi if square else sudo
    angle=np.linspace(0,math.pi if square else math.pi/2,b+1)
    co,si=np.cos(angle),np.sin(angle)
    co[abs(co)<1e-14]=0.
    si[abs(si)<1e-14]=0.
    up=np.linspace(-m.UP,0,a+1)[:-1]
    down=np.linspace(0,m.DOWN,c+1)[1:]
    s=1 if square else -1
    curve=m.RC*np.c_[si,s*(co-1),0*si]
    normals=np.c_[si,s*co,0*si]
    tail=curve[-1]+down[:,None]*np.array([-1.,0.,0.] if square else [0.,1.,0.])
    return (np.vstack([np.c_[up,0*up,0*up],curve,tail]),
            np.vstack([np.tile(normals[0],(a,1)),normals,np.tile(normals[-1],(c,1))]),
            np.array([0.,0.,1.]))


def build(req):
    p=plan(req)
    length_D=float(req.get('length',50*float(req['diameter'])))/float(req['diameter']) if req['source']=='cylinder' else 50.
    return build_sweep(req,p,pipe_length_D=length_D)


def build_sweep(req,p,pipe_length_D=50.):
    """Sweep a validated circular or bend section plan into mirrored tetrahedra."""
    cap=integer(req['cap'],'Tetrahedron cap',1,10000000)
    if p['expected_tets']>cap:
        raise ValueError(f"This mesh needs {p['expected_tets']:,} tets. Raise the cap or reduce resolution.")
    kind=req['source']
    d=float(req['diameter'])
    sec,cap_tri,edge_nodes=cross_section(d,p)
    n=len(sec)
    C,H,V=path(kind,d,p['intervals'],pipe_length_D)
    X=(C[:,None]+H[:,None]*sec[:,0,None]+V*sec[:,1,None]).reshape(-1,3)
    layers=len(C)-1
    # Sort on the seed quadrant only. Sorting after reflection would change
    # diagonals. Reusing the same block makes this audit valid in every slab.
    a,b,c=cap_tri.T
    block=np.vstack([np.c_[a,b,c,c+n],np.c_[a,b,b+n,c+n],np.c_[a,a+n,b+n,c+n]])
    lookup={tuple(v):i for i,v in enumerate(sec)}
    def ordered(e):
        e=np.sort(e,axis=1)
        return e[np.lexsort(e.T[::-1])]
    original=ordered(block)
    p['reflections']=[]
    for sign,axis in ([((-1,1),0),((1,-1),1)] if kind=='cylinder' else [((1,-1),2)]):
        rev=np.array([lookup[tuple(v)] for v in sec*sign])
        flip=np.r_[rev,rev+n]
        if not np.array_equal(ordered(flip[block]),original):
            raise ValueError('Tet reflection failed')
        xyz=X.reshape(-1,n,3)
        if not np.array_equal(xyz[:,rev],xyz*np.where(np.arange(3)==axis,-1,1)):
            raise ValueError('Node reflection failed')
        p['reflections'].append('xyz'[axis])
    p['paired_tets']=int(len(block)*layers)
    if p['paired_tets']!=p['expected_tets']:raise ValueError('Unexpected sweep count')
    E=(block+np.arange(layers,dtype='i')[:,None,None]*n).reshape(-1,4)
    # For each seed element the determinant sign must be consistent throughout
    # the sweep, including after the solver casts coordinates to single precision.
    for coords in [X,X.astype('f')]:
        for start in range(0,len(E),len(block)*max(1,60000//len(block))):
            e=E[start:start+len(block)*max(1,60000//len(block))]
            det=np.linalg.det(coords[e[:,1:]]-coords[e[:,:1]]).reshape(-1,len(block))
            if start==0 and coords is X:sign=np.sign(det[0])
            if not (det*sign>0).all():raise ValueError('Inverted or collapsed sweep cell. Increase first height or change grading.')
    slab=E.reshape(-1,len(block),4)
    neg=sign<0
    slab[:,neg]=slab[:,neg][:,:,[0,2,1,3]]
    faces={'inlet':cap_tri,'outlet':cap_tri+layers*n}
    a,b=edge_nodes.T
    side=np.vstack([np.c_[a,b,b+n],np.c_[a,a+n,b+n]])
    wall=side+np.arange(layers,dtype='i')[:,None,None]*n
    if kind=='sudo90':
        i,j,_=p['intervals']
        for name,w in zip(('upstream','bend','downstream'),(wall[:i],wall[i:i+j],wall[i+j:])):
            faces['wall_'+name]=w.reshape(-1,3)
    elif kind=='choi180':
        mid=sec[side%n].mean(1)
        for name,idx,sgn in [('inner',0,-1),('outer',0,1),('top',1,1),('bottom',1,-1)]:
            faces['wall_'+name]=wall[:,abs(mid[:,idx]-sgn*d/2)<d*1.e-10].reshape(-1,3)
    else:faces['wall']=wall.reshape(-1,3)
    return X,E,faces,p


def run(req,out,scan):
    from .unified_mesh import save_preview
    kind=req['source']
    d=float(req['diameter'])
    if scan:req=dict(req,first=d*.085,growth=1.2,axial=2,sectors=24,cap=500000)
    if scan and kind=='cylinder' and req['length']>50*d:
        # The preview needs only the two end rings of a straight extrusion.
        p=plan(req)
        p['expected_tets']//=p['intervals'][0]
        p['intervals']=[1,0,0]
        X,E,faces,p=build_sweep(req,p,pipe_length_D=req['length']/d)
    else:
        X,E,faces,p=build(req)
    E,faces,audit=audit_mesh(X,E,faces)
    area=d*d if kind=='choi180' else np.pi*d*d/4
    if abs(audit['volume_m3']/(area*req['length'])-1)>.05:raise ValueError('Check swept volume')
    if scan:
        meta=dict(source=kind,structured=True,faces=[
            dict(id=k,label=k,area=audit['faces'][k]['area'],type='Swept surface',
                 suggested='wall' if k.startswith('wall') else k) for k in faces])
        save_preview(out,X,faces,meta)
        return
    meta=read(out/'geometry.json')
    if meta.get('source')!=kind or {a['id'] for a in meta['faces']}!=set(faces):
        raise ValueError('Rescan the selected benchmark geometry')
    for name,row in audit['faces'].items():
        if name.startswith('wall'):
            measured=4*np.array(row['centroid_distance_m'])
            row['normal_height_min_median_max_m']=measured.tolist()
            if np.max(abs(measured/p['first_m']-1))>.05:
                raise ValueError('First height differs from request by more than 5%. Refine the bend.')
    audit['structured']=p
    save_raw(out/'raw.npz',X,E,faces)
    write(out/'mesh_report.json',audit)
    print('SYMMETRIC SWEEP',p,flush=True)
