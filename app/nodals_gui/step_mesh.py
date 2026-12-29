# SPDX-License-Identifier: GPL-3.0-or-later
"""Wide and reduced-span Vogel–Eaton steps. The plane of reflection is an interior plane."""
from itertools import permutations
import numpy as np
from .unified_core import integer,positive,read,write,save_raw,audit_mesh

H=.0381
WIDTH=.45
SLIP_WIDTH=3*H
STEP_ID='vogel_eaton_step'
SLIP_ID='vogel_eaton_step_3h'
STEP_IDS=(STEP_ID,SLIP_ID)
# MeshTau boundary-layer nodes and the old streamwise sampling stations.
D=np.array([0,.12,.22,.32,.42,.52,.62,.72,.82,.92,.0405/H,1.16,1.30,1.46,1.63,1.81,2.])
STATIONS=(2.2,3.,3.73,4.46,5.19,5.93,6.66,7.39,8.86)

def step_width(kind):
    if kind not in STEP_IDS:raise ValueError('Unknown step benchmark')
    return SLIP_WIDTH if kind==SLIP_ID else WIDTH

UP=3.8
END=25.
WALLS=('floor','upstream','step','ceiling','left','right')
KINDS={**dict.fromkeys(WALLS,'wall'),'inlet':'inlet','outlet':'outlet'}
DEFAULT=dict(up=20,near=72,tail=32,lower=6,upper=24,span=48,floor_first=.3*H,wall_first=.12*H)
COARSE=dict(DEFAULT,up=12,near=42,tail=20,lower=4,upper=16,span=32)
WIDE=dict(DEFAULT,up=38,near=125,tail=50,lower=8,upper=32,span=96)
PREVIEW=dict(COARSE,up=4,near=12,tail=6,lower=3,upper=6,span=10)
SLIP_DEFAULT=dict(WIDE,span=24,step_first=.1*H)
SLIP_MEDIUM=dict(DEFAULT,span=16,step_first=.12*H)
SLIP_COARSE=dict(COARSE,span=8,step_first=.12*H)

def volume(width):
    return (4*UP+5*END)*H**2*width
VOLUME=volume(WIDTH)

def kinds(kind):
    return dict(KINDS,left='slip',right='slip') if kind==SLIP_ID else KINDS.copy()


def geometry(g,kind=STEP_ID):
    width=step_width(kind)
    o=g.model.occ
    pts=[o.addPoint(x*H,y*H,-width/2) for x,y in
         [(-UP,1),(0,1),(0,0),(END,0),(END,5),(-UP,5)]]
    edges=[o.addLine(pts[i-1],pts[i]) for i in range(len(pts))]
    plane=o.addPlaneSurface([o.addCurveLoop(edges)])
    solid=[v for v in o.extrude([(2,plane)],0,0,width) if v[0]==3]
    o.synchronize()
    if len(solid)!=1 or not np.isclose(o.getMass(*solid[0]),volume(width)):
        raise ValueError('Unexpected step volume')
    planes={'inlet':(0,-UP*H),'outlet':(0,END*H),'floor':(1,0.),'step':(0,0.),
            'ceiling':(1,5*H),'upstream':(1,H),'left':(2,-width/2),'right':(2,width/2)}
    records=[]
    for d,t in sorted(g.model.getBoundary(solid,oriented=False)):
        bounds=g.model.getBoundingBox(d,t)
        name,=[k for k,(ax,v) in planes.items() if max(abs(bounds[i]-v) for i in (ax,ax+3))<2.e-6]
        records.append(dict(id=str(t),label=name,suggested=kinds(kind)[name],area=o.getMass(d,t),
                            center=list(o.getCenterOfMass(d,t)),type='Plane'))
    if {f['label'] for f in records}!=set(KINDS):raise ValueError('Missing step patch')
    return dict(step_id=kind,width_m=width,volume=solid[0][1],volume_m3=volume(width),faces=records,
                bounds=list(g.model.getBoundingBox(*solid[0])),gmsh_version=g.__version__)

def distances(meta):
    width=step_width(meta.get("step_id",STEP_ID))
    # Exact distance to each finite face inside the L-shaped duct.
    expr={'floor':'Sqrt(y*y+Max(-x,0)^2)','upstream':f'Sqrt(Max(x,0)^2+(y-{H})^2)',
          'step':f'Sqrt(x*x+Max(y-{H},0)^2)','ceiling':f'{5*H}-y','left':f'z+{width/2}',
          'right':f'{width/2}-z','inlet':f'Sqrt((x+{UP*H})^2+Max({H}-y,0)^2)','outlet':f'{END*H}-x'}
    return {r['id']:expr[r['label']] for r in meta['faces']}

def plan(req):
    p={k:integer(req[k],k,lo,hi) for k,lo,hi in [('up',2,1000),('near',6,3000),('tail',2,1500),
                                                ('upper',6,500),('lower',3,200),('span',4,1000)]}
    p['step_id']=req.get('step_id',STEP_ID)
    p['width_m']=step_width(p['step_id'])
    if p['span']%2:raise ValueError('Use an even number of spanwise intervals')
    for k in ('floor_first','wall_first'):
        p[k]=positive(req[k],k)
        if not 1.e-5*H<p[k]<.9*H:raise ValueError('Use positive first heights below 0.9H')
    if p['step_id']==SLIP_ID:
        p['step_first']=positive(req.get('step_first',.1*H),'Step face first height')
        if not 1.e-5*H<p['step_first']<.9*H:raise ValueError('Step face first height must be below 0.9H')
    elif p['floor_first']+p['wall_first']>=.98*H:
        raise ValueError('The floor and lip intervals must leave space inside one step height')
    cells=p['up']*p['upper']+(p['near']+p['tail'])*(p['upper']+p['lower'])
    p['tets']=cells*p['span']*6
    return p

def graded(length,n,first,last=None):
    # A smooth transition to a core spacing solved from the exact remaining length.
    # Edge intervals are independent of the number of interior intervals.
    w=np.arange(n,dtype=float)
    a=np.maximum(1-w/min(3,n//2),0.)**2
    b=a[::-1] if last is not None else np.zeros(n)
    if last is None:last=0.
    weight=1.-a-b
    remaining=length-first*a.sum()-last*b.sum()
    if remaining<=0:
        a[:]=0.;a[0]=1.
        if last:b=np.r_[np.zeros(n-1),1.]
        weight=1.-a-b
        remaining=length-first-last
    widths=first*a+last*b+weight*(remaining/weight.sum())
    if widths.min()<=0:raise ValueError('Too little space for the requested first heights')
    out=np.r_[0.,np.cumsum(widths)]
    out[-1]=length
    return out

def axes(p):
    wall=p['wall_first']
    if p.get('step_id')==SLIP_ID:
        # The old 3H span had no sidewall grading. Reproduce the archived
        # MeshTau planes for the original settings, keeping each count editable.
        if p['near']==125:
            ends=(0.,*STATIONS,12.)
            near=H*np.concatenate([np.linspace(a,b,int(np.ceil((b-a)/.1)),endpoint=False)
                                   for a,b in zip(ends,ends[1:])]+[[12.]])
            j=int(np.searchsorted(near,STATIONS[0]*H))
            if not np.isclose(p['step_first'],.1*H,rtol=1e-10,atol=1e-13):
                near[:j+1]=graded(near[j],j,p['step_first'])
        else:
            near=graded(12*H,p['near'],p['step_first'])
        xs=np.r_[H*np.linspace(-UP,0,p['up'],endpoint=False),near,
                 H*np.linspace(12,END,p['tail']+1)[1:]]
        # Keep the first floor interval independent from the lip spacing.
        low=np.r_[0.,np.linspace(p['floor_first'],H,p['lower'])]
        if p['upper']==32:
            d=D.copy()
            if not np.isclose(wall,.12*H,rtol=1e-10,atol=1e-13):
                d[1:]=np.interp(D[1:],[D[1],2.],[wall/H,2.])
            upper=H*np.r_[1+d[1:],5-d[-2::-1]]
        else:
            upper=H+graded(4*H,p['upper'],wall,wall)[1:]
        z=np.linspace(0,SLIP_WIDTH/2,p['span']//2+1)
        return xs,np.r_[low,upper],np.r_[-z[:0:-1],z]
    xs=np.r_[np.linspace(-UP*H,0,p['up'],endpoint=False),graded(12*H,p['near'],wall),
             np.linspace(12*H,END*H,p['tail']+1)[1:]]
    ys=np.r_[graded(H,p['lower'],p['floor_first'],wall),
             H+graded(4*H,p['upper'],wall,wall)[1:]]
    z=WIDTH/2-graded(WIDTH/2,p['span']//2,wall)
    return xs,ys,np.r_[-z[:-1],z[::-1]]

def build(req):
    p=plan(req)
    if p['tets']>integer(req['cap'],'Tetrahedron limit',1,10000000):
        raise ValueError(f"Requested {p['tets']:,} tets exceed the limit. Reduce the counts or increase the limit.")
    xs,ys,zs=axes(p)
    u,l,nz=p['up'],p['lower'],p['span']
    i,j,k=np.indices((len(xs)-1,len(ys)-1,nz),dtype=np.int32).reshape(3,-1)
    keep=(i>=u)|(j>=l)
    i,j,k=i[keep],j[keep],k[keep]
    ids=np.full((len(xs),len(ys),len(zs)),-1,np.int32)
    ids[u:]=0
    ids[:,l:]=0
    active=np.where(ids==0)
    X=np.column_stack([axis[ix] for axis,ix in zip((xs,ys,zs),active)])
    ids[active]=np.arange(len(X),dtype=np.int32)
    cells=np.stack([ids[i+a,j+b,k+c] for a,b,c in np.ndindex(2,2,2)],axis=1)
    if cells.min()<0:raise ValueError('Inactive step vertex in brick')
    left=k<nz//2
    cells[left]=cells[left][:,np.arange(8)^1]
    pat=np.array([[0,a,a+b,7] for a,b,c in permutations((4,2,1))])
    E=cells[:,pat].reshape(-1,4).copy()
    # Reflected bricks have the same local split after reversing the span bit.
    rows=cells.reshape(-1,nz,8)
    for q in range(0,len(rows),256):
        strip=rows[q:q+256]
        a=strip[:,:nz//2]
        if not np.array_equal(a+nz-2*(a%(nz+1)),strip[:,::-1][:,:nz//2]):
            raise ValueError('Broken mirror pairing')
    def surface(mask,bit,value):
        face=np.flatnonzero((np.arange(8)&bit)==value)
        return cells[mask][:,face[[[0,1,3],[0,3,2]]]].reshape(-1,3)
    faces={'inlet':surface(i==0,4,0),'outlet':surface(i==len(xs)-2,4,4),
           'floor':surface(j==0,2,0),'step':surface((i==u)&(j<l),4,0),
           'upstream':surface((i<u)&(j==l),2,0),'ceiling':surface(j==len(ys)-2,2,2),
           'left':surface(k==0,1,1),'right':surface(k==nz-1,1,1)}
    if len(E)!=p['tets']:raise ValueError('Step tet count mismatch')
    for start in range(0,len(E),100000):
        e=E[start:start+100000]
        v=X[e]
        neg=np.linalg.det(v[:,1:]-v[:,:1])<0
        e[neg,1:3]=e[neg,1:3][:,::-1]
    if p['step_id']==SLIP_ID:
        E=E[np.argsort(E.min(1),kind='stable')]
    return X,E,faces,p

def run(req,out,scan):
    from .unified_mesh import save_preview
    kind=req.get('step_id',STEP_ID)
    if scan:req=dict(PREVIEW,cap=100000,step_id=kind)
    X,E,faces,p=build(req)
    E,faces,audit=audit_mesh(X,E,faces)
    if not np.isclose(audit['volume_m3'],volume(p['width_m']),rtol=1e-9):raise ValueError('Bad step volume')
    if scan:
        meta=dict(source='ve_step',structured=True,step_id=kind,width_m=p['width_m'],faces=[
            dict(id=k,label=k,area=audit['faces'][k]['area'],type='Step face',suggested=kinds(kind)[k]) for k in faces])
        save_preview(out,X,faces,meta)
        return
    meta=read(out/'geometry.json')
    if meta['source']!='ve_step' or not meta.get('structured') or meta.get('step_id',STEP_ID)!=kind:raise ValueError('Rescan the step')
    for name in WALLS:
        row=audit['faces'][name]
        heights=4*np.asarray(row['centroid_distance_m'])
        expected=p['floor_first' if name=='floor' else 'wall_first']
        if kind==SLIP_ID:
            if name in ('left','right'):expected=SLIP_WIDTH/p['span']
            elif name=='step':expected=p['step_first']
        if not np.allclose(heights,expected,atol=1e-9):
            raise ValueError('Unexpected wall spacing for '+name)
        row['normal_height_min_median_max_m']=heights.tolist()
    audit.update(structured=p,mirror_pairs=len(E)//2)
    save_raw(out/'raw.npz',X,E,faces)
    write(out/'mesh_report.json',audit)
    print('VE MIRROR',p,flush=True)
