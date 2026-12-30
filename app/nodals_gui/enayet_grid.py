import numpy as np, math
from collections import Counter
def structured(cfg):
    D=1.; R=.5; Rc=2.8; nu=2.3256e-5; Re=43000.; U=Re*nu/D
    f=.022
    for _ in range(100): f=(-2*math.log10(2.51/(Re*math.sqrt(f))))**-2
    ut=U*math.sqrt(f/8); visc=nu/ut
    N,NR,Nup,Nbend,Ndown=[int(cfg[k]) for k in ('circ','radial','up','bend','down')]
    if N%4 or N<8 or NR<2 or Nup<2 or Nbend%6 or Nbend<6 or Ndown<4:raise ValueError('Use a multiple of 4 around the pipe and a multiple of 6 through the bend.')
    if 3*N*(2*NR-1)*(Nup+Nbend+Ndown)>cfg['cap']:raise ValueError('Increase the cell cap or reduce the intervals.')
    h=cfg['height']
    lo=0.; hi=max(3.,(R/h)**(1/(NR-1))+1)
    for _ in range(80):
     q=(lo+hi)/2
     if h*sum(q**i for i in range(NR))>R: hi=q
     else: lo=q
    q=(lo+hi)/2; widths=h*q**np.arange(NR); radii=(R-np.r_[0,np.cumsum(widths)[:-1]])[::-1]
    if min(np.diff(np.r_[0.,radii]))<1e-7:raise ValueError("Radial grading too extreme. Reduce first height or ring count.")
    phi=np.arange(N)*2*np.pi/N
    section=np.vstack([np.zeros((1,2)),np.concatenate([r*np.c_[np.cos(phi),np.sin(phi)] for r in radii])]); ns=len(section)
    def ring(j,i):return 1+j*N+i%N
    tri=[]
    for i in range(N):tri.append((0,ring(0,i),ring(0,i+1)))
    for j in range(NR-1):
     for i in range(N):
      a,b,c,d=ring(j,i),ring(j,i+1),ring(j+1,i+1),ring(j+1,i)
      tri.extend([(a,b,c),(a,c,d)] if i%2==0 else [(a,b,d),(b,c,d)])
    tri=np.array(tri); rank=np.r_[-1,np.repeat(2*np.arange(NR),N)+np.tile(np.arange(N)%2,NR)]
    order=np.take_along_axis(tri,np.argsort(rank[tri],axis=1),axis=1)
    assert np.all(np.diff(rank[order],axis=1)>0)
    # +X inlet, turn to +Y, z=0 reflection. Fine axial resolution at bend and near interfaces.
    def graded(blocks):return np.r_[blocks[0][0],np.concatenate([np.linspace(a,b,n+1)[1:] for a,b,n in blocks])]
    npre=Nup//2
    x=graded([(-5,-2,npre),(-2,0,Nup-npre)])
    angle=np.linspace(0,np.pi/2,Nbend+1)[1:]; out=graded([(0,2,Ndown//4),(2,5,(Ndown+3)//4),(5,15,Ndown-Ndown//4-(Ndown+3)//4)])[1:]
    centers=np.vstack([np.c_[x,np.zeros_like(x),np.zeros_like(x)],np.c_[Rc*np.sin(angle),Rc*(1-np.cos(angle)),np.zeros_like(angle)],np.c_[np.full_like(out,Rc),Rc+out,np.zeros_like(out)]])
    a=np.r_[np.zeros(len(x)),angle,np.full(len(out),np.pi/2)]
    # section first coordinate along inward radius (left normal); second z.
    n=np.c_[-np.sin(a),np.cos(a),np.zeros_like(a)]
    xyz=(centers[:,None,:]+section[None,:,0,None]*n[:,None,:]+section[None,:,1,None]*np.array([0,0,1])).reshape(-1,3)
    t=[]
    for k in range(len(a)-1):
     for i,j,l in order+k*ns:
      I,J,L=i+ns,j+ns,l+ns;t.extend([(i,j,l,L),(i,j,J,L),(i,I,J,L)])
    t=np.array(t); p=xyz[t]; det=np.einsum('ij,ij->i',np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),p[:,3]-p[:,0]); flip=det<0;t[flip,2],t[flip,3]=t[flip,3].copy(),t[flip,2].copy();det=abs(det);assert det.min()>0
    counts=Counter();owners={}
    for loc in [(0,1,2),(0,1,3),(0,2,3),(1,2,3)]:
     for i,face in enumerate(t[:,loc]):
      key=tuple(sorted(face));counts[key]+=1;owners[key]=i
    assert max(counts.values())==2
    bd={1:[],2:[],3:[]}
    for face,c in counts.items():
     if c==1:
      ids=np.array(face); tag=1 if np.all(ids<ns) else 2 if np.all(ids>=len(xyz)-ns) else 3
      if tag==3:assert np.all(ids%ns>=1+(NR-1)*N)
      bd[tag].append(face)
    assert len(bd[1])==len(bd[2])==len(tri) and len(bd[3])==2*N*(len(a)-1)
    wall=np.array(bd[3]);wp=xyz[wall];norm=np.cross(wp[:,1]-wp[:,0],wp[:,2]-wp[:,0]);norm/=np.linalg.norm(norm,axis=1)[:,None]; cc=xyz[t[[owners[tuple(w)] for w in wall]]].mean(axis=1)
    y=np.abs(np.einsum('ij,ij->i',cc-wp.mean(axis=1),norm))/visc
    # connectivity reflection test
    perm=np.r_[0,1+np.repeat(np.arange(NR)*N,N)+np.tile((-np.arange(N))%N,NR)]
    assert {tuple(sorted(row)) for row in t}=={tuple(sorted(row)) for row in (t//ns*ns+perm[t%ns])}
    edge2=sum(np.sum((xyz[t[:,i]]-xyz[t[:,j]])**2,axis=1) for i,j in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)])
    quality=12*(det/2)**(2/3)/edge2
    return xyz,t.astype('i4'),dict(wall=wall,inlet=np.array(bd[1]),outlet=np.array(bd[2])),dict(radial_heights_m=widths.tolist(),mirror_verified=True)

def geometry(X):
    x,y,z=X.T
    a=np.where(x<=0,0.,np.where(y>=2.8,np.pi/2,np.arctan2(x,2.8-y)))
    rad=np.hypot(np.where(x<=0,y,np.where(y>=2.8,x-2.8,np.hypot(x,2.8-y)-2.8)),z)
    return a,rad

def gmsh_mesh(cfg,folder):
    import gmsh as g
    from .unified_mesh import nodes,surface,volume,plugin_layers,observed_layers,det
    h=cfg['bulk'];hs=cfg['surface'];count=cfg['layers'];ratio=cfg['ratio'];first=cfg['height']
    if count and first*sum(ratio**j for j in range(count))>=.5:raise ValueError('Requested layers reach the centre. Reduce the height or count.')
    g.initialize()
    try:
        g.option.setNumber('General.Verbosity',2)
        g.option.setNumber('General.NumThreads',1)
        g.model.add('enayet')
        occ=g.model.occ
        disk=occ.addDisk(0,0,0,.5,.5,zAxis=[1,0,0])
        part=occ.revolve([(2,disk)],0,2.8,0,0,0,1,math.pi/2)
        vol=[e for e in part if e[0]==3]
        v=occ.fuse(vol,[(3,occ.addCylinder(-5,0,0,5,0,0,.5)),(3,occ.addCylinder(2.8,2.8,0,0,15,0,.5))])[0]
        occ.synchronize()
        if len(v)!=1:raise ValueError('Bend fusion failed')
        tags={'wall':[],'inlet':[],'outlet':[]}
        for _,tag in g.model.getBoundary(v,oriented=False):
            x,y,z=occ.getCenterOfMass(2,tag)
            key='inlet' if abs(x+5)<1.e-6 else 'outlet' if abs(y-17.8)<1.e-6 else 'wall'
            tags[key].append(tag)
        meta=dict(volume=v[0][1],faces=[dict(id=str(k),suggested='wall') for k in tags['wall']])
        specs={str(k):dict(enabled=True,first=first,ratio=ratio,layers=count) for k in tags['wall']} if count else {}
        for key,value in [('Algorithm',6),('Algorithm3D',1),('ElementOrder',1),('MeshSizeMax',max(hs,h)),('MeshSizeMin',min(hs,h)),('MeshSizeFromPoints',0),('MeshSizeFromCurvature',0),('MeshSizeExtendFromBoundary',0)]:
            g.option.setNumber('Mesh.'+key,value)
        def size(dim,tag,x,y,z,lc):
            r=math.hypot(z,y if x<=0 else (x-2.8 if y>=2.8 else math.hypot(x,2.8-y)-2.8))
            return h+(hs-h)*max(0.,min(1.,(r-.25)/.25))
        g.model.mesh.setSizeCallback(size)
        g.model.mesh.generate(3)
        plugin_layers(g,meta,specs,cfg['smoothing'])
        X,ix=nodes(g)
        E,parent,counts=volume(g,ix,cfg['cap'])
        if np.any((parent!=4)&(det(X[E])<=0)):raise ValueError('Inverted layer tet. Reduce thickness or increase smoothing.')
        F={k:np.concatenate([surface(g,j,ix) for j in ids]) for k,ids in tags.items()}
        if count and not np.any(parent!=4):raise ValueError('Gmsh did not insert the requested layer.')
        if count:
            layer=E[parent!=4]
            keep=np.zeros(len(X),bool);keep[F['wall']]=1
            fac=layer[keep[layer].sum(1)==3];conn=fac[keep[fac]].reshape(-1,3)
            if set(map(tuple,np.sort(conn,1)))!=set(map(tuple,np.sort(F['wall'],1))):raise ValueError('Incomplete wall layer coverage. Refine or decrease the layer thickness.')
        return X,E,F,dict(gmsh=g.__version__,parent_counts=counts,measured=observed_layers(g,X,ix,specs),mirror_verified=False)
    finally:g.finalize()
