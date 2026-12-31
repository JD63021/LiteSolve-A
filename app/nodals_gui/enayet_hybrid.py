# SPDX-License-Identifier: GPL-3.0-or-later
"""Constrained Delaunay replacement inside a frozen O-grid bend."""
import math
import numpy as np
from .enayet_ogrid import ogrid, layout, outlet_grid
from .unified_core import LOCAL

DEFAULTS=dict(bend_h=.060,join_h=.100,blend=.60,radial_blend=.08,keep_box=True)


def extension(cfg):
    pct=cfg.get('downstream_pct',0)
    if type(pct) is not int or pct not in (0,25,50):
        raise ValueError('Select 0%, 25% or 50% of the 15D outlet.')
    _,indices=outlet_grid(cfg['o_bend'],cfg['o_down'],'downstream_pct' in cfg)
    return indices[pct],15.*pct/100.


def sizes(cfg):
    n,nr,up,turn,down,parent=layout(cfg)
    h,join,blend,radial=(cfg[k] for k in ('bend_h','join_h','blend','radial_blend'))
    if not (0<h<=join<1 and 0<blend<=2.8*math.pi/4 and 0<radial<.5):
        raise ValueError('Use 0 < bend h ≤ interface h < 1 m, end grading ≤ 2.199 m and radial grading < 0.5 m.')
    if type(cfg['keep_box']) is not bool:
        raise ValueError('Select whether to keep the square core.')
    extra,_=extension(cfg)
    kept=6*(parent-(turn+extra)*(4*n*(nr-1)+(0 if cfg['keep_box'] else n*n)))
    if h<1.e-6:
        raise ValueError('Bend size is below the geometric resolution for this metre-scale model.')
    return kept


def _skin(E):
    """Oriented exterior triangles of one positive tet submesh."""
    f=E[:,LOCAL].reshape(-1,3)
    key=np.sort(f,axis=1)
    order=np.lexsort(key.T[::-1])
    key=key[order]
    same=(key[:-1]==key[1:]).all(1)
    if np.any(same[:-1]&same[1:]):
        raise ValueError('Nonmanifold Delaunay interface')
    return f[order[~(np.r_[False,same]|np.r_[same,False])]]


def _delaunay(boundary,tri,cfg):
    import gmsh as g
    model=g.model
    mesh=model.mesh
    h,join,blend,radial=(cfg[k] for k in ('bend_h','join_h','blend','radial_blend'))
    box=cfg['box']/2
    r=.5-cfg['height']
    lock=cfg['keep_box']
    _,out_length=extension(cfg)
    arc=2.8*math.pi/2
    def size(dim,tag,x,y,z,lc):
        # One continuous size field. There is no interface at the elbow exit
        # when the refined volume extends into the outlet.
        if y<=2.8:
            station=2.8*math.atan2(x,2.8-y)
            a=2.8-math.hypot(x,2.8-y)
        else:
            station=arc+(y-2.8)
            a=2.8-x
        s=min(station,arc+out_length-station)
        d=r-math.hypot(a,z)
        if lock:
            d=min(d,math.hypot(max(abs(a)-box,0.),max(abs(z)-box,0.)))
        t=max(0.,min(1.,s/blend,d/radial))
        return join+(h-join)*t*t*(3.-2.*t)
    g.initialize()
    try:
        for name,val in [('General.Verbosity',3),('General.NumThreads',1),('Mesh.Algorithm3D',1),
                         ('Mesh.MeshOnlyEmpty',1),('Mesh.MeshSizeExtendFromBoundary',0),
                         ('Mesh.MeshSizeFromPoints',0),('Mesh.MeshSizeFromCurvature',0),
                         ('Mesh.Optimize',1),('Mesh.ElementOrder',1),
                         ('Mesh.MeshSizeMin',h),('Mesh.MeshSizeMax',join)]:
            g.option.setNumber(name,val)
        model.add('EnayetDelaunay')
        surf=model.addDiscreteEntity(2)
        mesh.addNodes(2,surf,np.arange(1,len(boundary)+1),boundary.ravel())
        mesh.addElementsByType(surf,2,[],(tri+1).ravel())
        loop=model.geo.addSurfaceLoop([surf])
        vol=model.geo.addVolume([loop])
        model.geo.synchronize()
        mesh.setSizeCallback(size)
        mesh.generate(3)
        print("Optimizing Delaunay tetrahedra with fixed boundary triangles",flush=True)
        # Some Gmsh builds ship without Netgen. Both paths keep the same skin.
        options=g.option.getString('General.BuildOptions').lower().split()
        optimizer='Netgen' if 'netgen' in options else 'Relocate3D'
        print('Gmsh optimizer',optimizer,flush=True)
        mesh.optimize(optimizer,force=True,niter=3)
        tags,xyz,_=mesh.getNodes()
        xyz=np.asarray(xyz).reshape(-1,3)
        kinds,_,cells=mesh.getElements(3,vol)
        if list(kinds)!=[4] or not len(cells[0]):
            raise ValueError('Gmsh did not generate a linear tetrahedral bend.')
        tags=np.asarray(tags)
        idx=np.argsort(tags)
        E=idx[np.searchsorted(tags[idx],cells[0])].reshape(-1,4).astype(np.int32)
        version=g.__version__
    finally:
        g.finalize()
    return xyz,E,version,optimizer


def hybrid(cfg):
    kept=sizes(cfg)
    X,E,F,info,Q=ogrid(cfg)
    n,nr,up,turn,down,_=layout(cfg)
    # O-grid ordering is axial slab, quad, then six tetrahedra.
    remove=np.zeros((up+turn+down,len(Q)),bool)
    first=n*n if cfg['keep_box'] else 0
    extra,out_length=extension(cfg)
    remove[up:up+turn+extra,first:-4*n]=True
    remove=np.repeat(remove.ravel(),6)
    old=E[remove]
    skin=_skin(old)
    if len(E)-len(old)!=kept:raise ValueError('O-grid indexing changed')
    bound,local=np.unique(skin.ravel(),return_inverse=True)
    local=local.reshape(-1,3)
    ref=X[bound]
    # Rough resource estimate for the fully refined portion only. The
    # actual cell limit is checked independently after meshing.
    thin=.5-cfg['height']-cfg['radial_blend']
    area=max(0.,math.pi*max(0.,thin)**2-((cfg['box']+2*cfg['radial_blend'])**2 if cfg['keep_box'] else 0.))
    fine_volume=area*max(0.,2.8*math.pi/2+out_length-2*cfg['blend'])
    if fine_volume/cfg['bend_h']**3>cfg['cap']:
        raise ValueError('Estimated fine region alone exceeds the cell cap. Increase bend h or the cap.')
    if abs(ref[:,1].max()-(2.8+out_length))>1.e-10:
        raise ValueError('Delaunay end plane differs from the selected distance.')
    xyz,new,version,optimizer=_delaunay(ref,local,cfg)
    if kept+len(new)>cfg['cap']:
        raise ValueError(f"{kept+len(new):,} tets exceed the limit. Increase bend h or raise the cap.")
    from scipy.spatial import cKDTree
    dist,where=cKDTree(xyz).query(ref)
    if np.max(dist)>1.e-11 or len(np.unique(where))!=len(bound):
        raise ValueError('Gmsh moved an interface node.')
    inv=np.full(len(xyz),-1,dtype=np.int32)
    inv[where]=bound
    sub=inv[_skin(new)]
    if not np.array_equal(np.sort(sub,axis=1)[np.lexsort(np.sort(sub,axis=1).T[::-1])],np.sort(skin,axis=1)):
        raise ValueError('Changed Delaunay interface triangles')
    # Use the original vertices everywhere on the seam. Compact away only
    # vertices that were strictly internal to the removed submesh.
    fixed=E[~remove]
    used=np.zeros(len(X),bool)
    used[fixed]=True
    if not used[bound].all():
        raise ValueError('Interface is missing an O-grid neighbour.')
    renum=np.full(len(X),-1,dtype=np.int32)
    renum[used]=np.arange(used.sum(),dtype=np.int32)
    free=inv<0
    inv[~free]=renum[inv[~free]]
    inv[free]=used.sum()+np.arange(free.sum(),dtype=np.int32)
    P=np.vstack((X[used],xyz[free]))
    new=inv[new]
    if P[new,1].max()>2.8+out_length+1.e-10 or P[new,0].min()<-1.e-10:
        raise ValueError('Delaunay cells extend outside the selected region.')
    def volumes(points,cells):
        return np.linalg.det(points[cells[:,1:]]-points[cells[:,:1]])/6
    original=volumes(X,old).sum()
    v=volumes(P,new)
    if not (v>0).all() or not np.isclose(original,v.sum(),rtol=1.e-10,atol=1.e-13):
        raise ValueError('Invalid Delaunay volume or orientation. Adjust bend spacing.')
    T=np.vstack((renum[fixed],new))
    faces={k:renum[f] for k,f in F.items()}
    if not all(np.array_equal(P[faces[k]],X[f]) for k,f in F.items()):
        raise ValueError('Exterior patch changed in hybrid mesh.')
    info.pop('parent_hexes')
    info.update(downstream_pct=cfg.get('downstream_pct',0),downstream_D=out_length,
        downstream_slabs=extra,structured_tail_D=15.-out_length,refined_volume_m3=float(original),
        mirror_verified=False,gmsh=version,optimizer=optimizer,interface_verified=True,
        interface_triangles=len(skin),unchanged_wall=True,structured_tets=kept,
        delaunay_tets=len(new),removed_tets=len(old),bend_volume_m3=float(volumes(X,old[:6*turn*(len(Q)-4*n-first)]).sum()),
        bend_mesh='annulus' if cfg['keep_box'] else 'full interior',
        volume_relative_error=float(abs(v.sum()/original-1)))
    print(f"Hybrid · bend + {out_length:g}D · {kept:,} structured + {len(new):,} Delaunay tets · {len(skin):,} matching interface triangles",flush=True)
    return P,T,faces,info


def _cut(ax,X,E,kept,dist,uv,select):
    from matplotlib.collections import LineCollection
    ids=np.flatnonzero(select & (dist[E].min(1)<=1.e-10) & (dist[E].max(1)>=-1.e-10))
    lines=[[],[]]
    for k in ids:
        v=uv[E[k]]
        d=dist[E[k]]
        p=list(v[np.abs(d)<1.e-10])
        for i,j in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)):
            if min(d[i],d[j]) < -1.e-10 and max(d[i],d[j]) > 1.e-10:
                p.append((d[i]*v[j]-d[j]*v[i])/(d[i]-d[j]))
        if len(p)<2:continue
        p=np.asarray(p)
        y,z=(p-p.mean(0)).T
        p=p[np.argsort(np.arctan2(z,y))]
        lines[int(k>=kept)].append(np.vstack([p,p[0]]))
    for seg,col in zip(lines,('#255976','#b96825')):
        ax.add_collection(LineCollection(seg,colors=col,linewidths=.46))
    ax.set_aspect('equal')
    ax.set_axis_off()


def preview_hybrid(folder,X,E,kept,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,(bend,cut)=plt.subplots(1,2,figsize=(12,8.1),gridspec_kw={'width_ratios':(1.18,1)})
    fig.subplots_adjust(left=.02,right=.98,bottom=.335,top=.925,wspace=.04)
    sel=(X[E,0].max(1)>-.55)&(X[E,1].min(1)<3.35)
    _cut(bend,X,E,kept,X[:,2],X[:,:2],sel)
    bend.set(xlim=(-.55,3.36),ylim=(-.56,3.35))
    t=math.radians(75)
    center=np.array([2.8*math.sin(t),2.8*(1-math.cos(t)),0.])
    inward=np.array([-math.sin(t),math.cos(t),0.])
    branch=np.stack([center-.52*inward,center+.52*inward])
    bend.plot(*branch[:,:2].T,color='#96255f',lw=2.2)
    bend.set_title('Bend midplane',fontsize=14,weight='bold')
    uv=np.column_stack(((X-center)@inward,X[:,2]))
    _cut(cut,X,E,kept,(X-center)@np.array([math.cos(t),math.sin(t),0.]),uv,np.ones(len(E),bool))
    cut.set(xlim=(-.52,.52),ylim=(-.52,.52))
    cut.set_title('75° section  ·  outer wall on left',fontsize=14,weight='bold')
    _,reach=extension(cfg)
    # Longitudinal midplane, all 15D measured from the bend exit.
    strip=fig.add_axes([.042,.09,.916,.142])
    outlet_uv=np.column_stack((X[:,1]-2.8,X[:,0]-2.8))
    _cut(strip,X,E,kept,X[:,2],outlet_uv,X[E,1].max(1)>2.8)
    strip.set(xlim=(0,15),ylim=(-.6,.6))
    strip.set_title(f'Outlet midplane   /   Delaunay extends {reach:g}D downstream   ·   {15-reach:g}D fully structured',fontsize=12,weight='bold',pad=10)
    for pos in (0,3.75,7.5,15):
        active=pos==reach
        strip.plot([pos,pos],[-.55,.55],color='#96255f' if active else '#6b7a83',lw=1.6 if active else .8,ls='-' if active else '--',clip_on=False)
        strip.text(pos,-.7,f'{pos:g}D',ha='center',va='top',size=10,color='#96255f' if active else '#425465')
    fig.legend(handles=[Line2D([],[],c=c,lw=2.5,label=l) for c,l in [
        ('#255976',f'O-grid  ·  {kept:,} tets'),('#b96825',f"Delaunay  ·  {len(E)-kept:,} tets  ·  target h = {cfg['bend_h']:g} m"),
        ('#96255f','75° profile plane')]],loc='lower center',ncol=3,frameon=False,fontsize=11)
    fig.savefig(folder/'mesh.png',dpi=160)
    plt.close(fig)
