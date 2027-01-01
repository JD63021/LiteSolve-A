# SPDX-License-Identifier: GPL-3.0-or-later
"""Area-weighted floor probes for structured or unstructured tetrahedra."""
import csv
import numpy as np
from .step_mesh import H,END,WALLS
from .unified_step import REF,NU,SPEED,validate
from .unified_core import write,positive
from .unified_surface import wall_shear,dot

def _clip(poly,axis,edge,sign):
    if not poly:return []
    prev=poly[-1]
    out=[]
    for v in poly:
        keep=sign*(v[axis]-edge)>=0
        if keep!=(sign*(prev[axis]-edge)>=0):
            f=(edge-prev[axis])/(v[axis]-prev[axis])
            out.append((prev[0]+f*(v[0]-prev[0]),prev[1]+f*(v[1]-prev[1])))
        if keep:out.append(v)
        prev=v
    return out

def _area(poly):
    if len(poly)<3:return 0.
    return abs(sum(p[0]*q[1]-q[0]*p[1] for p,q in zip(poly,poly[1:]+poly[:1])))*.5

def cache_bins(mesh,b):
    # Coordinates are normalized here. Clip each triangle to the midspan band
    # and axial bins so even a coarse unstructured mesh leaves no missing strips.
    count=int(mesh['ve_counts'][0])
    tri=mesh['X'][mesh['ve_faces'][:count]][:,:,[0,2]]/H
    if b['structured']:
        edges=np.unique(tri[:,:,0])
        band=np.min(tri[:,:,1][tri[:,:,1]>1.e-8])
    else:
        edges=np.linspace(0.,END,101)
        band=.125
    if len(edges)<3 or not np.allclose(edges[[0,-1]],[0.,END],atol=1.e-6):
        raise ValueError('Step floor does not cover the reporting range')
    n=len(edges)-1
    if b['structured']:
        bins=np.searchsorted(edges,tri[:,:,0].mean(1))-1
        idx=np.arange(count)
        full=mesh['ve_area'][:count]/H**2
        centre=full*(abs(tri[:,:,1].mean(1))<band)
    else:
        pieces=[]
        start=np.maximum(0,np.searchsorted(edges,tri[:,:,0].min(1),side='right')-1)
        stop=np.minimum(n,np.searchsorted(edges,tri[:,:,0].max(1)))
        for face,poly in enumerate(tri.tolist()):
            for j in range(start[face],stop[face]):
                part=_clip(_clip(poly,0,edges[j],1),0,edges[j+1],-1)
                a=_area(part)
                if a>1e-16:
                    mid=_clip(_clip(part,1,-band,1),1,band,-1)
                    pieces.append((j,face,a,_area(mid)))
        bins,idx,full,centre=map(np.asarray,zip(*pieces))
    for weight,width in ((full,b['width_m']/H),(centre,2*band)):
        areas=np.bincount(bins,weights=weight,minlength=n)
        if not np.allclose(areas,np.diff(edges)*width,rtol=2e-6,atol=1.e-10):
            raise ValueError('Incomplete strip coverage on the step floor')
    mesh.update(ve_x_H=(edges[1:]+edges[:-1])/2,ve_band_H=np.array(band),
                ve_bin=bins.astype(np.int32),ve_face_id=idx.astype(np.int32),
                ve_full=full,ve_centre=centre)

def crossing(x,values):
    """Last negative-to-positive crossing with downstream forward flow."""
    x=np.asarray(x)
    y=np.asarray(values)
    if not np.isfinite(y).all():raise ValueError('Nonfinite floor samples')
    nz=np.flatnonzero(y!=0)
    roots=[]
    for a,b in zip(nz[:-1],nz[1:]):
        if y[a]<0<y[b]:
            if b==a+1:r=x[a]-y[a]*(x[b]-x[a])/(y[b]-y[a])
            else:r=(x[a+1]+x[b-1])*.5
            roots.append(float(r))
    return (roots[-1] if roots and y[-1]>0 else None),roots

def _average(m,values):
    ids=m['ve_face_id']
    bins=m['ve_bin']
    def avg(w):return np.bincount(bins,weights=w*values[ids])/np.bincount(bins,weights=w)
    return avg(m['ve_centre']),avg(m['ve_full'])

def _wall_fields(mesh,X,E,u,nu,sides,br=None,p2=None):
    F=mesh['ve_faces']
    own=mesh['ve_owner']
    n=mesh['ve_normals']
    a=mesh['ve_area']
    count=mesh['ve_counts']
    # Spalding shear is based on the BF3 corrected cell centroid. Sum the
    # contributions of every wall of the owner, including at step corners.
    uniq,inv=np.unique(own,return_inverse=True)
    inv=inv.ravel()
    v=u[E[uniq]].mean(1)
    if p2 is not None:
        from p2p1.fields import Field
        field=Field(p2)
        v=field.centroid(uniq)
    elif br is not None:
        from brp0.fields import vectors,wall_values
        ids,vec=vectors(br)
        v+=(27/64)*vec[ids[uniq]].sum(1)
    else:np.add.at(v,inv,(-20./64.*dot(u[F].sum(1),n))[:,None]*n)
    y=dot(X[F[:,0]]-X[E[own]].mean(1),n)
    if np.any(y<=0):raise ValueError('Nonpositive wall distance')
    # Keep BF3 normal corrections on slip faces, including shared corner tets.
    # Only physical walls have a Spalding shear and a wall y+.
    names=[k for k in WALLS if sides!='slip' or k not in ('left','right')]
    physical=int(sum(count[:len(names)]))
    y=y[:physical]
    shear=wall_shear(v[inv[:physical]],n[:physical],y,nu)
    yp=y*np.sqrt(np.linalg.norm(shear,axis=1))/nu
    if p2 is not None:
        beta,yp,ut=field.wall_values(F[:physical])
        shear=beta[:,None]*(ut-dot(ut,n[:physical])[:,None]*n[:physical])
    elif br is not None:
        beta,yp=wall_values(br,F[:physical])
        ut=u[F[:physical]].mean(1)
        shear=beta[:,None]*(ut-dot(ut,n[:physical])[:,None]*n[:physical])
    if not np.isfinite(yp).all():raise ValueError('Invalid wall state')
    stats=[]
    start=0
    for name,num in zip(names,count):
        s=slice(start,start+num)
        start+=num
        stats.append(dict(wall=name,mean_yplus=float(np.average(yp[s],weights=a[s])),
                          min_yplus=float(yp[s].min()),max_yplus=float(yp[s].max()),
                          centroid_median_mm=float(1000*np.median(y[s])),
                          area_yplus_30_300_pct=float(100*np.average((yp[s]>=30)&(yp[s]<=300),weights=a[s]))))
    floor=slice(0,count[0])
    return shear[floor,0],v[inv[floor],0],(ut[floor,0] if p2 is not None else u[F[floor],0].mean(1)),stats

def compute(mesh,cp,cfg,result):
    b=cfg['benchmark_spec']
    speed=validate(cfg,b)
    nu=positive(cfg['nu'],'Viscosity')
    X,E=mesh['X'],mesh['E']
    if not np.array_equal(X,cp['X']) or not np.array_equal(E,cp['E']):
        raise ValueError('Checkpoint and step mesh differ')
    u=np.asarray(cp['u'],float)
    if u.shape!=X.shape or not np.isfinite(u).all():raise ValueError('Invalid saved velocity')
    side=np.unique(np.vstack([mesh['patch_left'],mesh['patch_right']]))
    side_max=float(np.linalg.norm(u[side],axis=1).max())
    if b['sides']=='zero_velocity' and side_max>1.e-7*speed:
        raise ValueError('Saved velocity is nonzero on a no-slip sidewall. Check the solver adapter.')
    shear,centroid,wall,stats=_wall_fields(mesh,X,E,u,nu,b["sides"],cp if cfg.get("resident_engine")=="brp0" else None,cp if cfg.get("resident_engine")=="p2p1" else None)
    x=mesh['ve_x_H']
    summaries=[]
    curves={'x_H':x.tolist()}
    warnings=[]
    for key,values in [('skin_friction',2*shear/speed**2),('centroid_u',centroid/speed),('wall_u',wall/speed)]:
        mid,span=_average(mesh,values)
        curves[key+'_mid']=mid.tolist()
        curves[key+'_span']=span.tolist()
        def value(r,scale=1.):return r*scale if r is not None else None
        def error(r):return (r/REF-1)*100 if r is not None else None
        rm,mids=crossing(x,mid)
        rs,spans=crossing(x,span)
        summaries.append(dict(method=key,mid_H=rm,mid_mm=value(rm,1000*H),error_pct=error(rm),
                              span_H=rs,span_mm=value(rs,1000*H),span_error_pct=error(rs),
                              all_mid_H=mids,all_span_H=spans))
    first=summaries[0]
    for label,key in [('midspan','mid'),('span average','span')]:
        if first[key+'_H'] is None:warnings.append('No confirmed reverse-to-forward floor shear crossing for '+label+'.')
        elif len(first['all_'+key+'_H'])>1:warnings.append('Multiple crossings for '+label+'. Showing the last. Inspect the curve.')
    if not (np.isclose(speed,SPEED) and np.isclose(nu,NU,atol=0,rtol=1e-4)):
        warnings.append('Speed or viscosity differs from the reference case.')
    if cfg.get('resident_engine')=='perf13' and result.get('residual_audit_ok') is False:
        warnings.append('PERF13 residual checks disagreed. Inspect the checks in result.json.')
    converged=bool(result.get('converged',False))
    if not converged:warnings.append('Convergence has not been confirmed for this checkpoint.')
    data=dict(benchmark=b,converged=converged,checkpoint_step=int(cp['it']),tets=len(E),Re_H=speed*H/nu,
              midspan_half_width_H=float(mesh['ve_band_H']),reference_mm=1000*H*REF,
              reported_centroid_yplus=stats[0]['mean_yplus'],wall_stats=stats,side_max_m_s=side_max,
              estimates=summaries,curves=curves,warnings=warnings)
    return (data,)

def write_report(folder,data):
    write(folder/'summary.json',data)
    for name,rows in [('reattachment',data['estimates']),('wall_yplus',data['wall_stats'])]:
        with (folder/(name+'.csv')).open('w',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    curves=data['curves']
    with (folder/'floor_profiles.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(list(curves))
        out.writerows(zip(*curves.values()))

    if data.get('viewed_history'):
        from .step_comparison import export
        export(folder,data)
