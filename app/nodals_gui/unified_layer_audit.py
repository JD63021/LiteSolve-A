# SPDX-License-Identifier: GPL-3.0-or-later
"""Audit actual parent prism/hex stacks before conformal tet subdivision.

Thickness is centroid-to-centroid separation projected onto the starting
polygon's local normal, not the subsequent tetrahedron centroid distance.
No attempt is made to infer layer stacks from arbitrary tetrahedra/pyramids.
"""
import numpy as np

# Entries are opposing faces. Gmsh linear element node order.
OPPOSITE={6:((0,1,2),(3,4,5)),5:((0,1,2,3),(4,5,6,7),
                                    (0,1,5,4),(3,2,6,7),
                                    (1,2,6,5),(0,3,7,4))}

def key(nodes):return tuple(sorted(map(int,nodes)))

def stats(v):
    if not len(v):return None
    return [float(x) for x in np.quantile(v,[0,.5,1])]

def height(X,a,b):
    x=X[list(a)];y=X[list(b)];n=np.cross(x[1]-x[0],x[2]-x[0])
    if len(x)==4:n+=np.cross(x[2]-x[0],x[3]-x[0])
    mag=float(np.linalg.norm(n))
    if not np.isfinite(mag) or mag<=0:raise ValueError('Degenerate layer parent face')
    h=abs(float((y.mean(0)-x.mean(0))@n/mag))
    if not np.isfinite(h) or h<=0:raise ValueError('Degenerate layer height')
    return h

def measure_columns(X,blocks,patches,requests):
    """Return unweighted polygon-wise layer count and measured thickness stats."""
    # Only build a graph for prism/hex cells, not the (usually larger) tet core.
    sides={};opposite={}
    for k,conn in blocks.items():
        if k not in OPPOSITE:continue
        for c,row in enumerate(conn):
            for j,loc in enumerate(OPPOSITE[k]):
                a=tuple(int(row[i]) for i in loc);b=tuple(int(row[i]) for i in OPPOSITE[k][j^1]);ref=(k,c,j)
                sides.setdefault(key(a),[]).append(ref);opposite[ref]=(a,b)
    report={}
    for tag,polys in patches.items():
        req=requests[tag];counts=[];first=[];total=[];untraced=0;warnings=[]
        for poly in polys:
            start=key(poly);cur=start;prior=None;seen=set();heights=[]
            while True:
                choices=[r for r in sides.get(cur,[]) if r[:2]!=prior]
                if not choices:break
                if len(choices)!=1 or choices[0][:2] in seen:
                    heights=[];break
                ref=choices[0];a,b=opposite[ref];seen.add(ref[:2]);prior=ref[:2]
                heights.append(height(X,a,b));cur=key(b)
                if len(heights)>500:
                    heights=[];break
            if not heights:untraced+=1;continue
            counts.append(len(heights));first.append(heights[0]);total.append(sum(heights))
        n=int(float(req['layers']));target=float(req['first']);ratio=float(req['ratio']);want=target*sum(ratio**j for j in range(n))
        if untraced:warnings.append(f'{untraced}/{len(polys)} surface polygons have no complete traceable prism/hex stack')
        if counts and any(c!=n for c in counts):warnings.append('Some actual layer counts differ from requested count')
        if first and max(abs(np.asarray(first)/target-1))>.05:warnings.append('Some measured first layers differ from requested height by >5%')
        if total and max(abs(np.asarray(total)/want-1))>.05:warnings.append('Some measured total layer thicknesses differ from request by >5%')
        report[tag]=dict(requested_first_height_m=target,requested_layers=n,requested_growth_ratio=ratio,requested_total_thickness_m=want,
                         traced_polygons=len(counts),surface_polygons=len(polys),actual_layer_count_min_median_max=stats(counts),
                         actual_first_height_m_min_median_max=stats(first),actual_total_thickness_m_min_median_max=stats(total),warnings=warnings)
    return report
