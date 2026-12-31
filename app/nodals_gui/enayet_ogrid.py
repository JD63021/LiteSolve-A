# SPDX-License-Identifier: GPL-3.0-or-later
"""Square-core O-grid swept through the Enayet bend. SI, D = 1 m."""
import math
import numpy as np

DEFAULTS = dict(core=6, box=.38, rings=4, o_up=24, o_bend=36, o_down=60)


def layout(cfg):
    """Check the requested geometry and cap before allocating a mesh."""
    n, nr, up, turn, down = (cfg[k] for k in ('core','rings','o_up','o_bend','o_down'))
    if any(type(k) is not int for k in (n,nr,up,turn,down)):
        raise ValueError('Use integer interval counts.')
    if n < 4 or n % 2 or not 2 <= nr <= 80:
        raise ValueError('Use an even core count of at least 4 and 2–80 rings.')
    if up < 2 or down < 4 or turn < 6 or turn % 6:
        raise ValueError('Use at least 2 inlet and 4 outlet intervals. Bend count must be a multiple of 6.')
    h, box = cfg['height'], cfg['box']
    if not 0 < box < 1/math.sqrt(2) or not 0 < h < .5-box/math.sqrt(2):
        raise ValueError('First wall ring touches the square. Reduce the height or core width.')
    count = (n*n + 4*n*nr)*(up+turn+down)
    if 6*count > cfg['cap']:
        raise ValueError(f'{6*count:,} tets exceed the limit. Reduce the intervals or raise the limit.')
    return n,nr,up,turn,down,count


def _ratios(length, h, layers):
    # The wall ring is exactly h. Fit the remaining geometric series along
    # each line to the square. The corners have shorter lines than the axes.
    lo = np.zeros_like(length)
    hi = np.maximum(1., (length/h)**(1/layers))
    for _ in range(52):
        q = (lo+hi)/2
        total = np.zeros_like(length)
        for _ in range(layers):
            total = q*(1.+total)
        small = h*total < length
        lo,hi = np.where(small,q,lo),np.where(small,hi,q)
    return (lo+hi)/2


def _section(n, nr, box, h):
    # First coordinate is the inward normal to the centreline. Second is z.
    axis = (np.arange(n+1)-n//2)*(box/n)
    core = np.stack(np.meshgrid(axis,axis), axis=-1).reshape(-1,2)
    grid = np.arange(len(core),dtype=np.int32).reshape(n+1,n+1)
    edge = np.concatenate((grid[:-1,-1],grid[-1,:0:-1],grid[:0:-1,0],grid[0,:-1]))
    corners = core[edge]
    j = np.arange(4*n)
    phi = (j-n//2)*(np.pi/(2*n))
    normal = np.column_stack((np.cos(phi),np.sin(phi)))
    normal[np.abs(normal)<1.e-14] = 0.
    inner = (.5-h)*normal
    length = np.linalg.norm(inner-corners,axis=1)
    q = _ratios(length,h,nr-1)
    widths = h*q[None,:]**np.arange(nr)[:,None]
    if np.min(widths) < 1.e-7:
        raise ValueError('Extreme grading. Reduce the first height or number of rings.')
    # From the box to the first circle, then one exactly radial wall cell.
    fraction = np.cumsum(widths[:0:-1],axis=0)/length
    bands = corners + fraction[:,:,None]*(inner-corners)
    bands[-1] = inner
    points = np.vstack((core,bands.reshape(-1,2),.5*normal))
    rings = np.vstack((edge,len(core)+np.arange(4*n*nr,dtype=np.int32).reshape(nr,-1)))
    start = grid[:-1,:-1].ravel()
    square = start[:,None]+np.array([0,1,n+2,n+1],np.int32)
    a,b = rings[:-1],rings[1:]
    blocks = np.stack([a,b,np.roll(b,-1,1),np.roll(a,-1,1)],axis=-1)
    quads = np.vstack((square,blocks.reshape(-1,4)))
    # A unique opposite minimum/maximum on each quad specifies one body
    # diagonal per hex. The same edge always has the same ordering across
    # block interfaces. Ranks are invariant under z reflection.
    ii,jj = np.indices(grid.shape)-n//2
    rank = np.r_[-(abs(ii)+abs(jj)).ravel(),
                 (np.arange(1,nr+1)[:,None]*(n+1) - abs(j%n-n//2)).ravel()]
    zflip = np.r_[grid[::-1].ravel(),rings[1:,(n-j)%(4*n)].ravel()]
    if not np.allclose(points[zflip],points*[1,-1],atol=1.e-12,rtol=0):
        raise ValueError('O-grid reflection failed.')
    # Enforce exact symmetry even at the trigonometric roundoff level.
    points = .5*(points+points[zflip]*[1,-1])
    pos = np.argmin(rank[quads],axis=1)
    quads = np.take_along_axis(quads,(pos[:,None]+np.arange(4))%4,axis=1)
    v = points[quads]
    dv = np.roll(v,-1,axis=1)-v
    dv2 = np.roll(dv,-1,axis=1)
    if np.min(dv[:,:,0]*dv2[:,:,1]-dv[:,:,1]*dv2[:,:,0]) <= 1.e-14:
        raise ValueError('Folded O-grid. Adjust core width, ring count or wall height.')
    return points,quads,rings[-1],rank,zflip,widths,q


def _distances(length, intervals, bend_step):
    # Match the arc step where possible. Cap the stretching at a plateau
    # rather than allowing an extremely long cell at the outlet.
    h = min(bend_step,length/intervals)
    phase = np.minimum(1., 2*np.arange(intervals)/(intervals-1))
    ramp = np.sin(phase*np.pi/2)**2
    d = np.cumsum(h+(length-intervals*h)*ramp/ramp.sum())
    d[-1] = length
    return d


def outlet_grid(turn,down,anchored):
    """Reserve the same two physical stations across the three extents."""
    raw = np.r_[0.,_distances(15.,down,2.8*np.pi/(2*turn))]
    if not anchored:
        return raw[1:],{0:0}
    # Preserve the original grading within each interval. Joining by
    # interval count would produce the wrong physical length.
    i = int(np.clip(np.argmin(abs(raw-3.75)),1,down-2))
    j = int(np.clip(np.argmin(abs(raw-7.5)),i+1,down-1))
    out = np.interp(raw,raw[[0,i,j,down]],[0.,3.75,7.5,15.])
    if np.any(np.diff(out)<=0):raise ValueError('Invalid outlet spacing.')
    return out[1:],{0:0,25:i,50:j}


def _sweep(section,up,turn,down,anchored=False):
    rc = 2.8
    step = rc*np.pi/(2*turn)
    x = -_distances(5.,up,step)[::-1]
    angle = np.linspace(0,np.pi/2,turn+1)
    out,_ = outlet_grid(turn,down,anchored)
    cx = np.r_[x,rc*np.sin(angle),np.full(down,rc)]
    cy = np.r_[np.zeros(up),rc*(1-np.cos(angle)),rc+out]
    ty = np.r_[np.zeros(up),np.sin(angle),np.ones(down)]
    tx = np.r_[np.ones(up),np.cos(angle),np.zeros(down)]
    tx[up+turn] = 0.
    cy[up+turn] = rc
    xyz = np.empty((len(cx),len(section),3))
    xyz[:,:,0] = cx[:,None]-ty[:,None]*section[:,0]
    xyz[:,:,1] = cy[:,None]+tx[:,None]*section[:,0]
    xyz[:,:,2] = section[:,1]
    return xyz.reshape(-1,3)


def ogrid(cfg):
    n,nr,up,turn,down,count = layout(cfg)
    sec,quads,wall,rank,flip,widths,q = _section(n,nr,cfg['box'],cfg['height'])
    ns = len(sec)
    steps = up+turn+down
    xyz = _sweep(sec,up,turn,down,'downstream_pct' in cfg)
    # Each quad is split on vertices 0–2. Extruding its two triangles
    # gives two prisms with three positive tetrahedra each.
    tri = quads[:,[[0,1,2],[0,3,2]]].reshape(-1,3)
    if np.any(np.diff(rank[tri],axis=1)<=0):
        raise ValueError('Incompatible block diagonals.')
    prism = np.column_stack((tri,tri+ns))
    slab = prism[:,[[0,1,2,5],[0,1,5,4],[0,3,4,5]]]
    slab[1::2,:,[0,1]] = slab[1::2,:,[1,0]]
    slab = slab.reshape(-1,4)
    # Every slab is a translate of the same local connectivity in index space.
    def canonical(t):
        a = np.sort(t,axis=1)
        return a[np.lexsort(a.T[::-1])]
    if not np.array_equal(canonical(slab),canonical(flip[slab%ns]+ns*(slab//ns))):
        raise ValueError('Tetrahedral split broke midplane symmetry.')
    shifts = np.arange(steps,dtype=np.int32)*ns
    t = (slab+shifts[:,None,None]).reshape(-1,4)
    for off in range(0,len(t),65536):
        v = xyz[t[off:off+65536]]
        if np.any(np.linalg.det(v[:,1:]-v[:,:1])<=0):
            raise ValueError('Inverted swept element. Refine bend or adjust the O-grid.')
    edges = np.column_stack((wall,np.roll(wall,-1)))
    edges = np.take_along_axis(edges,np.argsort(rank[edges],axis=1),axis=1)
    sides = np.column_stack((edges,edges+ns))[:,[[0,1,3],[0,3,2]]].reshape(-1,3)
    faces = dict(inlet=tri,outlet=tri+ns*steps,wall=(sides+shifts[:,None,None]).reshape(-1,3))
    info = dict(mirror_verified=True,parent_hexes=count,section_quads=len(quads),
                around=4*n,growth_wall_to_core=[float(q.min()),float(q.max())],
                radial_heights_axis_m=widths[:,n//2].tolist(),
                radial_heights_corner_m=widths[:,0].tolist())
    return xyz,t,faces,info,quads


def parent_hexes(quads,ns,steps):
    slab = np.column_stack((quads,quads+ns))
    return (slab+ns*np.arange(steps,dtype=np.int32)[:,None,None]).reshape(-1,8)
