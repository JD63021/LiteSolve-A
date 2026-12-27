# SPDX-License-Identifier: GPL-3.0-only
"""Exact exterior end-cap comparison; no interpolation onto a different mesh."""
import numpy as np
from .adaptive_view_data import load_result
from .vtk_data import scalar_names


def read_endcaps(path, density):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    full, outer = load_result(path, density)
    xyz = vtk_to_numpy(outer.GetPoints().GetData())
    faces = vtk_to_numpy(outer.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    lo, hi = full.GetBounds()[4:6]
    # The pipe axis is Z. Test all vertices, never centroid or a near-plane slice.
    tol = max(1e-12, 1e-9 * (hi - lo))
    result = {}
    for name, plane in [('Inlet', lo), ('Outlet', hi)]:
        selected = faces[np.all(np.abs(xyz[faces, 2] - plane) <= tol, axis=1)]
        if not len(selected):
            raise ValueError('No exterior triangles on ' + name)
        used, inverse = np.unique(selected, return_inverse=True)
        xy = xyz[used, :2].copy()
        tri = inverse.reshape(-1, 3)
        area2 = ((xy[tri[:,1],0]-xy[tri[:,0],0])*(xy[tri[:,2],1]-xy[tri[:,0],1])-(xy[tri[:,1],1]-xy[tri[:,0],1])*(xy[tri[:,2],0]-xy[tri[:,0],0]))
        if np.any(area2 == 0):raise ValueError('Degenerate end-cap face')
        tri[area2 < 0] = tri[area2 < 0][:, [0,2,1]]
        fields = {key: vtk_to_numpy(outer.GetPointData().GetArray(key))[used].copy() for key in scalar_names(outer)}
        result[name] = dict(xy=xy, triangles=tri, fields=fields, z=plane, area=float(np.abs(area2).sum()/2))
    return result


def draw_comparison(fig, entries, end='Outlet', field='speed_m_s', edges=True):
    """One actual triangulated boundary per pane; common limits and field scale."""
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    fig.clear()
    fig.set_layout_engine(None)
    if not entries:return
    caps = [e['caps'][end] for e in entries]
    n = len(caps); cols = min(n, 3); nr = (n+cols-1)//cols
    axes = fig.subplots(nr, cols, squeeze=False).ravel()
    fig.subplots_adjust(left=.035,right=.98,bottom=.12,top=.80 if nr==1 else .84,wspace=.08,hspace=.50)
    xy = np.concatenate([c['xy'] for c in caps]); lower=xy.min(axis=0); upper=xy.max(axis=0)
    center=(lower+upper)/2; radius=max(upper-lower)*.55
    norm=None
    if field != 'Mesh only':
        v=np.concatenate([c['fields'][field] for c in caps]); finite=v[np.isfinite(v)]
        if not len(finite):raise ValueError('No finite values for '+field)
        lo,hi=float(finite.min()),float(finite.max());delta=max(abs(lo)*1e-8,1e-12)
        norm=Normalize(lo if hi>lo else lo-delta, hi if hi>lo else hi+delta)
    for ax,e,c in zip(axes,entries,caps):
        x,y=c['xy'].T;t=c['triangles']
        if norm is not None:
            values=c['fields'][field]; valid=np.all(np.isfinite(values[t]),axis=1)
            if np.any(valid):ax.tripcolor(x,y,t[valid],np.where(np.isfinite(values),values,0),shading='gouraud',cmap='viridis',norm=norm)
        if edges or norm is None:
            segments=c['xy'][t[:,[0,1,2,0]]]
            ax.add_collection(LineCollection(segments,colors='#253041' if norm is None else '#111827',linewidths=.6,alpha=.9 if norm is None else .7))
        ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
        r=e['row'];ax.set_title(f"{r['cycle']}  |  {r['tets']:,} tets\n{len(t):,} cap triangles · y+ {r['yplus']:.2f}",fontsize=12)
    for ax in axes[n:]:ax.set_visible(False)
    if norm is not None:fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=list(axes[:n]),orientation='horizontal',shrink=.75,pad=.05,label=field)
    fig.suptitle(end+' cross-section — same geometric scale'+(' and color scale' if norm else ''),fontsize=14,y=.98)
