# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert the GUI's audited tetrahedra and named triangles to MPI input."""
import numpy as np


def named_mesh(X, E, groups, cfg):
    # Compact unused CAD vertices but preserve element and used-node ordering.
    used=np.unique(E)
    mesh=dict(X=X[used], E=np.searchsorted(used,E).astype(np.int32))
    parts={'velocity_inlet':[], 'pressure_outlet':[], 'wall_function':[], 'slip':[]}
    for name,group in groups.items():
        kind=cfg['boundaries'][name]['type']
        prefix={'velocity_inlet':'inlet_patch_', 'pressure_outlet':'outlet_patch_'}.get(kind,'patch_')
        tri=np.searchsorted(used,group).astype(np.int32)
        mesh[prefix+name]=tri
        parts[kind].append(tri)
    mesh['inlet_faces']=np.concatenate(parts['velocity_inlet'])
    mesh['outlet_faces']=np.concatenate(parts['pressure_outlet'])
    physical=np.concatenate(parts['wall_function'])
    mesh['traction_faces']=mesh['turbulence_wall_faces']=physical
    mesh['wall_faces']=np.concatenate([physical,*parts['slip']]) if parts['slip'] else physical
    return mesh


def build_mesh(X, E, groups, cfg, spec):
    from nodals_gui.unified_benchmark import BENCHMARKS, PIPE_ID
    if spec.get('id') not in BENCHMARKS:
        raise ValueError("CPU MPI SIMPLE requires a supported RANS benchmark")
    kinds=[bc['type'] for bc in cfg['boundaries'].values()]
    if kinds.count('velocity_inlet')!=1 or kinds.count('pressure_outlet')!=1:
        raise ValueError("The selected benchmark needs one inlet and one outlet")
    mesh=named_mesh(X,E,groups,cfg)
    # These benchmarks have planar inlet caps. The 50D pipe points along +z,
    # and all five other benchmarks start along +x. attach_case validates the
    # cap geometry and installs the developed bend traces, step profile and A8 seed.
    inlet=next(b for b in cfg['boundaries'].values() if b['type']=='velocity_inlet')
    u=np.zeros_like(mesh['X'],dtype=float)
    u[:,2 if spec['id']==PIPE_ID else 0]=inlet['speed_m_s']
    mesh['initial_velocity']=u
    trace=np.zeros_like(u)
    nodes=np.unique(mesh['inlet_faces'])
    trace[nodes]=u[nodes]
    mesh['inlet_velocity']=trace
    return mesh
