# SPDX-License-Identifier: GPL-3.0-or-later
"""Normal inlet traces for the native CPU MPI and GPU RANS engines."""
import numpy as np
from cpu_mpi.benchmark_mesh import named_mesh


def prepare_ports(X,E,groups,cfg,assignments,outward):
    """Convert audited surface groups to the same nodal trace on all engines.

    The unified ports_normal convention sets an inward area-weighted nodal
    normal and then normalizes the integrated P1 flux over each named inlet.
    A wall function leaves the inlet rim free of no-slip constraints.
    """
    if any(b['type'] not in ('wall_function','velocity_inlet','pressure_outlet')
           for b in cfg['boundaries'].values()):
        raise ValueError('Use wall functions, velocity inlets and pressure outlets for custom RANS cases.')
    mesh=named_mesh(X,E,groups,cfg)
    u=np.zeros_like(mesh['X'],dtype=float)
    fixed=np.zeros(len(u),bool)
    load=np.zeros(len(u))
    reports={}
    if np.intersect1d(mesh['inlet_faces'],mesh['outlet_faces']).size:
        raise ValueError('Inlets and outlets must have separate nodes. Check the boundary groups.')
    for name,bc in cfg['boundaries'].items():
        if bc['type']!='velocity_inlet':
            continue
        f=mesh['inlet_patch_'+name]
        # Match group_faces ordering, including disconnected CAD surfaces.
        vectors=np.concatenate([outward[k] for k,v in assignments.items() if v==name])
        area=float(np.linalg.norm(vectors,axis=1).sum())
        nodes=np.unique(f)
        local=np.searchsorted(nodes,f)
        inward=np.zeros((len(nodes),3))
        for j in range(3):
            np.add.at(inward,local[:,j],-vectors)
        mag=np.linalg.norm(inward,axis=1)
        if np.any(mag<=1.e-14*mag.max()):
            raise ValueError(f'Ambiguous normal on {name}. Split this inlet into separate patches.')
        velocity=inward/mag[:,None]
        flux=-np.einsum('ij,ij->',velocity[local].mean(axis=1),vectors)
        if not np.isfinite(flux) or flux<=0:
            raise ValueError('No inward flux on '+name)
        target=area*bc['speed_m_s']
        velocity*=target/flux
        both=fixed[nodes]
        if not np.allclose(u[nodes[both]],velocity[both],rtol=0,atol=1.e-12):
            raise ValueError(f'Conflicting inlet speeds or directions at shared nodes on {name}.')
        u[nodes]=velocity
        fixed[nodes]=True
        # Exact triangle integrals of N_i (u dot -n), including area.
        normal_flux=-np.einsum('fij,fj->fi',u[f],vectors)
        amount=float(normal_flux.sum()/3)
        if not np.isfinite(amount) or not np.isclose(amount,target,rtol=1.e-10,atol=0):
            raise ValueError('Inlet flux normalization failed on '+name)
        np.add.at(load,f.ravel(),((normal_flux.sum(axis=1)[:,None]+normal_flux)/12).ravel())
        reports[name]=dict(area_m2=area,inward_m3_s=amount,bulk_speed_m_s=amount/area)

    scale=float(np.linalg.norm(load))
    if not np.isfinite(scale) or scale<=0 or not np.any(~fixed):
        raise ValueError('Invalid inlet load or no free velocity nodes. Check the boundary groups.')
    cfg.update(case_kind='general_rans',benchmark_continuity_scale=scale)
    mesh['inlet_velocity']=u
    initial=u.copy()
    # A single uniform plug admits a constant seed, including rotated pipes.
    # For different traces, seed only the essential nodes.
    values=u[fixed]
    if np.allclose(values,values[0],atol=1.e-12,rtol=1.e-12):
        initial[~fixed]=values[0]
    mesh['initial_velocity']=initial
    return mesh,reports
