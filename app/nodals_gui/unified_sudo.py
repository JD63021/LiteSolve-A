# SPDX-License-Identifier: GPL-3.0-or-later
"""Circular Sudo elbow, SI units, with a discrete flux-normalized inlet."""
import math
import numpy as np
from .unified_core import positive

SUDO_ID = 'sudo_circular_90'
D = 0.104
RC = 2 * D
UB = 8.7
NU = 1.508e-5
UP = 5 * D
DOWN = 15 * D
PROFILE = 'sudo_radial_one_seventh'


def spec():
    return dict(id=SUDO_ID, diameter_m=D, bend_radius_m=RC, angle_deg=90,
                upstream_m=UP, downstream_m=DOWN, length_m=UP + math.pi*RC/2 + DOWN,
                inlet_center_m=[-UP, 0., 0.], exit_center_m=[RC, RC, 0.],
                inlet_profile=PROFILE, reference_Re=60000, reference_Ub_m_s=UB)


def add_solid(occ):
    """Extrude the inlet and outlet from the exact circular ends of a quarter torus."""
    disk = occ.addDisk(0, 0, 0, D/2, D/2, zAxis=[1, 0, 0], xAxis=[0, -1, 0])
    bend = occ.revolve([(2, disk)], 0, RC, 0, 0, 0, 1, math.pi/2)
    feed = occ.extrude([(2, disk)], -UP, 0, 0)
    tail = occ.extrude([bend[0]], 0, DOWN, 0)
    occ.fuse([bend[1]], [feed[1], tail[1]])


def face_name(kind, center):
    if kind == 'Plane':
        if np.allclose(center, [-UP,0,0], atol=1e-8):
            return 'inlet', 'inlet'
        if np.allclose(center, [RC,RC+DOWN,0], atol=1e-8):
            return 'outlet', 'outlet'
        raise ValueError('Unexpected plane on bend')
    section = 'upstream' if center[0] < 0 else ('downstream' if center[1] > RC else 'bend')
    return 'wall_' + section, 'wall'


def sizing_fields(meta, local):
    # The closest centreline point belongs to one of two lines or the quarter circle.
    # A shared analytic field is valid only when all three walls have the same h.
    walls = [f['id'] for f in meta['faces'] if f['suggested'] == 'wall']
    expr = {}
    if len({float(local.get(w, 0)) for w in walls}) == 1:
        r = f'(sqrt(Max(x,0)^2+Max({RC}-y,0)^2)-{RC})'
        dist = f'sqrt((sqrt({r}^2+z*z)-{D/2})^2)'
        expr.update(dict.fromkeys(walls,dist))
    for face in meta['faces']:
        if face['suggested'] == 'inlet':
            expr[face['id']] = f'sqrt((x+{UP})^2)'
        if face['suggested'] == 'outlet':
            expr[face['id']] = f'sqrt((y-{RC+DOWN})^2)'
    return expr


def validate(cfg, mesh, requested):
    if requested != spec():
        raise ValueError('Expected the 104 mm Sudo 90° bend with 5D and 15D straight legs')
    if (cfg['flow_model'], cfg.get('time_scheme','steady'), cfg['wall_sampling']) != ('rans','steady','centroid'):
        raise ValueError('Select steady centroid RANS for the Sudo bend')
    bc = list(cfg['boundaries'].values())
    ins = [b for b in bc if b['type']=='velocity_inlet']
    outs = [b for b in bc if b['type']=='pressure_outlet']
    if len(ins)!=1 or len(outs)!=1 or len(bc)<3 or sum(b['type']=='wall_function' for b in bc)!=len(bc)-2:
        raise ValueError('Assign one inlet, one outlet and physical walls')
    if float(outs[0].get('pressure_Pa',0)) != 0:
        raise ValueError('Use zero outlet traction for the Sudo case')
    X = np.asarray(mesh['X'])
    if X.ndim!=2 or X.shape[1]!=3 or not np.all(np.isfinite(X)):
        raise ValueError('Invalid Sudo mesh coordinates')
    for key,axis,end in (('inlet_faces',0,-UP),('outlet_faces',1,RC+DOWN)):
        faces = mesh[key]
        if not len(faces) or np.max(abs(X[faces,axis]-end)) > 1.e-6*D:
            raise ValueError('Sudo cap assignment mismatch for '+key)
    x,y,z = X[np.unique(mesh['wall_faces'])].T
    radial = np.hypot(np.hypot(np.maximum(x,0), np.maximum(RC-y,0))-RC,z)
    if not len(x) or np.max(abs(radial-D/2)) > 2.e-5*D:
        raise ValueError('Sudo walls must cover only the curved and straight pipe surfaces')
    return ins[0]


def inlet(mesh, speed):
    X = mesh['X']
    F = mesh['inlet_faces']
    nodes, ix = np.unique(F, return_inverse=True)
    tri = X[F]
    area = .5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    r = np.linalg.norm(X[nodes,1:],axis=1)
    shape = np.maximum(0.,1.-2.*r/D)**(1./7.)
    shape[r >= D/2-1.e-10*D] = 0.
    mean = np.average(shape[ix.reshape(F.shape)].mean(1),weights=area)
    if not mean>0 or abs(area.sum()/(math.pi*D**2/4)-1)>.08:
        raise ValueError('Check circular inlet coverage or refine the inlet mesh')
    u = np.zeros_like(X, dtype=float)
    u[nodes,0] = shape*(speed/mean)
    return u, area


def attach_case(cfg, mesh, requested):
    bc = validate(cfg,mesh,requested)
    speed = positive(bc['speed_m_s'],'Bulk speed')
    from .unified_benchmark import smooth_darcy
    smooth_darcy(speed*D/positive(cfg['nu'],'Viscosity'))
    # The resident engine consumes the mesh trace. Assembled engines rebuild it
    # from their patch descriptor, so require the optional Python adapter there.
    if cfg.get('resident_engine') not in ('perf10','perf13','mpi','brp0','p2p1'):
        from unified import ports_normal
        if not getattr(ports_normal,'SUDO_PROFILE',False):
            raise ValueError('Select resident SIMPLE or enable the assembled inlet with tools/enable_sudo_assembled.py')
    bc.update(profile=PROFILE, radius_m=D/2, normalize_flux=True)
    u, area = inlet(mesh,speed)
    mesh['inlet_velocity'] = u
    # Tangential initial guess through both straights and the bend, with the
    # actual first trace at the inlet. The solver continues with mesh startup.
    x,y,z = mesh['X'].T
    phi = np.arctan2(np.maximum(x,0),np.maximum(RC-y,0))
    radius = np.hypot(np.hypot(np.maximum(x,0),np.maximum(RC-y,0))-RC,z)
    peak = u[:,0].max()
    initial = np.c_[np.cos(phi),np.sin(phi),np.zeros_like(phi)]
    initial *= (peak*np.maximum(0,1-radius/(D/2))**(1/7))[:,None]
    initial[np.unique(mesh['wall_faces'])] = 0.
    ids = np.unique(mesh['inlet_faces'])
    initial[ids] = u[ids]
    mesh['initial_velocity'] = initial
    cfg['benchmark_spec'] = requested
    print('SUDO_INLET 1/7 power, bulk m/s',speed,'flow m3/s',speed*area.sum(),'peak m/s',peak,flush=True)
    return cfg
