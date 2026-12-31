# SPDX-License-Identifier: GPL-3.0-or-later
"""Turbulent flow in a 500D pipe, SI units."""
import math

import numpy as np

ID = 'turbulent_pipe_500D'
SOURCE = 'Commercial code public data'
D, LENGTH_D, BLOCK_D = .004, 500, 50
L = LENGTH_D * D
RHO, MU, SPEED = 1.225, 1.7894e-5, 50.
NU = MU / RHO
RE = SPEED * D / NU
TARGET = 21744.
SECTORS, AXIAL, GROWTH, YPLUS, CAP = 24, 4, 1.2, 20, 2500000
CONTROLS = dict(outer=5000, outer_tol=1.e-4, global_tol=1.e-3, report=10,
                checkpoint_every=50, vtu=500)


def spec():
    return dict(id=ID, diameter_m=D, length_m=L, length_D=LENGTH_D,
                structured=True, profile='plug', axis=[0.,0.,1.], origin_m=[0.,0.,0.],
                windows_D=[[0,LENGTH_D]] + [[a,a+BLOCK_D] for a in range(0,LENGTH_D,BLOCK_D)],
                reference='smooth Colebrook, Darcy', published_dp_Pa=TARGET, source=SOURCE)


def check_inputs(cfg, speed):
    for key, value, required in [('density', cfg.get('density'), RHO),
                                 ('kinematic viscosity', cfg.get('nu'), NU),
                                 ('plug speed', speed, SPEED)]:
        if value is None or not math.isclose(float(value), required, rel_tol=1.e-10):
            raise ValueError(f'The 500D pipe requires {key} = {required:.12g} in SI units.')


def check_request(req):
    if (req.get('structured') is not True or req.get('source') != 'cylinder'
            or req.get('diameter') != D or req.get('length') != L):
        raise ValueError('The 500D pipe requires the graded, structured 4 mm × 2 m cylinder.')
    if float(req['growth']) <= 1:
        raise ValueError('The 500D pipe requires a wall growth ratio above 1.')


def check_sweep(X, E, faces, req):
    """Check the original structured numbering and connectivity before preparation."""
    from .symmetric_mesh import plan, cross_section
    check_request(req)
    p = plan(req)
    sec, tri, _ = cross_section(D, p)
    nz = p['intervals'][0]
    n = len(sec)
    if (len(X) != n * (nz+1) or len(E) != p['expected_tets']
            or set(faces) != {'inlet','outlet','wall'}):
        raise ValueError('500D pipe mesh differs from the O-grid request.')
    xyz = X.reshape(nz+1,n,3)
    if not (np.all(xyz[:,:,:2] == sec)
            and np.allclose(xyz[:,:,2], np.linspace(0,L,nz+1)[:,None], atol=1.e-13, rtol=0)):
        raise ValueError('The 500D pipe requires the uniform axial sweep of the graded O-grid.')
    a,b,c = tri.T
    block = np.vstack([np.c_[a,b,c,c+n],np.c_[a,b,b+n,c+n],np.c_[a,a+n,b+n,c+n]])
    block.sort(axis=1)
    slabs = E.reshape(nz,len(block),4)
    for start in range(0,nz,32):
        part = slabs[start:start+32]
        offset = np.arange(start,start+len(part))[:,None,None]*n
        if not np.array_equal(np.sort(part,axis=2), block+offset):
            raise ValueError('Unexpected O-grid tetrahedron connectivity.')


def resident_mesh(X,E,groups,cfg):
    """Construct the packaged PERF13 named mesh directly for this three-patch sweep."""
    mesh = dict(X=X, E=E)
    keys = dict(velocity_inlet=('inlet_faces','inlet_patch_'),
                pressure_outlet=('outlet_faces','outlet_patch_'),
                wall_function=('wall_faces','patch_'))
    for name,faces in groups.items():
        typ = cfg['boundaries'][name]['type']
        if typ not in keys or keys[typ][0] in mesh:
            raise ValueError('Use one wall, one velocity inlet and one pressure outlet.')
        field,prefix = keys[typ]
        mesh[field] = mesh[prefix+name] = faces
    if any(field not in mesh for field,_ in keys.values()):
        raise ValueError('Missing 500D pipe boundary.')
    return mesh


def apply_plug(mesh):
    # The wall is weakly imposed. The cap includes its rim nodes.
    v = np.zeros_like(mesh['X'],dtype=float)
    v[:,2] = SPEED
    mesh['initial_velocity'] = v
    inlet = np.zeros_like(v)
    inlet[np.unique(mesh['inlet_faces']),2] = SPEED
    mesh['inlet_velocity'] = inlet


def check_plug(mesh,u):
    v = np.asarray(u)[np.unique(mesh['inlet_faces'])]
    if not np.allclose(v,[0.,0.,SPEED],atol=1.e-5,rtol=1.e-6):
        raise ValueError('The 500D pipe needs the uniform 50 m/s axial inlet, including rim nodes.')


def stations(mesh,p):
    """Area averages of P1 pressure. Every requested station is a complete layer."""
    X = mesh['X']
    f = mesh['inlet_faces']
    last = mesh['outlet_faces']
    n = len(np.unique(f))
    nz = len(X)//n - 1
    if (nz < LENGTH_D or nz % LENGTH_D or len(X) != n*(nz+1)
            or np.min(f) != 0 or np.max(f) != n-1):
        raise ValueError('Invalid 500D pipe sweep. Regenerate the structured mesh.')
    p = np.asarray(p,float).reshape(-1)
    if p.size != len(X) or not np.isfinite(p).all():
        raise ValueError('Invalid nodal pressure.')
    out = {}
    for s in range(0,LENGTH_D+1,BLOCK_D):
        # The two end planes use their own physical faces, including the outlet.
        tri = last if s == LENGTH_D else f + (s*nz//LENGTH_D)*n
        t = X[tri]
        if not np.allclose(t[:,:,2],s*D,atol=1.e-12,rtol=0):
            raise ValueError(f'Missing pressure plane at {s}D.')
        a,b,c = t.transpose(1,0,2)
        weights = .5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
        area = float(weights.sum())
        if area<=0 or (s and not math.isclose(area,out[0]['area_m2'],rel_tol=1.e-9)):
            raise ValueError(f'Inconsistent area at {s}D.')
        mean = float(np.average(p[tri].mean(1),weights=weights))
        out[s] = dict(z_m=s*D,z_D=s,area_m2=area,pressure_Pa=mean,cut_cells=len(tri))
    return out


def complete_report(data):
    total,*blocks = data['sections']
    closure = math.fsum(r['dp_Pa'] for r in blocks) - total['dp_Pa']
    for i,row in enumerate(data['sections']):
        row['scope'] = 'total' if i==0 else 'section'
        row['published_dp_Pa'] = TARGET if i==0 else None
        row['published_error_pct'] = 100*(row['dp_Pa']/TARGET-1) if i==0 else None
    data.update(version=2, total=total, section_sum_minus_total_Pa=closure,
                pressure_note='Area-averaged static pressure on 11 mesh planes. The full drop includes the entrance. Each 50D row is a separate interval.',
                reference_note='Moody uses smooth Colebrook and measured inlet bulk velocity. Commercial code public data provide one full-length target. The first interval includes development.',
                reference_source=SOURCE)


def summary(data):
    t = data['total']
    state = 'converged' if data['converged'] else 'diagnostic, convergence unconfirmed'
    lines = [f"500D pipe   |   {state}   |   iteration {data['checkpoint_step']}",
             f"Re {data['Re']:.2f}   |   Darcy f (Moody) {data['reference_darcy']:.8f}",
             f"0–500D  CFD {t['dp_Pa']:.3f} Pa   |   Moody {t['reference_dp_Pa']:.3f} Pa "
             f"({t['error_pct']:+.3f}%)   |   Commercial code public data {TARGET:.0f} Pa ({t['published_error_pct']:+.3f}%)",
             '    x/D       Δp CFD [Pa]    Moody [Pa]    Error [%]    Darcy f']
    for r in data['sections'][1:]:
        label = f"{r['from_D']}–{r['to_D']}"
        lines.append(f"{label:>9}  {r['dp_Pa']:13.3f}  {r['reference_dp_Pa']:12.3f}  "
                     f"{r['error_pct']:+11.3f}  {r['darcy']:10.7f}")
    return '\n'.join(lines + data['warnings'])
