# SPDX-License-Identifier: GPL-3.0-or-later
"""Developed inlet and exact laminar reference for a 50-diameter circular pipe."""
import csv
import numpy as np
from . import unified_benchmark as pipe
from .unified_core import write


def spec(d):
    return dict(pipe.spec(d),id=pipe.LAMINAR_ID,reference='Hagen–Poiseuille',profile_D=25.)


def profile(X,faces,speed,diameter,wall):
    """Project the parabolic trace onto the mesh and preserve its discrete flux."""
    nodes=np.unique(faces)
    r2=np.sum(X[nodes,:2]**2,axis=1)
    v=np.zeros_like(X,dtype=float)
    v[nodes,2]=2*speed*np.maximum(0.,1.-4*r2/diameter**2)
    v[np.intersect1d(nodes,wall)]=0.
    area,q,_,_=pipe.inlet_flux(dict(X=X,inlet_faces=faces),v)
    if not (area>0 and q>0):
        raise ValueError('The inlet needs interior nodes. Refine the pipe cross section.')
    v*=speed*area/q
    return v


def attach(cfg,mesh,b):
    b,speed=pipe.validate_pipe(mesh,cfg,b,laminar=True)
    D=b['diameter_m']
    inlet=next(bc for bc in cfg['boundaries'].values() if bc['type']=='velocity_inlet')
    inlet.update(profile='poiseuille',diameter_m=D,normalize_flux=True)
    v=profile(mesh['X'],mesh['inlet_faces'],speed,D,np.unique(mesh['wall_faces']))
    mesh['inlet_velocity']=v
    mesh['initial_velocity']=v.copy()
    cfg.update(benchmark_spec=b)
    return cfg


def normal_values(X,faces,area,normals,nodes,bc,wall_nodes=()):
    if bc.get('profile')!='poiseuille' or not np.allclose(normals,[0.,0.,-1.],atol=1.e-7):
        raise ValueError('Expected the parabolic pipe inlet at z = 0.')
    return profile(X,faces,bc['speed_m_s'],bc['diameter_m'],wall_nodes)[nodes]


def slice_profile(X,E,uz,D,location):
    """P1 velocity at all distinct edge crossings of an axial station."""
    z=location*D
    dz=X[:,2]-z
    dz[np.abs(dz)<1.e-10*D]=0.
    a=dz[E]
    cut=E[(a.min(1)<=0)&(a.max(1)>0)]
    edges=cut[:,pipe.EDGES].reshape(-1,2)
    i,j=np.unique(np.sort(edges,axis=1),axis=0).T
    mask=(dz[i]>0)!=(dz[j]>0)
    i,j=i[mask],j[mask]
    if not len(i):raise ValueError('Velocity station does not intersect this mesh.')
    t=dz[i]/(dz[i]-dz[j])
    xy=X[i,:2]+t[:,None]*(X[j,:2]-X[i,:2])
    val=uz[i]+t*(uz[j]-uz[i])
    keep=np.unique(np.round(xy/D,12),axis=0,return_index=True)[1]
    r=2*np.linalg.norm(xy[keep],axis=1)/D
    order=np.argsort(r)
    return r[order],val[keep[order]]


def add_profile(data,mesh,cp):
    D=data['benchmark']['diameter_m']
    ub=data['measured_Ub_m_s']
    loc=data['benchmark']['profile_D']
    X=mesh['X']
    u=cp['u']
    F=mesh['inlet_faces']
    nodes=np.unique(F)
    expected=profile(X,F,data['requested_Ub_m_s'],D,np.unique(mesh['wall_faces']))
    if not np.allclose(u[nodes],expected[nodes],rtol=1.e-6,atol=1.e-9*ub):
        raise ValueError('Checkpoint inlet differs from the prescribed parabolic trace. Launch the case from the laminar pipe workspace.')
    r,v=slice_profile(X,mesh['E'],u[:,2],D,loc)
    ref=2*ub*np.maximum(0.,1.-r*r)
    data.pop('estimated_wall_height',None)
    data.update(profile=dict(r_R=r.tolist(),velocity=v.tolist(),reference=ref.tolist()),
                velocity_rms_pct=100*float(np.sqrt(np.mean((v-ref)**2)))/ub,
                reference_note='Hagen–Poiseuille applies to fully developed laminar flow. Darcy f = 64/Re. The bulk speed uses the measured flux and meshed inlet area.',
                pressure_note='Area-weighted P1 section means in Pa. Signed error is 100 × (computed / analytical − 1).')
    if data['Re']>=2300:
        data['warnings'].append('Re ≥ 2300. A real pipe may transition. The analytical comparison assumes laminar flow.')


def compute(mesh,cp,cfg,result=None):
    return pipe.compute(mesh,cp,cfg,result,laminar=True)


def write_report(folder,data):
    write(folder/'summary.json',data)
    for key in ('sections','stations'):
        rows=data[key]
        with (folder/(key+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with (folder/'profile_25D.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['r_R','u_z_m_s','reference_m_s'])
        p=data['profile']
        w.writerows(zip(p['r_R'],p['velocity'],p['reference']))
