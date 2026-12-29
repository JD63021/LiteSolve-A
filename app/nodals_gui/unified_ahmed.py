# SPDX-License-Identifier: GPL-3.0-or-later
"""Ahmed 25 degree benchmark. Forces use the direct normal stress plus SST wall shear."""
import csv
from pathlib import Path
import numpy as np
from .ahmed_mesh import BODY,KINDS,L,W,H,G,XMIN,XMAX,YMAX,ZMAX,SPLIT
from .unified_core import positive,write
from .unified_surface import integrate,group_arrays

AHMED_ID='ahmed_body_25'
ARCHIVE=Path(__file__).with_name('ahmed_a8.npz')
REF={'CD':.299,'CL':.345}
SOURCE='Meile et al., CFD Letters 3(1), 2011, Figure 4a'
URL='https://www.akademiabaru.com/doc/CFDLV3_N1_P32_39.pdf'
SPEED=40.
NU=1.5e-5
AREA=W*H

def spec(archived=False):
    return dict(id=AHMED_ID,geometry='Full tunnel, 25° slant, no supports',length_m=L,
                width_m=W,height_m=H,clearance_m=G,frontal_area_m2=AREA,
                mesh_method='archived_A8' if archived else 'gmsh_A5',
                reference=REF.copy(),source=SOURCE,url=URL)

def validate(cfg,b):
    if not isinstance(b,dict) or b!=spec(b.get('mesh_method')=='archived_A8'):
        raise ValueError('Expected the LiteSolve-A Ahmed 25° benchmark')
    if (cfg.get('flow_model'),cfg.get('time_scheme'),cfg.get('wall_sampling'))!=('rans','steady','centroid'):
        raise ValueError('Ahmed comparison requires steady centroid RANS')
    bc=cfg['boundaries']
    kinds={'wall':'wall_function','slip':'slip','inlet':'velocity_inlet','outlet':'pressure_outlet'}
    if {n:v['type'] for n,v in bc.items()}!={n:kinds[k] for n,k in KINDS.items()}:
        raise ValueError('Restore the Ahmed tunnel boundary names and types')
    if float(bc['outlet'].get('pressure_Pa',0))!=0:raise ValueError('Use a zero pressure outlet')
    return positive(bc['inlet']['speed_m_s'],'Inlet speed')

def check_geometry(X,faces):
    eps=2.e-6
    for k,d,x in [('inlet',0,XMIN),('outlet',0,XMAX),('tunnel_roof',2,ZMAX),
                  ('tunnel_side0',1,-YMAX),('tunnel_side1',1,YMAX),('ground',2,0),
                  ('ground_upstream_slip',2,0),('body_underbody',2,G),('body_base',0,0),
                  ('body_roof',2,G+H),('body_side0',1,-W/2),('body_side1',1,W/2)]:
        if np.max(abs(X[faces[k],d]-x))>eps:raise ValueError('Wrong surface for '+k)
    if abs(X[faces['ground'],0].min()-SPLIT)>eps or abs(X[faces['ground_upstream_slip'],0].max()-SPLIT)>eps:
        raise ValueError('Wrong ground slip extent')
    xyz=X[np.concatenate([faces[k] for k in BODY])]
    if not np.allclose([xyz.min((0,1)),xyz.max((0,1))],[[-L,-W/2,G],[0,W/2,G+H]],rtol=0,atol=eps):
        raise ValueError('Unexpected Ahmed body dimensions')

def attach_case(cfg,mesh,b):
    speed=validate(cfg,b)
    X=mesh['X']
    faces=group_arrays(mesh,cfg)
    check_geometry(X,faces)
    inlet=np.unique(mesh['inlet_faces'])
    if not np.allclose(mesh['inlet_velocity'][inlet],[speed,0,0],rtol=1e-6,atol=1e-7):
        raise ValueError('Ahmed inlet must be uniform along +x')
    # A8 preserves the first 52,506 A5 nodes and the original iteration-zero
    # velocity. Remap that seed for a freshly generated volume, never a saved
    # pressure or turbulence solution.
    with np.load(ARCHIVE,allow_pickle=False) as saved:
        old=saved['X']
        u=saved['initial_velocity']
        if b['mesh_method']=='archived_A8':
            if not np.array_equal(X,old) or not np.array_equal(mesh['E'],saved['E']):
                raise ValueError('A8 topology was modified')
            initial=u.copy()
        else:
            from scipy.spatial import cKDTree
            dist,ids=cKDTree(old[:52506]).query(X,k=4)
            w=1/np.maximum(dist,1.e-12)**2
            initial=np.einsum('ij,ijk->ik',w/w.sum(axis=1,keepdims=True),u[ids])
    initial*=speed/SPEED
    initial[inlet]=[speed,0.,0.]
    if not np.isfinite(initial).all():raise ValueError('Nonfinite Ahmed initialization')
    mesh['initial_velocity']=initial
    cfg.update(benchmark_spec=b,pipe50_diagnostics=False)
    return cfg

def compute(mesh,cp,cfg,result):
    b=cfg['benchmark_spec']
    speed=validate(cfg,b)
    rho=positive(cfg['density'],'Density')
    nu=positive(cfg['nu'],'Kinematic viscosity')
    faces=group_arrays(mesh,cfg)
    check_geometry(mesh['X'],faces)
    if not np.allclose(mesh['inlet_velocity'][np.unique(faces['inlet'])],[speed,0,0],rtol=1e-6,atol=1e-7):
        raise ValueError('Inlet field and case reference speed disagree')
    _,groups=integrate(mesh,cp,cfg,faces,{k:k for k in faces},chunk=4096,direct_groups=BODY)
    if {v['name'] for v in groups}!=set(BODY):raise ValueError('Ahmed body force patches incomplete')
    qA=.5*rho*speed**2*AREA
    rows=[]
    for g in groups:
        force=np.asarray(g['direct_force_N'])
        tau=np.asarray(g['model_shear_N'])
        p=np.asarray(g['pressure_force_N'])
        normal=force-tau-p
        row=dict(patch=g['name'],area_m2=g['area_m2'],triangles=g['triangles'],mean_yplus=g['yplus'])
        for key,i in [('CD',0),('CL',2)]:
            row.update({key:float(force[i]/qA),key+'_pressure':float(p[i]/qA),
                        key+'_normal_viscous':float(normal[i]/qA),key+'_shear':float(tau[i]/qA)})
        rows.append(row)
    by_area=lambda k:float(np.average([g[k] for g in groups],weights=[g['area_m2'] for g in groups]))
    comparisons=[]
    for key,target in REF.items():
        total=sum(r[key] for r in rows)
        comparisons.append(dict(coefficient=key,cfd=total,experiment=target,
                                error_pct=100*(total/target-1),force_N=total*qA,
                                **{term:sum(r[key+'_'+term] for r in rows) for term in ('pressure','normal_viscous','shear')}))
    converged=bool(result.get('converged',False))
    warnings=[]
    if not converged:warnings.append('This checkpoint has no confirmed convergence.')
    if not np.isclose(speed,SPEED) or not np.isclose(nu,NU,rtol=1.e-4,atol=0):
        warnings.append('The inlet speed or viscosity differs from the 40 m/s reference setup. Treat the errors as indicative.')
    data=dict(benchmark=b,checkpoint_step=int(cp['it']),converged=converged,reported_centroid_yplus=by_area('yplus'),
              body_yplus_range=[min(g['yplus_min'] for g in groups),max(g['yplus_max'] for g in groups)],
              reference_speed_m_s=speed,density_kg_m3=rho,nu_m2_s=nu,Re_L=speed*L/nu,normalization_N=qA,
              tets=len(cp['E']),comparisons=comparisons,patches=rows,warnings=warnings,
              method='Body only. Direct pressure and viscous normal stress plus modeled centroid wall shear. Drag +x, lift +z.')
    return (data,)

def write_report(folder,data):
    write(folder/'summary.json',data)
    for name,rows in [('drag_lift',data['comparisons']),('body_patches',data['patches'])]:
        with (folder/(name+'.csv')).open('w',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
