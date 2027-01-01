# SPDX-License-Identifier: GPL-3.0-or-later
"""Wide and reduced-span, isothermal Vogel–Eaton step in SI units."""
import numpy as np
from .step_mesh import H,WIDTH,END,UP,KINDS,WALLS,D,STEP_ID,STEP_IDS,SLIP_ID,step_width
from .unified_core import positive
from .unified_surface import topology,group_arrays

SPEED=11.3
SLIP_SETTINGS=dict(outer=10000,outer_tol=1.e-4,global_tol=1.e-4,relax=.5,report=10,vtu=500,checkpoint_every=100)
NU=H*SPEED/28000
REF=20./3.
SOURCE='Vogel & Eaton, Journal of Heat Transfer 107 (1985), 922–929. Table 2 and p. 925.'
URL='https://cfd.spb.ru/agarbaruk/doc/1985_Vogel-Eaton_Combined-heat-transfer-and-fluid-dynamic-measurements-downstream-of-a-backward-facing-step.pdf'
# Previous VE_Wide_BF3 inlet.py fit to lower boundary layer integral moments.
FIT=np.array([.366981041145,.689429866935,.759088752797,.805402228190,.842855608079,
              .875339414490,.904075004163,.929280065866,.950778313836,.967444135137,
              .99,1.,1.,1.,1.,1.,1.])
# Spatial means of the k and reciprocal omega estimates used by the earlier case.
K_IN=.11868616196639553
OMEGA_IN=1/.020603875908861466
CF={'floor':.0024,'reverse':.0011,'other':.00312}

def spec(structured,sides,profile,kind=STEP_ID):
    if kind==SLIP_ID and sides!='slip':
        raise ValueError('The 3H step requires two slip sides')
    if sides not in ('zero_velocity','wall_function','slip') or profile not in ('plug','fitted'):
        raise ValueError('Invalid step sidewall or inlet condition')
    return dict(id=kind,height_m=H,width_m=step_width(kind),upstream_H=UP,downstream_H=END,
                expansion_ratio=1.25,reference_H=REF,structured=bool(structured),
                sides=sides,profile=profile,source=SOURCE,url=URL)

def guidance(U,nu,target):
    U=positive(U,'Inlet reference speed')
    nu=positive(nu,'Kinematic viscosity')
    target=positive(target,'Target y⁺')
    out={}
    for name,cf in CF.items():
        ut=U*np.sqrt(cf/2)
        y=target*nu/ut
        out[name]=dict(ut=float(ut),centroid=float(y),first=float(4*y))
    return out

def validate(cfg,b):
    if not isinstance(b,dict) or b!=spec(b.get('structured'),b.get('sides'),b.get('profile'),b.get('id')):
        raise ValueError('Invalid Vogel–Eaton benchmark')
    if cfg.get('resident_engine') not in ('perf10','perf13','mpi','brp0','p2p1') or (cfg.get('wall_normal'),cfg.get('wall_sampling'),
        cfg.get('time_scheme'),cfg.get('flow_model'))!=('bf3','centroid','steady','rans'):
        raise ValueError('The step uses steady BF3 centroid RANS')
    bc=cfg['boundaries']
    kinds=dict(dict.fromkeys(WALLS,'wall_function'),inlet='velocity_inlet',outlet='pressure_outlet')
    if b['sides']=='slip':kinds.update(left='slip',right='slip')
    if {n:v['type'] for n,v in bc.items()}!=kinds:
        raise ValueError('Step patches or types changed')
    if float(bc['outlet'].get('pressure_Pa',0))!=0:raise ValueError('Use zero outlet pressure')
    return positive(bc['inlet']['speed_m_s'],'Reference speed')

def check_geometry(X,faces,width=WIDTH):
    planes={'inlet':(0,-UP*H),'outlet':(0,END*H),'floor':(1,0.),'upstream':(1,H),
            'step':(0,0.),'ceiling':(1,5*H),'left':(2,-width/2),'right':(2,width/2)}
    for name,(a,v) in planes.items():
        if not len(faces[name]) or np.max(abs(X[faces[name],a]-v))>2e-7:
            raise ValueError('Step surface misplaced at '+name)

def attach_case(cfg,mesh,b):
    speed=validate(cfg,b)
    X=mesh['X']
    patches=group_arrays(mesh,cfg)
    check_geometry(X,patches,b['width_m'])
    if cfg.get('resident_engine')=='p2p1':
        cfg.update(predictor_shift=3.,momentum_damping=.6)
    if b['id']==SLIP_ID:
        # Match the completed wide comparison, keeping explicit case edits available.
        cfg['pressure_relaxation']=.3
        cfg['momentum_damping']=.6
    inlet=np.unique(patches['inlet'])
    sides=np.unique(np.vstack([patches['left'],patches['right']]))
    y=X[:,1]/H
    profile=np.interp(np.minimum(y-1,5-y),D,FIT)*speed
    u=np.zeros_like(X)
    u[:,0]=np.where(y>=1.-1e-8,profile,0.)
    if b['profile']=='plug':u[inlet,0]=speed
    if b['sides']=='zero_velocity':
        u[sides]=0.
        for name in ('left','right'):
            cfg['boundaries'][name]['velocity_constraint']='zero'
    cfg['boundaries']['inlet']['step_profile']=b['profile']
    trace=np.zeros_like(X)
    trace[inlet]=u[inlet]
    mesh['initial_velocity']=u
    mesh['inlet_velocity']=trace
    # Cache the mapping from each physical triangle to its owner for live probes.
    F,owner,opp,n,A,labels=topology(X,mesh['E'],patches)
    by_name=dict(labels)
    idx=np.concatenate([by_name[k] for k in WALLS])
    mesh.update(ve_faces=F[idx],ve_owner=owner[idx].astype(np.int32),ve_normals=n[idx],
                ve_area=A[idx],ve_counts=np.array([len(by_name[k]) for k in WALLS],np.int32))
    from .step_report import cache_bins
    cache_bins(mesh,b)
    cfg.update(benchmark_spec=b,pipe50_diagnostics=False)
    print('VE inlet',b['profile'],'sides',b['sides'],'reference speed',speed,flush=True)
    return cfg
