# SPDX-License-Identifier: GPL-3.0-or-later
"""Choi, Moon and Yang square U-bend. Three-component developed inlet."""
from pathlib import Path
import math
import numpy as np
from .unified_core import positive

CHOI_ID = 'choi_square_180'
PROFILE = 'choi_developed_square'
D = .0889
RC = 3.375*D
NU = 1.460734693878e-5
UB = 72600*NU/D
UP, DOWN = 1., .4
ANGLES = (0,45,90,135,180)
DATA = Path(__file__).with_name('choi_data')


def spec():
    return dict(id=CHOI_ID,diameter_m=D,side_m=D,bend_radius_m=RC,angle_deg=180,
                length_m=UP+math.pi*RC+DOWN,upstream_m=UP,downstream_m=DOWN,
                inlet_profile=PROFILE,reference_Re=72600,reference_Ub_m_s=UB)


def validate(cfg,mesh,requested):
    if requested!=spec():
        raise ValueError('Expected the 88.9 mm Choi square U-bend')
    if (cfg['flow_model'],cfg['time_scheme'],cfg['wall_sampling'])!=('rans','steady','centroid'):
        raise ValueError('Choi requires steady centroid RANS')
    b=list(cfg['boundaries'].values())
    ins=[r for r in b if r['type']=='velocity_inlet']
    outs=[r for r in b if r['type']=='pressure_outlet']
    if len(ins)!=1 or len(outs)!=1 or len(b)<3 or sum(r['type']=='wall_function' for r in b)!=len(b)-2:
        raise ValueError('Assign one inlet, one outlet and physical walls')
    if float(outs[0].get('pressure_Pa',0))!=0:
        raise ValueError('Use zero outlet traction for Choi')
    X=mesh['X']
    for key,x,y in [('inlet_faces',-UP,0.),('outlet_faces',-DOWN,-2*RC)]:
        cap=X[mesh[key]]
        if not len(cap) or np.max(abs(cap[:,:,0]-x))>1e-8 or np.max(abs(cap[:,:,1:]-[y,0]))>D/2+1e-8:
            raise ValueError('Choi cap assignment mismatch for '+key)
    x,y,z=X[np.unique(mesh['wall_faces'])].T
    d=np.maximum(abs(np.hypot(np.maximum(x,0),y+RC)-RC),abs(z))
    if not np.allclose(d,D/2,atol=1e-9,rtol=0):
        raise ValueError('Wall assignment does not cover a square Choi duct')
    return ins[0]


def mapped_velocity(yz):
    """Interpolate the old 169-node developed P1 inlet on its original triangles."""
    src=np.loadtxt(DATA/'developed.csv',delimiter=',',skiprows=1)
    tri=np.loadtxt(DATA/'inlet_tri.csv',delimiter=',',skiprows=1,dtype=int)
    for j in (0,1):
        src[np.isclose(abs(src[:,j]),D/2,atol=1e-12,rtol=0),j+3]=0.
    xy=src[tri,:2]
    inv=np.linalg.inv(xy[:,1:]-xy[:,:1])
    def evaluate(p):
        out=np.empty((len(p),3))
        for start in range(0,len(p),512):
            query=p[start:start+512]
            lam=np.einsum('nkj,kji->nki',query[:,None]-xy[:,0],inv)
            w=np.concatenate([1-lam.sum(2,keepdims=True),lam],axis=2)
            sel=w.min(2).argmax(1)
            bary=w[np.arange(len(query)),sel]
            if bary.min()<-1e-8:raise ValueError('Probe outside developed duct inlet')
            out[start:start+len(query)]=np.einsum('ij,ijk->ik',bary,src[tri[sel],2:])
        return out
    # Project the small antisymmetric noise out of the old developed solution.
    result=(evaluate(yz)+evaluate(yz*[1,-1])*[1,1,-1])*.5
    for j in (0,1):
        result[np.isclose(abs(yz[:,j]),D/2,atol=1e-10,rtol=0),1+j]=0.
    return result


def inlet(mesh,speed):
    X,F=mesh['X'],mesh['inlet_faces']
    ids,rev=np.unique(F,return_inverse=True)
    a,b,c=X[F].transpose(1,0,2)
    area=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
    values=mapped_velocity(X[ids,1:])
    mean=np.average(values[rev.reshape(F.shape),0].mean(1),weights=area)
    if not mean>0 or abs(area.sum()/D**2-1)>1e-6:
        raise ValueError('Check the Choi inlet area and developed profile')
    return ids,values*(speed/mean),area


def attach_case(cfg,mesh,requested):
    bc=validate(cfg,mesh,requested)
    speed=positive(bc['speed_m_s'],'Bulk speed')
    if cfg.get('resident_engine') not in ('perf10','perf13','mpi','brp0','p2p1'):
        from unified import ports_normal
        if not getattr(ports_normal,'CHOI_PROFILE',False):
            raise ValueError('Choose resident SIMPLE or update the assembled inlet with tools/enable_sudo_assembled.py')
    bc.update(profile=PROFILE,normalize_flux=True)
    ids,values,area=inlet(mesh,speed)
    X=mesh['X']
    vi=np.zeros_like(X)
    vi[ids]=values
    # Transport the developed trace through the sweep using the actual inlet nodes.
    from scipy.spatial import cKDTree
    x,y,z=X.T
    r=np.hypot(np.maximum(x,0),y+RC)
    dist,match=cKDTree(X[ids,1:]).query(np.c_[r-RC,z])
    if dist.max()>1e-9:raise ValueError('Choi requires the swept square cross-section')
    cos=(y+RC)/r
    sin=np.maximum(x,0)/r
    a,b,c=values[match].T
    initial=np.c_[a*cos+b*sin,-a*sin+b*cos,c]
    initial[ids]=values
    mesh.update(initial_velocity=initial,inlet_velocity=vi)
    cfg['benchmark_spec']=requested
    print('CHOI developed square inlet',len(ids),'nodes, bulk m/s',speed,'flow m3/s',speed*area.sum(),flush=True)
    return cfg
