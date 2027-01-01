# SPDX-License-Identifier: GPL-3.0-or-later
"""Benchmark registry and exact P1 pressure section integration for the pipe benchmarks.
No solver assembly or GUI dependencies. All lengths SI, pressure coefficients p/rho.
"""
import argparse,csv,json,math,os
from pathlib import Path
import numpy as np
from .unified_core import read,write,positive

from . import pipe_500d as vm
from .unified_sudo import SUDO_ID
from .unified_choi import CHOI_ID
from .unified_ahmed import AHMED_ID
from .unified_step import STEP_ID,SLIP_ID,STEP_IDS
from .schaefer import ID as CYLINDER_ID
from .pipe_mms import ID as MMS_ID

PIPE_ID='smooth_pipe_50D'
BENCHMARKS={PIPE_ID:dict(title='Turbulent smooth circular pipe (50D)',length_D=50.,windows_D=((1.,8.),(10.,18.),(20.,28.),(30.,38.),(40.,48.)))}
BENCHMARKS[PIPE_ID]['description']='Compare pressure losses over five sections with smooth-pipe Colebrook predictions.'
PIPE_500D_ID=vm.ID
BENCHMARKS[PIPE_500D_ID]=dict(title='Turbulent pipe (500D)',length_D=vm.LENGTH_D,
    description='50 m/s plug inlet on a graded O-grid. Compare ten 50D sections with Moody and the full pressure drop with commercial code public data.')
BENCHMARKS[SUDO_ID]=dict(title='Sudo 90° circular bend',description='Compare secondary-flow decay and downstream velocity profiles with Sudo and Kim et al.')
BENCHMARKS[CHOI_ID]=dict(title='Choi 180° square U-bend',description='Developed square-duct inlet and five midplane velocity profiles compared with Choi and Azore CFD.')
BENCHMARKS[AHMED_ID]=dict(title='Ahmed body • 25° rear slant',description='Full wind tunnel with a ground gap and wake refinement. Compare drag and lift with Meile et al.')
BENCHMARKS[STEP_ID]=dict(title='Vogel–Eaton backward-facing step',description='Compare reattachment length and signed floor shear on a full-width step with physical sidewalls.')
BENCHMARKS[SLIP_ID]=dict(title='Backward-facing step • 3H slip sides (quasi-2D)',description='Use a narrow Vogel–Eaton channel with two slip planes. Compare reattachment errors against 6.667H on mirrored or Gmsh tetrahedra.')
LAMINAR_ID='laminar_pipe_50D'
MPI_BENCHMARKS=tuple(key for key in BENCHMARKS if key!=PIPE_500D_ID)
RANS_BENCHMARKS=BENCHMARKS.copy()
RANS_BENCHMARKS['enayet_bend_90']=dict(title='Enayet 90° bend',description='Compare the 75° profile with Enayet and commercial code public data. Choose structured, O-grid, Delaunay or hybrid meshes.')
LAMINAR_BENCHMARKS={
    LAMINAR_ID:dict(title='Circular pipe • Hagen–Poiseuille',description='Change Reynolds number and mesh resolution. Compare pressure loss over five sections and the axial velocity profile.'),
    MMS_ID:dict(title='Hagen–Poiseuille • MMS convergence',description='Refine a short pipe automatically. Compare velocity and shifted pressure L² errors and measure their convergence orders.'),
    CYLINDER_ID:dict(title='Schäfer–Turek • 3D cylinder at Re 20',description='DFG 3D-1Z on tetrahedra. Run NodalS laminar GPU segregated SIMPLE and follow drag, lift and midspan pressure difference.'),
}
EDGES=np.array(((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)),dtype=int)

def spec(D):
    D=positive(D,'Pipe diameter');return dict(id=PIPE_ID,diameter_m=D,length_m=50*D,length_D=50.,axis=[0.,0.,1.],origin_m=[0.,0.,0.],windows_D=[list(w) for w in BENCHMARKS[PIPE_ID]['windows_D']],reference='smooth Colebrook, Darcy')

def check_spec(b):
    if isinstance(b,dict) and b.get('id')==vm.ID:
        if b!=vm.spec():raise ValueError('500D pipe geometry or reference changed.')
        return b
    if not isinstance(b,dict) or b.get('id')!=PIPE_ID:raise ValueError('Not a 50D pipe benchmark case')
    expected=spec(b['diameter_m'])
    for k,v in expected.items():
        if b.get(k)!=v:raise ValueError('Benchmark geometry/reference metadata changed: '+k)
    return expected

def smooth_darcy(Re):
    """Smooth-pipe Colebrook: 1/sqrt(f) = 2 log10(Re sqrt(f)/2.51)."""
    Re=positive(Re,'Reynolds number')
    if Re<4000:raise ValueError('Turbulent pipe reference requires Re >= 4000; avoid transitional flow')
    # x=1/sqrt(f), solve x+2 log10(x)=2 log10(Re/2.51).
    x=6.
    for _ in range(40):
        fun=x+2*math.log10(x)-2*math.log10(Re/2.51)
        dx=fun/(1+2/(math.log(10)*x));x-=dx
        if abs(dx)<1e-13:break
    if not math.isfinite(x) or x<=0:raise ValueError('Invalid Colebrook root')
    return 1/(x*x)

def guidance(D,nu,Ub):
    D=positive(D,'Diameter');nu=positive(nu,'Kinematic viscosity');Ub=positive(Ub,'Inlet speed');Re=Ub*D/nu;f=smooth_darcy(Re);ut=Ub*math.sqrt(f/8)
    y=np.array([30.,300.])*nu/ut;h=4*y
    return dict(D=D,nu=nu,Ub=Ub,Re=Re,darcy=f,u_tau_m_s=ut,centroid_y_m=y.tolist(),ideal_tet_height_m=h.tolist(),radius_m=D/2,warning=('The idealized upper height exceeds the pipe radius. Do not use it as a feasible layer thickness.' if h[1]>=D/2 else ''))

def layer_input_advice(g):
    """Map the wall-centroid target to the actual Gmsh layer-input field.

    The ideal wall-face tetrahedron has centroid distance h/4. This is an
    input estimate only, not a claim about the realized layer or wall shear.
    """
    lo,hi=g['ideal_tet_height_m'];ylo,yhi=g['centroid_y_m'];radius=g['radius_m']
    h100=lo*100/30;h150=lo*150/30
    def fmt(h):return f"{h:.6g} m ({1000*h:.4g} mm)"
    primary=("BOUNDARY LAYER INPUT — First normal thickness [m]\n"
             f"Estimated input range for y+ 30–300: {fmt(lo)} to {fmt(hi)}.\n")
    if h100<radius:
        primary+=f"Suggested starting value to enter: {h100:.6g} m (target y+ ≈ 100)."
        if h150<radius:primary+=f"  Alternative y+ ≈ 150: {h150:.6g} m."
    elif lo<radius:
        primary+=f"Suggested starting value to enter: {lo:.6g} m (target y+ ≈ 30); y+ ≈ 100 would exceed the radius."
    else:
        primary+="No feasible first-layer height in this estimated range: even the lower bound reaches the pipe radius."
    detail=("Enter the value in the wall row's 'First normal thickness [m]' column, or in 'Selected walls: first layer thickness normal to wall [m]' and click Apply layer settings to selection. Do not enter the centroid distance or change local surface h for this purpose.\n"
            f"Re = {g['Re']:,.0f}; smooth Darcy f = {g['darcy']:.6g}; estimated friction velocity = {g['u_tau_m_s']:.6g} m/s.\n"
            f"For reference only: wall-to-tet-centroid distance = {fmt(ylo)} to {fmt(yhi)}. Input height ≈ 4 × centroid distance for an ideal wall-face tet. Actual Gmsh layers, total layer-stack thickness, and wall shear affect the achieved y+. Inspect the mesh and solved y+. No settings are changed automatically.")
    if g['warning']:detail+='\nWARNING: '+g['warning']
    if g['Re']<10000:detail+='\nNear-transition Re: smooth turbulent reference is less reliable.'
    return primary,detail

def inlet_defaults(D,nu,Re):
    D=positive(D,'Diameter');nu=positive(nu,'Viscosity');Re=positive(Re,'Initial Reynolds number');smooth_darcy(Re);U=Re*nu/D
    k=1.5*(.05*U)**2;omega=math.sqrt(k)/(.09**.25*.07*D)
    return dict(speed_m_s=U,k=k,omega=omega)

def validate_pipe(mesh,cfg,b,*,laminar=False):
    """Reject accidental BC swaps or non-pipe geometry before making a reference."""
    if laminar:
        from .poiseuille import spec as laminar_spec
        if not isinstance(b,dict) or b!=laminar_spec(b.get('diameter_m',0)):
            raise ValueError('Invalid Hagen–Poiseuille geometry or reference.')
        if cfg.get('flow_model')!='laminar' or cfg.get('time_scheme','steady')!='steady' or cfg.get('wall_sampling')!='none' or cfg.get('bf3'):
            raise ValueError('Use steady laminar flow and strong no slip.')
    else:
        b=check_spec(b)
    wall='no_slip' if laminar else 'wall_function'
    D,L=b['diameter_m'],b['length_m'];X=np.asarray(mesh['X'],float);E=np.asarray(mesh['E']);eps=1e-6*D
    if X.ndim!=2 or X.shape[1]!=3 or not np.isfinite(X).all() or E.ndim!=2 or E.shape[1]!=4:raise ValueError('Invalid pipe mesh')
    z=X[:,2];r=np.linalg.norm(X[:,:2],axis=1)
    if abs(z.min())>eps or abs(z.max()-L)>eps or r.max()>D/2+eps:raise ValueError('Mesh does not match the benchmark pipe dimensions')
    if not laminar and (cfg.get('flow_model')!='rans' or cfg.get('time_scheme','steady')!='steady' or cfg.get('wall_sampling')!='centroid'):raise ValueError('Pipe benchmark requires steady centroid k-tau RANS')
    for typ,key,where in [('velocity_inlet','inlet_faces',0.),('pressure_outlet','outlet_faces',L),(wall,'wall_faces',None)]:
        F=np.asarray(mesh[key]);p=X[F]
        if not len(F):raise ValueError('Empty pipe '+key)
        if where is None:
            if np.max(abs(np.linalg.norm(p[:,:,:2],axis=2)-D/2))>eps:raise ValueError('Wall patches must be on the circular pipe wall')
        elif np.max(abs(p[:,:,2]-where))>eps:raise ValueError('Pipe inlet/outlet patch assigned to wrong surface')
    bc=cfg['boundaries'];ins=[v for v in bc.values() if v['type']=='velocity_inlet'];outs=[v for v in bc.values() if v['type']=='pressure_outlet'];walls=[v for v in bc.values() if v['type']==wall]
    if len(ins)!=1 or len(outs)!=1 or not walls or len(ins)+len(outs)+len(walls)!=len(bc):raise ValueError('Benchmark requires one inlet, one outlet and physical walls (wall grouping is free)')
    U=positive(ins[0]['speed_m_s'],'Inlet speed')
    if b['id']==vm.ID:vm.check_inputs(cfg,U)
    if not laminar:guidance(D,cfg['nu'],U)
    if float(outs[0].get('pressure_Pa',0.))!=0.:raise ValueError('Use zero outlet traction for this benchmark')
    return b,U

def inlet_flux(mesh,U):
    """Inward flux on the z=0 inlet; BF3 face bubbles vanish on the inlet cap."""
    F=np.asarray(mesh['inlet_faces']);X=np.asarray(mesh['X']);U=np.asarray(U,float)
    if U.shape!=X.shape or not np.isfinite(U).all():raise ValueError('Invalid inlet velocity field')
    t=X[F];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    vel=U[F,2];Q=float(np.dot(area,vel.mean(1)));A=float(area.sum());return A,Q,area,vel

def target_height(g, target):
    yp=positive(target,'Target centroid y+')
    distance=yp*g['nu']/g['u_tau_m_s']
    if not math.isfinite(distance) or distance<=0 or 4*distance>=g['radius_m']:
        raise ValueError('Requested first thickness reaches the pipe radius. Reduce the target y+.')
    return 4*distance, distance


def attach_case(cfg,mesh,b):
    if isinstance(b,dict) and b.get('id')==LAMINAR_ID:
        from .poiseuille import attach
        return attach(cfg,mesh,b)
    if isinstance(b,dict) and b.get('id') in STEP_IDS:
        from .unified_step import attach_case as attach_step
        return attach_step(cfg,mesh,b)
    if isinstance(b,dict) and b.get('id')==AHMED_ID:
        from .unified_ahmed import attach_case as attach_ahmed
        return attach_ahmed(cfg,mesh,b)
    if isinstance(b,dict) and b.get('id')==CHOI_ID:
        from .unified_choi import attach_case as attach_choi
        return attach_choi(cfg,mesh,b)
    if isinstance(b,dict) and b.get('id')==SUDO_ID:
        from .unified_sudo import attach_case as attach_bend
        return attach_bend(cfg,mesh,b)
    b,U=validate_pipe(mesh,cfg,b)
    if b['id']==vm.ID:
        vm.apply_plug(mesh)
        vm.check_plug(mesh,mesh['inlet_velocity'])
    A,Q,area,vel=inlet_flux(mesh,mesh['inlet_velocity'])
    if A<=0 or Q<=0 or abs(Q/A/U-1)>1e-6:raise ValueError('Prepared inlet velocity does not match the specified bulk speed')
    # Consistent triangle mass integral of N_i * (u.n inward), in m^3/s.
    F=np.asarray(mesh['inlet_faces']);load=np.zeros(len(mesh['X']));np.add.at(load,F.ravel(),(area[:,None]/12*(vel.sum(1)[:,None]+vel)).ravel())
    floor=float(np.linalg.norm(load))
    if not math.isfinite(floor) or floor<=0:raise ValueError('Invalid pipe continuity reference')
    cfg['benchmark_spec']=b;cfg['benchmark_continuity_scale']=floor
    return cfg

class Sections:
    """Exact area and integral of a continuous P1 scalar on z=constant sections.
    Half-open ownership (low <= plane < high) avoids counting coplanar faces twice.
    Vertex/edge degeneracy handled by retaining coincident intersections, whose
    zero-area triangles contribute zero. Operates on arbitrary linear tet meshes.
    """
    def __init__(self,X,E,p,D,cellwise=False):
        self.cellwise=cellwise
        self.X=np.asarray(X,float);self.E=np.asarray(E);self.p=np.asarray(p,float).reshape(-1);self.D=positive(D,'D')
        if self.X.ndim!=2 or self.X.shape[1]!=3 or self.E.ndim!=2 or self.E.shape[1]!=4 or self.E.dtype.kind not in 'iu' or not len(self.E) or self.E.min()<0 or self.E.max()>=len(self.X) or len(self.p)!=(len(self.E) if cellwise else len(self.X)) or not np.isfinite(self.X).all() or not np.isfinite(self.p).all():raise ValueError('Invalid section mesh or pressure')
        z=self.X[self.E,2];self.zmin=z.min(1);self.zmax=z.max(1)
        self.eps=64*np.finfo(float).eps*max(self.D,float(np.max(abs(self.X[:,2]))))
    def at(self,z,chunk=32768):
        z=float(z)
        end=self.cellwise and abs(z-self.zmax.max())<=self.eps
        ids=np.flatnonzero((self.zmin<z-self.eps)&(self.zmax>=z-self.eps) if end else (self.zmin<=z+self.eps)&(self.zmax>z+self.eps));area=0.;integ=0.;ncut=0
        for start in range(0,len(ids),chunk):
            e=self.E[ids[start:start+chunk]];x=self.X[e];p=np.broadcast_to(self.p[ids[start:start+chunk],None],e.shape) if self.cellwise else self.p[e];dz=x[:,:,2]-z;dz[np.abs(dz)<=self.eps]=0.
            if end:dz=-dz
            a,b=EDGES.T;da,db=dz[:,a],dz[:,b];ok=(da>0)!=(db>0);den=db-da;t=np.divide(-da,den,out=np.zeros_like(da),where=ok)
            xy=x[:,a,:2]+t[:,:,None]*(x[:,b,:2]-x[:,a,:2]);v=p[:,a]+t*(p[:,b]-p[:,a]);n=ok.sum(1)
            if np.any(n<3):raise ValueError('Invalid section intersection')
            c=(xy*ok[:,:,None]).sum(1)/n[:,None];pc=(v*ok).sum(1)/n
            rel=xy-c[:,None,:];angle=np.where(ok,np.arctan2(rel[:,:,1],rel[:,:,0]),10.);o=np.argsort(angle,axis=1);rr=np.take_along_axis(rel,o[:,:,None],axis=1);vv=np.take_along_axis(v,o,axis=1)
            j=np.arange(6)[None,:];nn=(j+1)%n[:,None];rr2=np.take_along_axis(rr,nn[:,:,None],axis=1);v2=np.take_along_axis(vv,nn,axis=1)
            ar=.5*np.abs(rr[:,:,0]*rr2[:,:,1]-rr[:,:,1]*rr2[:,:,0])*(j<n[:,None]);arow=ar.sum(1)
            area+=float(arow.sum());integ+=float(np.sum(ar*(pc[:,None]+vv+v2)/3));ncut+=int(np.count_nonzero(arow>0))
        if not math.isfinite(area+integ) or area<=0:raise ValueError(f'No valid cross section at z={z:g} m')
        return dict(z_m=z,z_D=z/self.D,area_m2=area,pressure_Pa=integ/area,cut_cells=ncut)

def compute(mesh,cp,cfg,result=None,*,laminar=False):
    b,U=validate_pipe(mesh,cfg,cfg.get('benchmark_spec'),laminar=laminar);D=b['diameter_m'];rho=positive(cfg['density'],'Density');nu=positive(cfg['nu'],'Viscosity')
    if not np.array_equal(cp['X'],mesh['X']) or not np.array_equal(cp['E'],mesh['E']):raise ValueError('Saved solution and prepared mesh differ')
    A,Q,_,_=inlet_flux(mesh,cp['u']);Ub=positive(Q/A,'Measured inlet bulk speed')
    if laminar:
        re=Ub*D/nu
        g=dict(Re=re,darcy=64/re)
    else:g=guidance(D,nu,Ub)
    ref=g['darcy'];dyn=.5*rho*Ub**2
    br=cfg.get('resident_engine')=='brp0'
    pressure=rho*np.asarray(cp['p_cell' if br else 'p'],float)
    if br:
        if b['id']==vm.ID:vm.check_plug(mesh,cp['u'])
        sec=Sections(mesh['X'],mesh['E'],pressure,D,cellwise=True)
        stations={x:sec.at(x*D) for x in {q for w in b['windows_D'] for q in w}}
    elif b['id']==vm.ID:
        vm.check_plug(mesh,cp['u'])
        stations=vm.stations(mesh,pressure)
    else:
        sec=Sections(mesh['X'],mesh['E'],pressure,D)
        stations={x:sec.at(x*D) for w in b['windows_D'] for x in w}
    rows=[]
    Anom=math.pi*D*D/4;warnings=[]
    for q in stations.values():
        if abs(q['area_m2']/Anom-1)>.05:warnings.append(f"Section {q['z_D']:g}D area differs from nominal by >5%; check mesh resolution.")
    for a,b1 in b['windows_D']:
        pa,pb=stations[a],stations[b1];length=b1-a;dp=pa['pressure_Pa']-pb['pressure_Pa'];target=ref*dyn*length;f=dp/(dyn*length)
        rows.append(dict(from_D=a,to_D=b1,length_m=length*D,p_start_Pa=pa['pressure_Pa'],p_end_Pa=pb['pressure_Pa'],area_start_m2=pa['area_m2'],area_end_m2=pb['area_m2'],dp_Pa=dp,reference_dp_Pa=target,darcy=f,reference_darcy=ref,error_pct=100*(dp/target-1)))
    result=result or {}
    if result.get('steps',int(cp['it']))!=int(cp['it']):result={}
    converged=bool(result.get('converged',False))
    if not converged:warnings.append('Saved run is not marked converged. These are diagnostic values, not a converged benchmark result.')
    if abs(Ub/U-1)>.001:warnings.append('Measured inlet bulk speed differs from the prescribed speed by >0.1%.')
    yp=result.get('yp');yp=float(yp) if yp is not None and math.isfinite(float(yp)) else None
    data=dict(version=1,benchmark=b,converged=converged,checkpoint_step=int(cp['it']),density_kg_m3=rho,nu_m2_s=nu,requested_Ub_m_s=U,measured_Ub_m_s=Ub,inlet_area_m2=A,inlet_flow_m3_s=Q,Re=g['Re'],reference_darcy=ref,reference_gradient_Pa_m=ref*dyn/D,estimated_wall_height=g,reported_centroid_yplus=yp,stations=[stations[k] for k in sorted(stations)],sections=rows,warnings=warnings,pressure_note='Area-weighted cross-section pressure from exact integration of the linear nodal pressure; p converted to Pa using density. Endpoint difference, not regression slope. Smooth fully developed reference; early sections can include entrance development.',reference_note='Darcy friction factor, smooth Colebrook. Re uses measured inlet flux divided by actual meshed inlet area; D is nominal CAD diameter. No outlet 48–50D window.')

    if b['id']==vm.ID:vm.complete_report(data)
    if br:data['pressure_note']='Area integral of P0 pressure on each cut. At coincident mesh faces the downstream trace is used, with the interior trace at the outlet.'
    if laminar:
        from .poiseuille import add_profile
        add_profile(data,mesh,cp)
    return data

def report(run):
    run=Path(run).expanduser().resolve();cfg=read(run/'case.json');check_spec(cfg.get('benchmark_spec'));mp=Path(cfg['mesh']);mp=mp if mp.is_absolute() else run/mp
    with np.load(mp,allow_pickle=False) as mesh,np.load(run/'checkpoint.npz',allow_pickle=False) as cp:
        d=compute(mesh,cp,cfg,read(run/'result.json') if (run/'result.json').is_file() else {})
    d['run']=str(run)
    write_report(run,d)
    if d['benchmark']['id']==vm.ID:print(vm.summary(d),flush=True)
    print('MOODY_REPORT',run/'moody_sections.json',flush=True);return d


def write_report(run,d):
    tmp=run/'moody_sections.tmp.json';write(tmp,d);tmp.replace(run/'moody_sections.json')
    tmp=run/'moody_sections.tmp.csv'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(d['sections'][0]));w.writeheader();w.writerows(d['sections'])
    tmp.replace(run/'moody_sections.csv')
    tmp=run/'moody_stations.tmp.csv'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(d['stations'][0]));w.writeheader();w.writerows(d['stations'])
    tmp.replace(run/'moody_stations.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');report(p.parse_args().run)
