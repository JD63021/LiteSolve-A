# SPDX-License-Identifier: GPL-3.0-or-later
"""DFG 3D-1Z. The installed NodalS Stage 1 laminar runner owns assembly and solves."""
import argparse
import csv
import datetime
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from . import dfg3d_mesh as mesh
from .dfg3d_mesh import H,D,WALLS
from .unified_core import read,write,positive,integer,load_npz,configure

ID='schaefer_turek_3d_1z'
SOURCE='https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/SchaeferTurek1996.pdf'
TABLE='https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/TurekMierkaHysingKuzmin2011.pdf'
# Table 1, row Braack. Original 1996 ranges are separate.
REFERENCE=dict(cd=6.18533,cl=.009401,dp=.171007)
BOUNDS=dict(cd=(6.05,6.25),cl=(.008,.010),dp=(.165,.175))
NU,RHO,UB,PEAK=.001,1.,.2,.45
SCALE=.5*RHO*UB**2*D*H
FORCE_METHOD='dfg_surface_3d_1z'
APP=Path(__file__).resolve().parents[1]
SOLVER=Path.home()/'NodalS_UNIFIED_STAGE1/turbulence/nodals_lite'
PARENT=Path.home()/'Downloads/LiteSolve-A_Unified_results'
DEFAULT=dict(mesh.DEFAULT,backend='gpu',gpu=1,threads=16,mode='segregated',outer=2000,
             tol=1.e-6,relax=.7,normalize=False)


def settings(raw):
    c={**DEFAULT,**raw}
    c.update(mesh.settings(c))
    for k,lo,hi in [('threads',1,256),('outer',1,100000)]:
        c[k]=integer(c[k],k,lo,hi)
    for k in ('tol','relax'):c[k]=positive(c[k],k)
    if c['tol']>=1 or c['relax']>1:
        raise ValueError('Use tolerances below one and relaxation at most one.')
    gpu=float(c['gpu'])
    if not gpu.is_integer() or not 0<=gpu<=64 or c['backend']!='gpu':
        raise ValueError('Use a valid backend and GPU index.')
    if c['mode']!='segregated':raise ValueError('DFG 3D-1Z uses segregated SIMPLE only.')
    c['gpu']=int(gpu)
    return {k:c[k] for k in DEFAULT}


def inlet(X,faces,area,normals,nodes,bc,wall_nodes=()):
    if bc.get('profile')!=ID or not np.allclose(normals,[-1.,0.,0.],atol=1.e-7):
        raise ValueError('DFG 3D-1Z requires one inlet at x = 0.')
    y,z=X[nodes,1:].T
    u=np.zeros((len(nodes),3))
    u[:,0]=16*PEAK*y*(H-y)*z*(H-z)/H**4
    u[np.isin(nodes,wall_nodes)]=0.
    q=area@u[np.searchsorted(nodes,faces),0].mean(axis=1)
    if not q>0:raise ValueError('Inlet has no inward flow.')
    if bc['normalize_flux']:u*=UB*H**2/q
    return u


def cylinder_surface(g,ids):
    """Geometry for the two force integrals in Schäfer–Turek §2.3.

    NodalS normals point out of the fluid. Reverse them to get the
    cylinder normal pointing into the fluid. Use the actual facet area.
    """
    n=-g['normal'][ids]
    tangent=np.column_stack((n[:,1],-n[:,0],np.zeros(len(n))))
    owner=g['wowner'][ids]
    # P1 shape function derivatives along the body normal are constant per face.
    dn=np.einsum('fij,fj->fi',g['grad'][owner],n)
    return (g['wfaces'][ids],g['E'][owner],n,tangent,dn,g['area'][ids])


def paper_force(surface,U,p):
    """Pressure and tangential viscous forces [N] along x and y.

    Stage 1 pressure is kinematic. The P1 pressure mean over a triangle
    equals the mean at its three vertices. Integrate every cylinder face
    once, including the strips in contact with the two end walls.
    """
    faces,tets,n,tangent,dn,area=surface
    pt=p[faces].mean(axis=1)
    dvt_dn=np.einsum('fic,fi,fc->f',U[tets],dn,tangent)
    pressure=-RHO*((area*pt)@n[:,:2])
    shear=RHO*NU*((area*dvt_dn)@tangent[:,:2])
    return pressure,shear


def ring_load(g,U,p,ids):
    """Complement of interior reaction weights, only on cylinder contact strips."""
    F=g['wfaces'][ids]
    edge=(np.minimum(g['X'][F,2],H-g['X'][F,2])<1.e-9)
    active=edge.any(1)
    F=F[active]
    ids=ids[active]
    owner=g['wowner'][ids]
    gu=np.einsum('eia,eib->eab',U[g['E'][owner]],g['grad'][owner])
    strain=gu+gu.transpose(0,2,1)-2/3*np.trace(gu,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    n=g['normal'][ids]
    # Triangle integrals of N_i p and N_i times constant viscous stress.
    visc=-NU*np.einsum('eab,eb->ea',strain,n)
    pr=(p[F].sum(1,keepdims=True)+p[F])/12
    forces=pr[:,:,None]*n[:,None,:]+visc[:,None,:]/3
    return RHO*np.einsum('e,ei,eij->j',g['area'][ids],edge[active],forces)


def metrics(pressure,shear,reaction,direct,dp):
    F=pressure+shear
    d=dict(cd=float(F[0]/SCALE),cl=float(F[1]/SCALE),dp=float(dp),
           drag_N=float(F[0]),lift_N=float(F[1]),span_force_N=float(reaction[2]),
           pressure_cd=float(pressure[0]/SCALE),pressure_cl=float(pressure[1]/SCALE),
           shear_cd=float(shear[0]/SCALE),shear_cl=float(shear[1]/SCALE),
           reaction_cd=float(reaction[0]/SCALE),reaction_cl=float(reaction[1]/SCALE),
           direct_cd=float(direct[0]/SCALE),direct_cl=float(direct[1]/SCALE))
    for k,ref in REFERENCE.items():
        d[k+'_error_pct']=100*(d[k]/ref-1)
        d[k+'_in_range']=BOUNDS[k][0]<=d[k]<=BOUNDS[k][1]
    return d


def instrument(lam,Native,out):
    """Read assembled rows and the existing force callback inside a private worker."""
    prepare0=lam.prepare_laminar
    flow0=Native.flow
    traction0=lam.laminar_wall_forces
    atomic0=lam.atomic
    state={}

    def prepare(cfg,m):
        g=prepare0(cfg,m)
        ids=g['groups']['cylinder']
        F=g['wfaces'][ids]
        X=g['X']
        cyl=np.unique(F)
        interior=cyl[np.minimum(X[cyl,2],H-X[cyl,2])>1.e-9]
        if not len(interior):raise ValueError('Refine the cylinder span.')
        if np.any(g['bc'][g['wall']]) or not np.allclose(g['bc'],m['inlet_velocity'],atol=1.e-12,rtol=1.e-12):
            raise ValueError('Stage 1 inlet or no-slip trace differs from the prepared three-dimensional case.')
        state.update(ids=ids,surface=cylinder_surface(g,ids),taps=mesh.tap_ids(X,F),
                     rows=(interior[None,:]+len(X)*np.arange(3)[:,None]).ravel())
        print('DFG 3D-1Z inlet verified, five no-slip patches,',len(interior),'interior cylinder nodes',flush=True)
        return g

    def flow(self,u,*args,**kwargs):
        result=flow0(self,u,*args,**kwargs)
        blocks,rhs,_=result
        A,_,_,G,_=blocks
        rows=state['rows']
        # Zero outlet load. Only constrained cylinder rows are needed here.
        state['rhs']=rhs[rows]-A[rows]@u
        state['G']=G[rows]
        return result

    def forces(cfg,g,U,p):
        patches=traction0(cfg,g,U,p)
        direct=np.asarray(patches['cylinder']['direct_plus_shear_N'])
        inner=RHO*(state['rhs']-state['G']@p).reshape(3,-1).sum(axis=1)
        reaction=inner+ring_load(g,U,p,state['ids'])
        front,back=state['taps']
        pressure,shear=paper_force(state['surface'],U,p)
        state['values']=metrics(pressure,shear,reaction,direct,RHO*(p[front]-p[back]))
        return patches

    def atomic(path,value):
        if path.name=='history.json':
            row=value[-1]
            values=state.pop('values')
            row['port_dp_kinematic']=row.get('dp')
            row.update(values)
            print(f"DFG surface it={row['it']} Cd={row['cd']:.8f} Cl={row['cl']:.8f} dp={row['dp']:.8f} Pa",flush=True)
        atomic0(path,value)
        if path.name=='history.json':
            keys=['it','nonlinear_mom','nonlinear_cont','flow_change',*values]
            tmp=out/'forces.tmp.csv'
            with tmp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
                w.writeheader()
                w.writerows(value)
            tmp.replace(out/'forces.csv')
    lam.prepare_laminar=prepare
    lam.laminar_wall_forces=forces
    lam.atomic=atomic
    Native.flow=flow


def worker(folder):
    req=read(folder/'request.json')
    root=Path(req['solver_root'])
    c=settings(req['settings'])
    sys.path[:0]=[str(root),str(root/'generalized_cpu')]
    import run_unified as runner
    import RUN_GENERALIZED_CPU_LAMINAR as lam
    from generalized_patches import Ports
    from named_mesh import build_mesh
    from unified import ports_normal
    import native
    ports_normal.normal_values=inlet
    ports_normal.install(Ports)
    bcs={k:dict(type='no_slip',monitor_traction=(k=='cylinder')) for k in WALLS}
    bcs.update(inlet=dict(type='velocity_inlet',profile=ID,speed_m_s=UB,normalize_flux=c['normalize']),
               outlet=dict(type='pressure_outlet',pressure_Pa=0.))
    options=dict(c,physics='laminar',scheme='steady',outer_tol=c['tol'],global_tol=c['tol'],
                 nu=NU,density=RHO,report=1)
    cfg=configure(read(root/'cases_unified/laminar_pipe.case'),options,bcs,folder/'mesh.npz',folder)
    if (cfg['backend'],cfg['flow_model'],cfg['flow_solver'])!=('gpu','laminar','simple'):
        raise ValueError('Expected 3D laminar GPU segregated SIMPLE.')
    print(f"DFG 3D-1Z   GPU {c['gpu']}   segregated SIMPLE",flush=True)
    cfg.update(force_every=1,adaptive_threads=min(8,c['threads']))
    X,E,faces=load_npz(folder.parent/'raw.npz')
    m=build_mesh(X,E,faces,cfg)
    F=m['inlet_faces']
    t=X[F]
    area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    speed=float(area@m['inlet_velocity'][F,0].mean(axis=1)/H**2)
    cfg['benchmark_spec']=dict(id=ID,reference=REFERENCE,bounds=BOUNDS,source=SOURCE,reference_table=TABLE,
                               settings=c,force_method=FORCE_METHOD,
                               inlet_method='normalized_flux' if c['normalize'] else 'exact_nodal',
                               nominal_peak_m_s=PEAK,reference_bulk_m_s=UB,
                               Re=20.,diameter_m=D,height_m=H,length_m=mesh.L,
                               bulk_m_s=speed,actual_Re=speed*D/NU,peak_m_s=float(m['inlet_velocity'][:,0].max()),
                               force_scale_N=SCALE)
    if not c['normalize']:
        nodes=np.unique(F)
        y,z=m['X'][nodes,1:].T
        exact=16*PEAK*(y/H)*(1-y/H)*(z/H)*(1-z/H)
        if not np.allclose(m['inlet_velocity'][nodes,0],exact,rtol=1e-11,atol=1e-12):
            raise ValueError('Unexpected rescaling of the prescribed 3D-1Z inlet.')
    print(f"DFG inlet {cfg['benchmark_spec']['inlet_method']}   nodal peak {cfg['benchmark_spec']['peak_m_s']:.8g} m/s   reference bulk {UB} m/s   force scale {SCALE:.8g} N",flush=True)
    print(f'3D NodalS P1/P1   {len(E):,} tets    Inlet bulk {speed:.8f} m/s    Re {speed*D/NU:.6g}',flush=True)
    np.savez(folder/'mesh.npz',**m)
    del X,E,m,faces
    case=folder/'launch.case'
    write(case,cfg)
    instrument(lam,native.Native,folder)
    runner.worker(case)


def saved_mesh(path):
    """Accept either the original DFG mesh project or one of its run folders."""
    path=Path(path).expanduser().resolve()
    if (path/'case.json').is_file():
        if read(path/'case.json').get('benchmark_spec',{}).get('id')!=ID:
            raise ValueError('The selected run is not a DFG 3D-1Z case.')
        path=path.parent
    if not all((path/f).is_file() for f in ('raw.npz','mesh_report.json')):
        raise ValueError('Select a DFG_3D1Z project or its run_3d1z folder.')
    report=read(path/'mesh_report.json')
    if set(report.get('faces',{}))!=set(WALLS)|{'inlet','outlet'} or len(report.get('taps',[]))!=2:
        raise ValueError('Expected the seven patches and two pressure taps of a DFG 3D-1Z mesh.')
    return path,mesh.settings(report['settings'])


def latest_mesh(parent):
    runs=Path(parent).expanduser().glob('DFG_3D1Z_*/run_3d1z_*/case.json')
    for case in sorted(runs,key=lambda p:p.parent.name,reverse=True):
        try:return saved_mesh(case.parent)
        except (ValueError,KeyError,OSError):continue
    raise ValueError(f'No previous 3D-1Z run found under {parent}. Use --reuse-mesh PATH or run without --redo-latest.')


def make_run(project,root,c):
    root=Path(root).expanduser().resolve()
    for f in ('run_unified.py','RUN_GENERALIZED_CPU_LAMINAR.py','cases_unified/laminar_pipe.case'):
        if not (root/f).exists():raise ValueError('Check Stage 1 solver folder. Missing '+str(root/f))
    project=Path(project).resolve()
    if read(project/'mesh_report.json')['settings']!=mesh.settings(c):
        raise ValueError('Mesh settings changed. Regenerate the volume mesh.')
    folder=project/datetime.datetime.now().strftime('run_3d1z_%Y%m%d_%H%M%S_%f')
    folder.mkdir()
    write(folder/'request.json',dict(settings=settings(c),solver_root=str(root)))
    return folder


def run(folder):
    c=settings(read(folder/'request.json')['settings'])
    root=Path(read(folder/'request.json')['solver_root'])
    env=dict(os.environ,OMP_NUM_THREADS=str(c['threads']),OMP_DYNAMIC='false',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             NODALS_CPU_OMP_LIBDIR=str(root/'build/generalized_cpu'),
             CUDA_VISIBLE_DEVICES=str(c['gpu']))
    print('OUTPUT',folder,flush=True)
    cmd=[sys.executable,'-u','-m','nodals_gui.schaefer','--worker',str(folder)]
    with (folder/'run.log').open('w') as log:
        with subprocess.Popen(cmd,cwd=APP,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith(('DFG','LAMINAR','3D ')):print(line,end='',flush=True)
            rc=proc.wait()
    if rc not in (0,3) or not (folder/'result.json').is_file():
        tail=(folder/'run.log').read_text().splitlines()
        raise RuntimeError((tail[-1] if tail else f'Worker exit {rc}')+' — see '+str(folder/'run.log'))
    return rc


def create(parent,c):
    folder=Path(parent).expanduser().resolve()/datetime.datetime.now().strftime('DFG_3D1Z_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    write(folder/'mesh_request.json',mesh.settings(c))
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--mesh-job',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--run-job',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--output',type=Path,default=PARENT)
    parser.add_argument('--solver-root',type=Path,default=SOLVER)
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--mesh-only',action='store_true')
    source.add_argument('--reuse-mesh',type=Path,help='Fresh solve on an existing DFG project or run mesh')
    source.add_argument('--redo-latest',action='store_true',help='Fresh solve on the most recent DFG run mesh under --output')
    profile=parser.add_mutually_exclusive_group()
    profile.add_argument('--exact-nodal',dest='normalize',action='store_false',help='Sample the published inlet at nodes (default)')
    profile.add_argument('--normalize-flux',dest='normalize',action='store_true',help='Rescale the discrete inlet to 0.2 m/s mean speed')
    parser.set_defaults(normalize=DEFAULT['normalize'])
    for k,v in DEFAULT.items():
        if k in ('normalize','mode','backend'):continue
        options={'method':['swept','gmsh']}
        parser.add_argument('--'+k.replace('_','-'),type=type(v),default=argparse.SUPPRESS,choices=options.get(k),
                            help='Override the saved cylinder mesh' if k in mesh.KEYS else f'default {v}')
    a=parser.parse_args()
    if a.worker:return worker(a.worker)
    if a.mesh_job:
        mesh.generate(a.mesh_job,read(a.mesh_job/'mesh_request.json'))
        return 0
    if a.run_job:return run(a.run_job)
    if a.reuse_mesh or a.redo_latest:
        if set(vars(a)) & set(mesh.KEYS):
            parser.error('Remove the mesh overrides when reusing a saved mesh.')
        try:
            project,mc=saved_mesh(a.reuse_mesh) if a.reuse_mesh else latest_mesh(a.output)
        except (KeyError,ValueError,OSError) as exc:
            parser.error(str(exc))
        c=settings({**vars(a),**mc})
        print('REUSING MESH',project,'• fresh solve in a new run folder',flush=True)
    else:
        from .mesh_presets import cylinder_default,copy_cylinder,FALLBACK
        explicit=set(vars(a)) & set(mesh.KEYS)
        entry,ready=cylinder_default([a.output]) if not explicit else (None,False)
        if entry:
            preset=entry.data
        elif getattr(a,'method',None)=='swept' or ('method' not in explicit and explicit & {'rings','up','down'}):
            preset=mesh.DEFAULT
        else:
            preset=FALLBACK
        c=settings({**preset,**vars(a)})
        project=create(a.output,c)
        print('PROJECT',project,flush=True)
        if ready:
            copy_cylinder(entry,project)
            print(f"Refined 224-iteration DFG mesh   {entry.tets:,} tetrahedra",flush=True)
        else:
            if not explicit and not entry:print('224-iteration mesh not found. Using earlier Gmsh settings.',flush=True)
            mesh.generate(project,c)
        if a.mesh_only:return 0
    return run(make_run(project,a.solver_root,c))


if __name__=='__main__':
    sys.exit(main())
