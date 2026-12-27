#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate independent editable coarse pipe / rotated pipe / multiport cases."""
from pathlib import Path
import argparse,itertools,json,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'generalized_cpu'))
from generalized_patches import Ports
from unified.ports_normal import install
install(Ports)
from named_mesh import build_mesh
from PREPARE_GENERALIZED_CPU_PIPE import generate


def write_npz(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);np.savez(p,**data)

def normal_inlet(speed,rans=False,length=.07):
    bc=dict(type='velocity_inlet',speed_m_s=float(speed),normalize_flux=True)
    if rans:
        k=1.5*(.05*speed)**2;bc.update(k=k,omega=k**.5/(.09**.25*length))
    return bc

def settings(base,name,mesh,rans,bc,nu,threads,outer):
    c=dict(base);c.update(flow_model='rans' if rans else 'laminar',time_scheme='steady',flow_solver='simple',schur='simple',factorization='full',backend='cpu',mesh=str(mesh),output=str(ROOT/'results_unified'/name),nu=nu,density=1.,boundaries=bc,cpu_threads=threads,host_threads=threads,wall_threads=threads,adaptive_threads=min(8,threads),pipe50_diagnostics=False,fixed_iterations=False,outer_maxiter=outer,outer_rtol=1e-4,global_rtol=1e-3,flow_relaxation=.7,pressure_rtol=1e-5,simple_rtol=1e-3,pressure_maxiter=300,simple_maxiter=1,report_every=10,force_every=20,checkpoint_every=50,vtu_every=50,live_monitor=False,fgmres_rtol=1e-3,fgmres_restart=24,fgmres_maxiter=240,coupled_momentum_sweeps=4,coupled_momentum_damping=.8,coupled_amg_cycles=1,coupled_amg_rebuild=10,pcd_cleanup=False,allow_linear_miss=False,amg_backend='legacy',amg_refresh='cached',g4b_backend='host',g4c2=False,g4d1=False,g4c_schur=False,compact_segregated=False,persistent_flow=False)
    if rans:
        first=next(v for v in bc.values() if v['type']=='velocity_inlet');c.update(inlet_k=first['k'],inlet_tau=1/first['omega'],wall_sampling='adaptive',relaxation=.7,scalar_rtol=1e-3,scalar_maxiter=150)
    else:
        c.update(bf3=False,wall_sampling='none',scalar_execution='mixed',nut_projection='baseline',pressure_cache_p1=False,pressure_cache_p2=False,outer_rtol=1e-5)
    return c

def pipe(base,root,name,rans,nr,nz,threads,outer,rot=False):
    D=.0889 if rans else 1.;nu=1.460735e-5 if rans else .01;re=10000 if rans else 20;length=50 if rans else 20
    p=root/'meshes'/f'{name}.npz';p.parent.mkdir(parents=True,exist_ok=True)
    ub=generate(p,nr,nz,D,length,re,nu)
    if rot:
        # Proper orthogonal rotation: pipe axis no longer aligned with any Cartesian axis.
        q=np.array([[1.,2,3],[4.,2,-1],[2.,-3,4]]);Q,_=np.linalg.qr(q)
        if np.linalg.det(Q)<0:Q[:,0]*=-1
        with np.load(p) as f:m={k:f[k] for k in f.files}
        for k in ('X','inlet_velocity','initial_velocity'):m[k]=m[k]@Q.T
        m['axis']=Q@m['axis'];write_npz(p,m)
    bc={'inlet':normal_inlet(ub,rans,.07*D),'outlet':dict(type='pressure_outlet',pressure_Pa=0.),**{f'wall_{j}':dict(type='wall_function' if rans else 'no_slip',monitor_traction=True) for j in range(1,5)}}
    c=settings(base,name,p,rans,bc,nu,threads,outer);c.update(reference=dict(kind='pipe',Re=re,D=D,Ub=ub,length_D=length))
    return c

def manifold(base,root,name,rans,n,threads,outer):
    xs=np.linspace(0,1,n+1);X=np.array(list(itertools.product(xs,xs,xs)));sz=n+1;E=[]
    ix=lambda a:a[0]*sz*sz+a[1]*sz+a[2]
    for pos in itertools.product(range(n),repeat=3):
        for perm in itertools.permutations(range(3)):
            p=np.array(pos);tet=[ix(p)]
            for a in perm:p[a]+=1;tet.append(ix(p))
            E.append(tet)
    E=np.array(E,np.int32);F=np.sort(E[:,[[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1);F,count=np.unique(F,axis=0,return_counts=True);F=F[count==1]
    used=np.zeros(len(F),bool);patches={}
    for name_,axis,side in [('in_a',0,0.),('in_b',1,0.),('out_a',0,1.),('out_b',1,1.),('out_c',2,1.)]:
        other=[j for j in range(3) if j!=axis];center=X[F].mean(1);sel=np.isclose(center[:,axis],side)&np.all((center[:,other]>=.25)&(center[:,other]<=.75),axis=1)
        if np.any(used&sel) or not sel.any():raise RuntimeError('bad multiport geometry')
        used|=sel;patches[name_]=F[sel]
    patches['wall']=F[~used];nu=1e-5 if rans else .01;speed=1. if rans else .1
    delta=.02*speed*speed
    bc={'in_a':normal_inlet(speed,rans,.035),'in_b':normal_inlet(.8*speed,rans,.035),'out_a':dict(type='pressure_outlet',pressure_Pa=0.),'out_b':dict(type='pressure_outlet',pressure_Pa=delta),'out_c':dict(type='pressure_outlet',pressure_Pa=-delta),'wall':dict(type='wall_function' if rans else 'no_slip',monitor_traction=True)}
    p=root/'meshes'/f'{name}.npz';c=settings(base,name,p,rans,bc,nu,threads,outer);m=build_mesh(X,E,patches,c);write_npz(p,m)
    return c

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=16);p.add_argument('--nr',type=int,default=4);p.add_argument('--nz',type=int,default=40);p.add_argument('--manifold-n',type=int,default=12);p.add_argument('--outer',type=int,default=800);p.add_argument('--force',action='store_true');a=p.parse_args()
    if a.nz%4 or a.manifold_n<8:raise ValueError('nz must be divisible by 4; manifold_n >=8')
    basefile=ROOT/'cases/generalized_cpu_pipe50_re10000_nr2_nz16.case'
    if not basefile.exists():subprocess.run([sys.executable,str(ROOT/'PREPARE_GENERALIZED_CPU_PIPE.py'),'--nr','2','--nz','16','--force'],check=True,cwd=ROOT)
    base=json.loads(basefile.read_text());root=ROOT/'cases_unified';root.mkdir(exist_ok=True)
    for name,kind in [('laminar_pipe','pipe'),('laminar_rotated','rot'),('rans_pipe','pipe'),('laminar_multiport','manifold'),('rans_multiport','manifold')]:
        case=root/f'{name}.case'
        if case.exists() and not a.force:print('KEEP',case);continue
        rans=name.startswith('rans');c=manifold(base,root,name,rans,a.manifold_n,a.threads,a.outer) if kind=='manifold' else pipe(base,root,name,rans,a.nr,a.nz if not rans else max(a.nz,64),a.threads,a.outer,kind=='rot')
        case.write_text(json.dumps(c,indent=2)+'\n');print('CASE',case)
if __name__=='__main__':main()
