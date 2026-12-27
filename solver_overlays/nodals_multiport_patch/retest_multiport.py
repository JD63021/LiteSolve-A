#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run named-patch regressions using the existing unified CPU/GPU solvers."""
import argparse,csv,datetime,json,re,subprocess,sys,time
from pathlib import Path
import numpy as np
from unified.multiport import manifold,topology,outward
ROOT=Path(__file__).resolve().parent

def write_json(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def read_json(path,default=None):return json.loads(path.read_text()) if path.is_file() else default

def prepare(folder,a):
    sys.path.insert(0,str(ROOT/'generalized_cpu'))
    from generalized_patches import Ports
    from unified.ports_normal import install
    install(Ports)
    from named_mesh import build_mesh
    X,E,patches=manifold(a.refine,a.geometry!='flat',a.geometry=='curved-grouped')
    if a.rotate:
        Q,_=np.linalg.qr(np.array([[1.,2.,3.],[4.,2.,-1.],[2.,-3.,4.]]));Q[:,0]*=np.linalg.det(Q);X=X@Q.T
    F,owner=topology(E);index={tuple(f):o for f,o in zip(F,owner)};areas={}
    for name,f in patches.items():areas[name]=float(outward(X,E,f,np.array([index[tuple(sorted(v))] for v in f]))[0].sum())
    bases={};meshes={}
    for physics in (('laminar','rans') if a.suite=='all' else (a.suite,)):
        cfg=read_json(ROOT/'cases_unified'/f'{physics}_pipe.case')
        if not cfg:raise FileNotFoundError('Run the original prepare_cases.py first')
        rans=physics=='rans';speed=3. if rans else .1;nu=1.5e-5 if rans else 1.5e-4;rho=1.;delta=.02*rho*speed**2;bounds={}
        for name in patches:
            if name.startswith('inlet_'):
                s=speed*(.8 if name=='inlet_right' else 1.);b=dict(type='velocity_inlet',speed_m_s=s,normalize_flux=True)
                if rans:
                    k=1.5*(.05*s)**2;b.update(k=k,omega=np.sqrt(k)/(.09**.25*.0021))
            elif name.startswith('outlet_'):
                b=dict(type='pressure_outlet',pressure_Pa={'outlet_1':0.,'outlet_2':delta,'outlet_3':-delta}[name])
            else:b=dict(type='wall_function' if rans else 'no_slip',monitor_traction=True)
            bounds[name]=b
        for key in ('reference','inlet_speed','restart_checkpoint','potential_initial_file'):cfg.pop(key,None)
        cfg.update(flow_model=physics,time_scheme='steady',bf3=rans,wall_normal='bf3',wall_sampling='centroid' if rans else 'none',initialization='mesh',boundaries=bounds,nu=nu,density=rho,pipe50_diagnostics=False,outer_maxiter=a.outer,fixed_iterations=False,allow_linear_miss=False,live_monitor=False,report_every=10,force_every=20,checkpoint_every=50,vtu_every=50,unified_amg='nodals',unified_amg_smoother=a.smoother,coupled_amg_cycles=1,coupled_amg_rebuild=10,coupled_momentum_sweeps=4,coupled_momentum_damping=.8,fgmres_restart=24,fgmres_maxiter=240,fgmres_rtol=1e-3,pcd_aux_solver='vcycle',pcd_cleanup=False,flow_relaxation=.7)
        if rans:
            first=next(b for b in bounds.values() if b['type']=='velocity_inlet');cfg.update(inlet_k=first['k'],inlet_tau=1./first['omega'],relaxation=.7,outer_rtol=1e-4,global_rtol=1e-3,scalar_rtol=1e-3,scalar_maxiter=150)
        else:cfg.update(outer_rtol=1e-5,global_rtol=1e-3,pressure_cache_p1=False,pressure_cache_p2=False)
        m=build_mesh(X,E,patches,cfg);mp=folder/f'{physics}_mesh.npz';np.savez(mp,**m);cfg['mesh']=str(mp);bases[physics]=cfg;meshes[physics]=m
        print('MULTIPORT_CASE',physics,'nodes',len(m['X']),'tets',len(m['E']),'patches',[(k,len(patches[k])) for k in patches],flush=True)
    write_json(folder/'geometry.json',dict(geometry=a.geometry,refine=a.refine,rotate=a.rotate,areas_m2=areas,patches={k:len(v) for k,v in patches.items()}))
    return bases,meshes,areas

def jobs(bases,a):
    # Test only the validated steady/transient solver families, not adaptive RANS.
    modes=[('coupled','fgmres','simple',False),('hybrid','fgmres','pcd',True)]
    steady=([('segregated','simple','simple',False)] if not a.coupled_only else [])+modes
    for physics,cfg in bases.items():
        families=[('steady','no_slip',steady),('bdf2','no_slip',modes)] if physics=='laminar' else [('steady','bf3',steady),('steady','dcc',steady)]
        if a.steady_only:families=[f for f in families if f[0]=='steady']
        if physics=='rans' and a.wall_normal!='both':families=[f for f in families if f[1]==a.wall_normal]
        for scheme,wall,variants in families:
            for mode,solver,schur,cleanup in variants:
                for backend in (('cpu','gpu') if a.backend=='both' else (a.backend,)):
                    name=f'{physics}_{scheme}_{wall}_{mode}_{backend}';c=dict(cfg,time_scheme=scheme,wall_normal='bf3' if wall=='no_slip' else wall,backend=backend,flow_solver=solver,schur=schur,factorization='full',pcd_cleanup=cleanup)
                    if scheme!='steady':c.update(dt=a.dt,n_steps=round(a.end_time/a.dt),transient_initial='rest',transient_relaxation=1.,picard_rtol=1e-3,picard_atol=1e-10,picard_maxiter=25,fgmres_restart=32,audit_steady_assembly=True,vtu_every=1)
                    yield name,physics,scheme,wall,mode,backend,c

def audit_result(d,h,state,c,m,areas,rc):
    if not d.get('converged',False) or rc!=0 or not h:raise ValueError('Solver did not converge')
    if not np.array_equal(state['E'],m['E']) or not np.allclose(state['X'],m['X'],rtol=0,atol=1e-13):raise ValueError('Checkpoint geometry mismatch')
    if not all(np.isfinite(state[k]).all() for k in (('u','p','k','tau','nut') if c['flow_model']=='rans' else ('u','p'))):raise ValueError('Nonfinite solution')
    ports=d.get('ports',h[-1].get('ports',{}));names=c['boundaries'];inames=[k for k,b in names.items() if b['type']=='velocity_inlet'];onames=[k for k,b in names.items() if b['type']=='pressure_outlet'];wnames=[k for k,b in names.items() if b['type'] in ('no_slip','wall_function')]
    if set(ports)!=set(inames+onames):raise ValueError('Missing or unexpected port report')
    qin=-sum(ports[k]['flow_m3_s'] for k in inames);qout=sum(ports[k]['flow_m3_s'] for k in onames)
    flux=100*(qout/qin-1);inerr=max(abs((-ports[k]['flow_m3_s'])/(names[k]['speed_m_s']*areas[k])-1)*100 for k in inames)
    if not np.isfinite([flux,inerr]).all():raise ValueError('Nonfinite flux audit')
    if c['time_scheme']!='steady':
        if len(h)!=c['n_steps'] or not all(x['step_r']<=x['step_target'] and x['linear_converged'] for x in h):raise ValueError('Missing accepted transient time steps')
    elif c['flow_solver']=='fgmres' and not all(x.get('linear_converged',False) for x in h):raise ValueError('At least one frozen NSE linear solve missed its target')
    if c['flow_model']=='laminar':wall_un=float(np.max(abs(state['u'][np.unique(m['wall_faces'])])))
    elif c['wall_normal']=='dcc':wall_un=float(d['max_abs_vertex_un'])
    else:wall_un=float(d['max_face_mean'])
    if not np.isfinite(wall_un):raise ValueError('Invalid wall diagnostic')
    checks=[abs(flux)<=.1,inerr<=1e-6,wall_un<=1e-9*max(1.,float(np.max(abs(state['u'])))),all(ports[k]['flow_m3_s']>0 for k in onames)]
    if c['time_scheme']=='steady':
        wallreports=d.get('wall_patches',h[-1].get('wall_patches',{}));checks.append(set(wallreports)==set(wnames))
    # Outlet targets are natural tractions, not prescribed static nodal pressures.
    result=dict(status='PASS' if all(checks) else 'CHECK',flux_pct=float(flux),max_inlet_flux_error_pct=float(inerr),wall_normal_max=wall_un,outlet_flows={k:ports[k]['flow_m3_s'] for k in onames},outlet_static_Pa={k:ports[k]['pressure_Pa'] for k in onames},outlet_target_Pa={k:names[k]['pressure_Pa'] for k in onames},port_reverse_flow={k:ports[k]['reverse_flow_m3_s'] for k in inames+onames},wall_patches=len(wnames),error=None if all(checks) else 'Converged, but one or more patch/flux checks failed')
    return result

def compare(a,b,physics,wall):
    if not np.array_equal(a['E'],b['E']):raise ValueError('Different mesh connectivity')
    ukey='u_physical_cells' if wall=='dcc' and physics=='rans' else 'u'
    keys=[ukey,'p']+(['k','tau','nut'] if physics=='rans' else [])
    return {k:float(100*np.linalg.norm(a[k]-b[k])/max(np.linalg.norm(b[k]),1e-30)) for k in keys}

def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',choices=['laminar','rans','all'],default='all');p.add_argument('--backend',choices=['cpu','gpu','both'],default='both');p.add_argument('--threads',type=int,default=16);p.add_argument('--gpu',type=int,default=1);p.add_argument('--smoother',choices=['l1jacobi','mcgs'],default='l1jacobi');p.add_argument('--geometry',choices=['flat','curved','curved-grouped'],default='flat');p.add_argument('--refine',type=int,default=1);p.add_argument('--rotate',action='store_true');p.add_argument('--outer',type=int,default=800);p.add_argument('--dt',type=float,default=.2);p.add_argument('--end-time',type=float,default=2.);p.add_argument('--steady-only',action='store_true');p.add_argument('--coupled-only',action='store_true');p.add_argument('--wall-normal',choices=['bf3','dcc','both'],default='both');p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    if a.dt<=0 or a.end_time<=0 or not np.isclose(a.end_time/a.dt,round(a.end_time/a.dt),rtol=0,atol=1e-9):p.error('end-time must be a positive integer multiple of dt')
    folder=ROOT/'results_unified'/('multiport_'+a.geometry+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir(parents=True);(folder/'cases').mkdir();(folder/'logs').mkdir();bases,meshes,areas=prepare(folder,a);rows=[];refs={}
    alljobs=list(jobs(bases,a));print('SUITE',folder,'runs',len(alljobs),flush=True)
    for name,physics,scheme,wall,mode,backend,c in alljobs:
        c['output']=str(folder/'runs'/name);path=folder/'cases'/f'{name}.case';write_json(path,c)
        if a.prepare_only:continue
        cmd=[sys.executable,'-u',str(ROOT/'run_unified.py'),str(path),'--backend',backend,'--threads',str(a.threads),'--gpu',str(a.gpu)];out=None;fg=0;start=time.perf_counter();log=folder/'logs'/f'{name}.log';print('RUN',name,flush=True)
        with log.open('w') as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in proc.stdout:
                f.write(line);f.flush()
                if line.startswith('OUTPUT '):out=Path(line[7:].strip())
                if line.startswith('COUPLED '):
                    mt=re.search(r'\bFG=(\d+)',line)
                    if mt:fg+=int(mt[1])
                if line.startswith(('OUTPUT ','LAMINAR ','DCC outer=','DCC_GEOMETRY','DCC_OPEN_TRACE','TRANSIENT_STEP','MOODY ','FAILED','RESULT','STEP_REJECTED','Traceback','RuntimeError','ValueError')):print(line,end='',flush=True)
            rc=proc.wait()
        row=dict(case=name,physics=physics,scheme=scheme,wall=wall,mode=mode,backend=backend,status='FAIL',steps=None,fg=fg,dp_Pa=None,flux_pct=None,max_inlet_flux_error_pct=None,wall_normal_max=None,outlet_flows=None,outlet_static_Pa=None,outlet_target_Pa=None,port_reverse_flow=None,wall_patches=None,field_diff_pct=None,comparison_reference=None,seconds=None,wall_seconds=time.perf_counter()-start,run=str(out or ''),log=str(log),error=None)
        try:
            if not out:raise ValueError('No run output')
            d=read_json(out/'result.json');h=read_json(out/'history.json',[])
            if d is None:raise ValueError('No final result; see log')
            with np.load(out/'checkpoint.npz') as f:state={k:f[k].copy() for k in ('X','E','u','p','k','tau','nut','u_physical_cells') if k in f}
            row.update(steps=d['steps'],fg=d.get('total_fgmres',fg),dp_Pa=float(d.get('dp',h[-1].get('dp',0.))*c['density']),seconds=d.get('seconds'))
            row.update(audit_result(d,h,state,c,meshes[physics],areas,rc))
            key=(physics,scheme,wall)
            if row['status']=='PASS':
                if key not in refs:refs[key]=(name,state)
                refname,ref=refs[key];errs=compare(state,ref,physics,wall);row['field_diff_pct']=errs;row['comparison_reference']=refname
                # Distinguish solver convergence from a significant solver-to-solver field difference.
                if max(errs.values())>(.1 if physics=='laminar' else 1.):row.update(status='CHECK',error='Field difference exceeds preliminary tolerance; compare tightly converged solutions')
        except Exception as e:row.update(status='FAIL',error=str(e))
        rows.append(row);csv_write(folder/'summary.csv',rows);write_json(folder/'summary.json',rows);print('MULTIPORT_RESULT',json.dumps(row),flush=True)
    if a.prepare_only:print('Editable cases:',folder/'cases');return 0
    print('\nSUMMARY',folder/'summary.csv',flush=True)
    for r in rows:print(r['case'],r['status'],'steps',r['steps'],'FG',r['fg'],'dp',r['dp_Pa'],'flux%',r['flux_pct'],'wall_un',r['wall_normal_max'],'outlets',r['outlet_flows'],'field_diff%',r['field_diff_pct'],'s',r['seconds'],flush=True)
    print('TOTAL',len(rows),'runs;',sum(r['status']=='PASS' for r in rows),'passed',flush=True)
    return 0 if all(r['status']=='PASS' for r in rows) else 3
if __name__=='__main__':sys.exit(main())
