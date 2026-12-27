# SPDX-License-Identifier: GPL-3.0-only
"""Independent CLI orchestrator; never imports the CFD solver into the GUI."""
import argparse, json, math, os, signal, subprocess, sys, time
from pathlib import Path
import numpy as np
from .adaptive_mesh import mesh_pipe, predicted_tets, core_quality

DEFAULT=dict(diameter=.0889,length_d=50.,re=72600.,nu=1.460735e-5,density=1.225,intensity=.05,ntheta=32,nz=64,nr=3,initial_mm=5.,min_mm=1.,max_mm=12.,target_yplus=50.,yplus_tol=.2,cycles=5,min_wall_cycles=3,continue_residual_warning=True,steps=500,report=25,pressure_rtol=.1,pressure_maxiter=60,momentum_sweeps=2,scalar_sweeps=2,max_tets=250000,mom_tol=.01,cont_tol=.01,flux_tol_pct=.1,study_levels=3,study_factor=1.5,study_mesh_mode='balanced',study_tol_pct=2.,backend='gpu',gpu=0,threads=16,allow_audit_warning=True)
STOP=False
CHILD=None

def save(p,obj):
    p=Path(p); tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def stop(*_):
    global STOP
    STOP=True
    if CHILD is not None and CHILD.poll() is None:
        try:os.killpg(CHILD.pid,signal.SIGTERM)
        except ProcessLookupError:pass

def validate(c, mode="adaptive"):
    for k in ('diameter','length_d','re','nu','density','intensity','target_yplus','initial_mm','min_mm','max_mm','mom_tol','cont_tol','flux_tol_pct'):
        if not math.isfinite(float(c[k])) or c[k]<=0:raise ValueError('Positive finite '+k+' required')
    if not 1<=c['cycles']<=10:raise ValueError('Wall adaptation cycles must be 1–10')
    if not 1<=c['min_wall_cycles']<=c['cycles']:raise ValueError('Minimum wall cycles must be between 1 and maximum wall cycles')
    if not 0<c['yplus_tol']<1:raise ValueError('Relative y+ tolerance must be between 0 and 1')
    if not 0<c['pressure_rtol']<1 or not math.isfinite(c['pressure_rtol']):raise ValueError('Pressure PCG rtol must be between 0 and 1')
    if not 1<=c['pressure_maxiter']<=1000 or not 1<=c['momentum_sweeps']<=20 or not 1<=c['scalar_sweeps']<=20:raise ValueError('Invalid linear solver iteration/sweep bounds')
    if c['backend']=='gpu' and c['scalar_sweeps']!=2:raise ValueError('GPU resident k and tau sweeps remain fixed at 2')
    if mode=='study':
        if c['study_mesh_mode'] not in ('balanced','frozen'):raise ValueError('Invalid bulk mesh strategy')
        if not math.isfinite(float(c['study_tol_pct'])) or c['study_tol_pct']<=0:raise ValueError('Darcy change threshold must be positive and finite')
        if not 2<=c['study_levels']<=11:raise ValueError('Additional bulk refinements must be 1–10 (study_levels 2–11 including start mesh)')
        if not 1<c['study_factor']<=3:raise ValueError('Core radial refinement factor must be greater than 1 and at most 3')

    if not 0<c['min_mm']<=c['initial_mm']<=c['max_mm']<c['diameter']*500:raise ValueError('Layer bounds must fit inside the radius')
    if not 4<=c['steps']<=100000 or not 1<=c['report']<=c['steps'] or not 1<=c['threads']<=128 or not 100<=c['max_tets']<=2000000:raise ValueError('Invalid solver bounds')
    if c['backend'] not in ('cpu','gpu') or c['gpu']<0:raise ValueError('Invalid backend')

def bulk_plan(c, nr):
    """Plan only feasible meshes; if the cap limits a level, report the actual factor."""
    if c.get('study_mesh_mode','frozen')=='balanced':return balanced_plan(c,int(nr))
    plan=[]; nr=int(nr)
    for i in range(1,c['study_levels']):
        requested=max(nr+1,math.ceil(nr*c['study_factor']))
        candidate=min(64,requested)
        while candidate>nr and predicted_tets(c['ntheta'],c['nz'],candidate)>c['max_tets']:
            candidate-=1
        if candidate<=nr:
            return plan, f'bulk limit reached before refinement {i}: cell cap {c["max_tets"]:,} or maximum radial divisions (64)'
        plan.append(dict(level=i,nr=candidate,nz=c['nz'],requested_nr=requested,tets=predicted_tets(c['ntheta'],c['nz'],candidate),limited=candidate!=requested))
        nr=candidate
    return plan,None


def balanced_plan(c,nr):
    """Rebuild each level from baseline dimensions. Factor refers to TOTAL tets.
    Grow radial count slowly and allocate remaining budget to axial planes.
    Circumference and normal layer thickness stay fixed, but wall connectivity changes.
    """
    base_nr=nr; base_nz=c['nz']; ntheta=c['ntheta']; base=predicted_tets(ntheta,base_nz,nr)
    plan=[]; prev_nr=nr; prev_nz=base_nz; prev_count=base
    for i in range(1,c['study_levels']):
        requested=math.ceil(base*c['study_factor']**i)
        budget=min(requested,c['max_tets'])
        desired=max(base_nr+1,math.ceil(base_nr*c['study_factor']**(i/3)))
        # Ensure both resolutions are nondecreasing, and favor axial growth for long pipes.
        selected=None
        for candidate in range(min(64,desired),prev_nr-1,-1):
            per_plane=predicted_tets(ntheta,1,candidate)
            nz=min(512,budget//per_plane)
            count=per_plane*nz
            if nz>=prev_nz and count>prev_count:
                selected=(candidate,nz,count);break
        if selected is None:return plan,f'balanced mesh limit reached before refinement {i}: cell cap or axial/radial limits'
        nr,nz,count=selected
        plan.append(dict(level=i,nr=nr,nz=nz,requested_nr=desired,tets=count,limited=(requested>c['max_tets'] or nr<desired or nz==512),requested_tets=requested))
        prev_nr,prev_nz,prev_count=nr,nz,count
    return plan,None


def next_height(h,yp,c):
    if not math.isfinite(yp) or yp<=0:raise ValueError('Invalid wall y+; cannot adapt')
    # Damped update, max factor 1.5/iteration and geometric/user bounds.
    ratio=np.clip((c['target_yplus']/yp)**.7,1/1.5,1.5)
    return float(np.clip(h*ratio,c['min_mm']/1000,c['max_mm']/1000))

def metric(r,c):
    # CPU and GPU use different residual normalization; retain each convention.
    yp=float(r.get('yplus',r.get('yp',float('nan')))); mom=float(r.get('mom_rel',r.get('final_mom_rtol',float('nan')))); cont=float(r.get('cont_rel',r.get('final_cont_rtol',float('nan')))); flux=float(r['flux_error_pct']);
    ports=r['ports']; p0=next(p['pressure'] for p in ports if p['type']=='plug_normal');p1=next(p['pressure'] for p in ports if p['type']=='pressure_outlet'); dp=float(p0-p1); U=c['re']*c['nu']/c['diameter']; f=2*dp/(U*U*c['length_d']);
    if not np.isfinite([yp,mom,cont,flux,dp,f]).all() or yp<=0:raise ValueError('Nonfinite/invalid solver metrics')
    audit=r.get('residual_audit_ok',None); audit_ok=audit is not False
    residual_ok=mom<=c['mom_tol'] and cont<=c['cont_tol'] and abs(flux)<=c['flux_tol_pct'] and dp>0
    return dict(yplus=yp,mom=mom,cont=cont,flux_error_pct=flux,dp_pa=dp*c['density'],apparent_darcy=f,reference_blasius=.3164*c['re']**(-.25),residual_ok=bool(residual_ok),audit_ok=audit,eligible=bool(residual_ok and (audit_ok or c['allow_audit_warning'])),yplus_ok=bool(abs(yp/c['target_yplus']-1)<=c['yplus_tol']))

def gate_reason(row,c):
    reasons=[]
    if row['mom']>c['mom_tol']:reasons.append('momentum residual')
    if row['cont']>c['cont_tol']:reasons.append('continuity residual')
    if abs(row['flux_error_pct'])>c['flux_tol_pct']:reasons.append('mass imbalance')
    if row['dp_pa']<=0:reasons.append('nonpositive pressure drop')
    if row['audit_ok'] is False and not c['allow_audit_warning']:reasons.append('independent residual audit (strict mode)')
    return ', '.join(reasons) or 'unknown gate'

def hard_gate(row,c):
    """Never waive invalid/nonfinite physics, mass imbalance or strict audit."""
    values=[row[k] for k in ('mom','cont','flux_error_pct','dp_pa','yplus','apparent_darcy')]
    if not np.isfinite(values).all() or row['yplus']<=0 or row['mom']<0 or row['cont']<0:return 'invalid or nonfinite solver metrics'
    if abs(row['flux_error_pct'])>c['flux_tol_pct']:return 'mass imbalance'
    if row['dp_pa']<=0:return 'nonpositive pressure drop'
    if row.get('audit_ok') is False and not c['allow_audit_warning']:return 'independent residual audit (strict mode)'
    return None

def continuation_gate(row,c,manual=False):
    hard=hard_gate(row,c)
    if hard:return hard
    if not row['eligible'] and not (c['continue_residual_warning'] or manual):return gate_reason(row,c)
    return None

def note_approximate(row,c):
    if not row['eligible']:
        print('APPROXIMATE SOLUTION: '+gate_reason(row,c)+'; continuing for mesh exploration only.',flush=True)

def study_baseline(summary,c):
    """Re-evaluate a saved baseline without changing its historical summary."""
    if not summary.get('rows'):raise ValueError('No completed mesh in baseline')
    status=summary.get('status','')
    if not (status.startswith('wall target reached') or status.startswith('pilot did not meet residual/flux/audit gate') or status.startswith('pilot rejected:') or status.startswith('wall manually accepted')):
        raise ValueError('Baseline must be a completed adaptive run with a usable wall mesh')
    b=dict(summary['rows'][-1]);b['residual_ok']=bool(b['mom']<=c['mom_tol'] and b['cont']<=c['cont_tol'] and abs(b['flux_error_pct'])<=c['flux_tol_pct'] and b['dp_pa']>0)
    b['yplus_ok']=bool(abs(b['yplus']/c['target_yplus']-1)<=c['yplus_tol'])
    b['eligible']=bool(b['residual_ok'] and (b.get('audit_ok') is not False or c['allow_audit_warning']))
    if not b['yplus_ok'] and not status.startswith('wall manually accepted'):raise ValueError('Baseline has not reached the wall y+ target')
    reason=continuation_gate(b,c,manual=status.startswith('wall manually accepted'))
    if reason:raise ValueError('Baseline cannot be used: '+reason)
    if not Path(b['solution']).is_dir():raise ValueError('Baseline solution directory is missing')
    return b

SOLVER_KEYS=('pressure_rtol','pressure_maxiter','momentum_sweeps','scalar_sweeps','steps')
GEOMETRY_KEYS=('diameter','length_d','re','nu','density','intensity','ntheta','nz','backend','target_yplus','yplus_tol')

def history_rows(summary):
    rows=[dict(r) for r in summary.get('rows',[])]
    if not rows or rows[0].get('cycle')!='baseline':raise ValueError('Select a saved bulk study summary')
    for i,r in enumerate(rows):
        r.setdefault('parent_cycle',rows[i-1]['cycle'] if i else None)
    if len({r['cycle'] for r in rows})!=len(rows):raise ValueError('Duplicate cycle IDs in study history')
    return rows

def selected_start(summary,index,c,oldc):
    rows=history_rows(summary)
    if not 0<=index<len(rows):raise ValueError('Select a completed starting mesh')
    b=dict(rows[index]);b.setdefault('nz',oldc['nz'])
    b['residual_ok']=bool(b['mom']<=c['mom_tol'] and b['cont']<=c['cont_tol'] and abs(b['flux_error_pct'])<=c['flux_tol_pct'] and b['dp_pa']>0)
    b['eligible']=bool(b['residual_ok'] and (b.get('audit_ok') is not False or c['allow_audit_warning']))
    b['yplus_ok']=bool(abs(b['yplus']/c['target_yplus']-1)<=c['yplus_tol'])
    reason=continuation_gate(b,c,manual=b.get('user_accepted',False))
    if reason:raise ValueError('Selected mesh cannot be used: '+reason)
    if not Path(b['solution']).is_dir():raise ValueError('Selected solution directory is missing')
    if predicted_tets(c['ntheta'],b['nz'],b['nr'])>c['max_tets']:raise ValueError('Selected mesh exceeds current tetrahedron cap; raise cap or select a smaller mesh')
    return rows,b

def row_solver_controls(b,oldc):
    # Legacy rows do not store their individual settings; use the actual case if available.
    case=Path(b['solution']).parent/'pipe.case'
    controls=DEFAULT|oldc
    if case.is_file():controls.update(json.loads(case.read_text()))
    controls.update(b.get('solver_controls',{}))
    return {k:controls[k] for k in SOLVER_KEYS}


def run_solver(backend,cmd,cwd,log,threads,accept_file):
    global CHILD
    env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',LITESOLVE_ACCEPT_FILE=str(accept_file))
    with open(log,'w') as f:
        CHILD=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
        try:
            for line in CHILD.stdout:
                f.write(line);f.flush();print(line,end='',flush=True)
            code=CHILD.wait()
        finally:CHILD=None
    if STOP:raise InterruptedError('Stopped by user')
    if code:raise RuntimeError(f'Solver returned {code}; see {log}')

def one(root,name,c,backend,python,h,nr,expected_hash=None):
    if STOP:raise InterruptedError('Stopped by user')
    d=root/name;d.mkdir();mesh,info=mesh_pipe(c['diameter'],c['diameter']*c['length_d'],c['ntheta'],c['nz'],nr,h,c['max_tets'])
    if expected_hash and info['layer_hash']!=expected_hash:raise RuntimeError('Frozen wall layer changed')
    np.savez_compressed(d/'mesh.npz',**mesh);save(d/'mesh.json',info)
    base=json.loads((backend/'manifold.case').read_text());u=c['re']*c['nu']/c['diameter'];base.update(nu=c['nu'],density=c['density'],pressure_rtol=c['pressure_rtol'],pressure_maxiter=c['pressure_maxiter'],momentum_sweeps=c['momentum_sweeps'],scalar_sweeps=c['scalar_sweeps'],steps=c['steps'],report_every=c['report'],vtu_every=c['steps'],boundary_conditions={'inlet':dict(type='plug_normal',speed=u,intensity=c['intensity'],length_scale=.07*c['diameter']),'outlet':dict(type='pressure_outlet',pressure=0),'walls':dict(type='wall')});save(d/'pipe.case',base)
    cmd=[str(python),'-u',str(backend/'run.py'),str(d/'pipe.case'),'--mesh',str(d/'mesh.npz'),'--backend',c['backend'],'--gpu',str(c['gpu']),'--steps',str(c['steps']),'--report',str(c['report']),'--out',str(d/'solution')]
    print(f'\n=== {name}: {info["tets"]:,} tets, layer {1000*h:.3f} mm, nr={nr}, nz={c["nz"]} ===',flush=True)
    print('CORE QUALITY '+json.dumps({k:v for k,v in info.items() if k.startswith('core_q_')}),flush=True)
    print(f'LINEAR SOLVER pressure rtol={c["pressure_rtol"]:g}, max PCG={c["pressure_maxiter"]}, momentum sweeps={c["momentum_sweeps"]}, scalar sweeps={c["scalar_sweeps"]}',flush=True)
    if STOP:raise InterruptedError('Stopped by user')
    print('ADAPT ACTIVE '+name,flush=True)
    run_solver(backend,cmd,backend,d/'solver.log',c['threads'],d/'accept_cycle.request')
    print('ADAPT INACTIVE '+name,flush=True)
    result=json.loads((d/'solution/result.json').read_text());m=metric(result,c)
    manual=bool(result.get('user_accepted',False))
    row=dict(cycle=name,**info,**m,solver_controls={k:c[k] for k in SOLVER_KEYS},solution=str(d/'solution'),user_accepted=manual,iterations=int(result.get('final_iteration',result.get('it',result.get('steps',c['steps'])))))
    if row['audit_ok'] is False:print('AUDIT WARNING: independent residual comparison failed; '+('continuing if other checks pass (diagnostic only)' if c['allow_audit_warning'] else 'strict mode enabled'),flush=True)
    if manual and not row['eligible']:print('MANUAL ACCEPTANCE: residual/flux/audit gate not met; using approximate wall shear only.',flush=True)
    save(d/'summary.json',row);print('ADAPT SUMMARY '+json.dumps(row),flush=True);return row

def main():
    global STOP
    STOP=False
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--backend-dir',required=True);p.add_argument('--solver-python',default=sys.executable);p.add_argument('--out',required=True);p.add_argument('--mode',choices=['adaptive','study'],default='adaptive');p.add_argument('--baseline');p.add_argument('--resume');p.add_argument('--from-index',type=int);a=p.parse_args();c=DEFAULT|json.loads(Path(a.config).read_text());validate(c,a.mode);backend=Path(a.backend_dir).expanduser().resolve();python=Path(a.solver_python).expanduser().absolute();root=Path(a.out).expanduser().resolve()
    if not (backend/'run.py').is_file() or not python.is_file():raise ValueError('Invalid MultiPort backend or Python executable')
    root.mkdir(parents=True,exist_ok=False);save(root/'config.json',c);rows=[];status='running';meta={};signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        if a.mode=='adaptive':
            h=c['initial_mm']/1000;nr=c['nr'];status='cycle limit reached; wall target not reached'
            for i in range(1,c['cycles']+1):
                row=one(root,f'adapt_{i:02d}',c,backend,python,h,nr);rows.append(row);save(root/'summary.json',dict(status='running',rows=rows,**meta))
                reason=continuation_gate(row,c,manual=row['user_accepted'])
                if reason:status='pilot rejected: '+reason+'; no remeshing';break
                note_approximate(row,c)
                finish=(root/f'adapt_{i:02d}'/'finish_wall.request').is_file()
                if finish:
                    status='wall manually accepted; target '+('reached' if row['yplus_ok'] else 'not reached (approximate wall mesh)');break
                force_next=(root/f'adapt_{i:02d}'/'next_wall.request').is_file() and i<c['cycles']
                if row['yplus_ok'] and i>=c['min_wall_cycles'] and not force_next:
                    status='wall target reached' if row['audit_ok'] is not False else 'wall target reached with audit warning (diagnostic only)'
                    if i==1:status+='; initial layer already within y+ band; no wall remeshing needed'
                    if row['user_accepted'] and not row['eligible']:status+='; manually accepted approximate solution (diagnostic only)'
                    break
                new=next_height(h,row['yplus'],c)
                if abs(new/h-1)<1e-12 and not row['yplus_ok']:status='layer bound reached without wall target';break
                if i>=c['cycles']:break
                if row['yplus_ok']:print(f'WALL: continuing inside y+ band (cycle {i}, minimum {c["min_wall_cycles"]}, manual next={force_next}).',flush=True)
                if abs(new/h-1)<1e-12:print('WALL: target exactly reached; repeating unchanged mesh for requested minimum cycles.',flush=True)
                print(f'WALL ADAPT: mean y+ {row["yplus"]:.3f}, target {c["target_yplus"]:.3f}; layer {1000*h:.3f} -> {1000*new:.3f} mm; core radial divisions fixed at {nr}',flush=True)
                h=new
        else:
            if bool(a.baseline)==bool(a.resume):raise ValueError('Select either an accepted wall baseline or a saved bulk history')
            bpath=Path(a.resume or a.baseline).expanduser().resolve();old=json.loads(bpath.read_text());oldc=DEFAULT|json.loads((bpath.parent/'config.json').read_text())
            if a.resume:
                rows=history_rows(old)
                meta['previous_summary']=str(bpath)
                origin=old.get('wall_baseline')
                if not origin:
                    candidate=Path(rows[0]['solution']).parent.parent/'summary.json'
                    if candidate.is_file() and candidate.resolve()!=bpath:
                        candidate_rows=json.loads(candidate.read_text()).get('rows',[])
                        if candidate_rows and candidate_rows[0].get('cycle','').startswith('adapt_'):origin=str(candidate)
                if origin:meta['wall_baseline']=origin
            else:meta['wall_baseline']=str(bpath)
            for k in GEOMETRY_KEYS:
                if c[k]!=oldc[k]:raise ValueError('Study setting differs from original geometry/physics: '+k)
            if a.resume:
                rows,b=selected_start(old,a.from_index if a.from_index is not None else len(old['rows'])-1,c,oldc)
                print(f'STUDY CONTINUE: {b["cycle"]}; preserving {len(rows)} prior results.',flush=True)
            else:
                b=study_baseline(old,c);b.setdefault('nz',oldc['nz']);b['cycle']='baseline';b['parent_cycle']=None
            h=b['height_m'];nr=b['nr'];hash0=b['layer_hash'];sc=dict(c,nz=b['nz'])
            if 'core_q_p01' not in b:
                meshpath=Path(b['solution']).parent/'mesh.npz'
                if meshpath.is_file() and 'layer_tets' in b:
                    with np.load(meshpath) as m:b.update(core_quality(m['X'],m['E'],b['layer_tets']))
            changed=[k for k,v in row_solver_controls(b,oldc).items() if c[k]!=v]
            if not a.resume:rows=[b]
            save(root/'summary.json',dict(status='running',rows=rows,**meta))
            if changed:
                print('START MESH: re-solving identical mesh because solver controls changed: '+', '.join(changed),flush=True)
                name=f'resolve_{len(rows):02d}' if a.resume else 'baseline'
                r=one(root,name,sc,backend,python,h,nr,hash0)
                r['parent_cycle']=b['cycle'] if a.resume else None;r.setdefault('nz',sc['nz'])
                r['solver_controls']={k:c[k] for k in SOLVER_KEYS}
                if a.resume:rows.append(r)
                else:rows=[r]
                b=r;save(root/'summary.json',dict(status='running',rows=rows,**meta))
                reason=continuation_gate(b,c,manual=b['user_accepted'])
                if reason:status='study stopped: selected mesh re-solve: '+reason;return
                note_approximate(b,c)
            plan,limit_reason=bulk_plan(sc,nr);balanced=c['study_mesh_mode']=='balanced';prev=b
            status='study completed; bulk sensitivity threshold not reached'
            print('MESH STRATEGY: '+('balanced radial + axial; wall thickness fixed, wall connectivity changes' if balanced else 'frozen wall connectivity; radial only'),flush=True)
            print('BULK PLAN '+json.dumps(plan),flush=True)
            for item in plan:
                if STOP:raise InterruptedError('Stopped by user')
                nr=item['nr'];name=f'bulk_{len(rows):02d}'
                if item['limited']:print(f'BULK CAP: using {nr} radial and {item["nz"]} axial divisions ({item["tets"]:,} tets) to stay within bounds.',flush=True)
                row=one(root,name,dict(sc,nz=item['nz']),backend,python,h,nr,None if balanced else hash0)
                row['parent_cycle']=prev['cycle'];row.setdefault('nz',item['nz']);row['solver_controls']={k:c[k] for k in SOLVER_KEYS}
                if row.get('core_q_p01',1)<prev.get('core_q_p01',0)*.8:print('WARNING: core p01 mean-ratio quality decreased by more than 20%; inspect mesh before accepting.',flush=True)
                row['darcy_change_pct']=100*abs(row['apparent_darcy']-prev['apparent_darcy'])/max(abs(prev['apparent_darcy']),1e-30)
                rows.append(row);prev=row;save(root/'summary.json',dict(status='running',rows=rows,**meta))
                reason=continuation_gate(row,c,manual=row['user_accepted'])
                if reason:status='study stopped: '+reason;break
                note_approximate(row,c)
                if not row['yplus_ok']:print('WARNING: wall y+ outside target; continuing without changing layer thickness.',flush=True)
            else:
                if limit_reason:status=limit_reason
                elif plan and prev['darcy_change_pct']<=c['study_tol_pct']:status='study completed; bulk sensitivity threshold reached (not formal grid independence)'
                if any(item['limited'] for item in plan):status+='; refinement factor limited by mesh bounds'
                if any(not r['yplus_ok'] for r in rows):status+='; wall y+ outside target on one or more meshes'
                if balanced:status+='; fixed wall thickness, axial wall connectivity changed'
    except InterruptedError:status='stopped'
    except Exception as e:status='failed: '+str(e);raise
    finally:
        if any(not r.get('eligible',True) for r in rows):status+='; one or more solutions approximate (residual/acceptance gate not met)'
        if any(r.get('audit_ok') is False for r in rows) and 'audit warning' not in status.lower():status+='; residual audit warning (diagnostic only)'
        save(root/'summary.json',dict(status=status,rows=rows,**meta));print('ADAPT STATUS '+status,flush=True)
if __name__=='__main__':main()
